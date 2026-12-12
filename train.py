"""Training loop for the JAX MoRE model on TinyStories.

Single/multi-device (JAX devices detected automatically; batch is sharded
data-parallel when >1 device). Writes train.log lines as:
    step=N loss=<finite> aux=<..> lr=<..> tok/s=<..>

Usage:
    python -m jax_mokre.train --seq_len 512 --batch_size 16 --total_steps 40000
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

# Helper to inject dynamic LR into opt state (H1 fix). Works for:
# - MultiSteps( chain(clip, inject_adamw) )  -> MultiStepsState
# - chain(clip, inject_adamw)                -> tuple
def _set_lr_in_state(opt_state, lr):
    """Return new opt_state with hyperparams['learning_rate'] = lr (jittable)."""
    # MultiSteps wrapper
    if hasattr(opt_state, "inner_opt_state"):
        inner = opt_state.inner_opt_state  # tuple (clip_state, inject_state)
        # inject is second element of chain
        if isinstance(inner, tuple) and len(inner) == 2 and hasattr(inner[1], "hyperparams"):
            inject = inner[1]
            new_inject = inject._replace(hyperparams={**inject.hyperparams, "learning_rate": lr})
            new_inner = (inner[0], new_inject)
            return opt_state._replace(inner_opt_state=new_inner)
        # fallback: try to walk generic
        return opt_state
    # plain chain tuple
    if isinstance(opt_state, tuple) and len(opt_state) == 2 and hasattr(opt_state[1], "hyperparams"):
        inject = opt_state[1]
        new_inject = inject._replace(hyperparams={**inject.hyperparams, "learning_rate": lr})
        return (opt_state[0], new_inject)
    # unknown structure: try generic tree walk (best-effort)
    return opt_state

from .config import MoREConfig
from . import model as M
from . import data as D


def chunked_ce(cfg, Wt, hidden, labels, chunk):
    """Cross-entropy over the vocab head, computed in seq-chunks to bound memory.

    Uses lax.scan (traced ONCE) instead of a Python loop so XLA compile stays
    bounded at 16k context (16 scan steps at chunk=1024 vs 128 unrolled bodies).
    """
    B, S, H = hidden.shape
    if S % chunk != 0:
        # rare non-divisible S: fall back to full (single) CE
        h = hidden.reshape(-1, H)
        y = labels.reshape(-1)
        lg = jnp.einsum("nh,vh->nv", h, Wt)
        logp = jax.nn.log_softmax(lg, axis=-1)
        return -jnp.mean(logp[jnp.arange(y.shape[0]), y])
    n = S // chunk
    h_r = hidden.reshape(B, n, chunk, H).transpose(1, 0, 2, 3)  # (n,B,chunk,H)
    y_r = labels.reshape(B, n, chunk).transpose(1, 0, 2)  # (n,B,chunk)

    # remat: the (chunk, V) logits/logp (100MB+ at 16k) are recomputed on
    # backward instead of stacked across chunks by scan's linearize.
    @jax.remat
    def _ce_compute(h_c, y_c):
        hf = h_c.reshape(-1, H)
        yf = y_c.reshape(-1)
        lg = jnp.einsum("nh,vh->nv", hf, Wt)
        logp = jax.nn.log_softmax(lg, axis=-1)
        return -jnp.sum(logp[jnp.arange(yf.shape[0]), yf])

    def _ce_step(_, elems):
        h_c, y_c = elems
        return None, _ce_compute(h_c, y_c)

    _, nll_stack = jax.lax.scan(_ce_step, None, (h_r, y_r))
    return jnp.sum(nll_stack) / (B * S)


def make_loss_fn(cfg, ce_chunk, remat):
    def _fwd(params, x):
        return M.forward(cfg, params, x, training=True, return_hidden=True)
    fwd = jax.remat(_fwd) if remat else _fwd

    def loss_fn(params, x, y):
        hidden, aux, _ = fwd(params, x)
        ce = chunked_ce(cfg, params["embed_tokens"], hidden, y, ce_chunk)
        return ce + aux, (ce, aux)
    return loss_fn


def make_train_step(cfg, opt, ce_chunk, dist, remat=True):
    loss_fn = make_loss_fn(cfg, ce_chunk, remat)

    def step(params, opt_state, x, y, lr):
        (loss, (ce, aux)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, x, y)
        if dist:
            grads = jax.lax.pmean(grads, axis_name="batch")
        opt_state = _set_lr_in_state(opt_state, lr)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, ce, aux

    if dist:
        return jax.pmap(step, axis_name="batch",
                        in_axes=(None, None, 0, 0, None),
                        out_axes=(None, None, 0, 0, 0))
    # Data-parallel only via pmap above; model-parallel (FSDP) is opt-in via
    # make_train_step_pjit with an explicit Mesh. JAX_MESH env is not auto-wired
    # here to avoid silent replication at H>=1024/E>=16 — use pjit path instead.
    # See make_train_step_pjit docstring for sharding example.
    return jax.jit(step)


def _make_param_shardings(params, mesh):
    """Build sharding pytree for params: embed_tokens on vocab/model, experts on E."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    def spec_for_path(path, val):
        # path is tuple of keys like ('embed_tokens',) or ('block', 0, 'moe', 'expert_gate_w')
        p = "/".join(str(k) for k in path)
        if isinstance(val, jnp.ndarray):
            if val.ndim == 2 and "embed_tokens" in p:
                # (vocab, hidden) -> shard hidden on model (vocab 50257 %4 !=0, can't shard vocab)
                return NamedSharding(mesh, P(None, "model") if "model" in mesh.axis_names else P(None))
            if val.ndim == 3 and "expert" in p:
                # (E, M, H) or (E, H, M) -> shard E on model
                return NamedSharding(mesh, P("model", None, None) if "model" in mesh.axis_names else P(None))
            if val.ndim == 2 and val.shape[0] == 50257:
                return NamedSharding(mesh, P(None, "model") if "model" in mesh.axis_names else P(None))
        # default: replicated (or data-sharded if needed)
        return NamedSharding(mesh, P())
    # jax.tree_util.tree_map_with_path available in newer JAX
    try:
        from jax.tree_util import tree_map_with_path
        return tree_map_with_path(lambda path, v: spec_for_path(path, v) if isinstance(v, jnp.ndarray) else v, params)
    except ImportError:
        # fallback: replicate all
        return jax.tree_util.tree_map(lambda v: NamedSharding(mesh, P()) if isinstance(v, jnp.ndarray) else v, params)


def make_train_step_pjit(cfg, opt, ce_chunk, mesh=None, remat=True):
    """pjit/FSDP variant for large-scale: shards params across mesh (data, model).

    Data-parallel via pmap is used by make_train_step when len(devices)>1.
    For H>=1024 or E>=16 where replication would OOM (250M params ~1GB bf16
    replicated ×8 = 8GB), use this pjit path with explicit sharding:

        from jax.sharding import Mesh
        mesh = Mesh(np.array(jax.devices()).reshape(2,4), ("data","model"))
        step_fn = make_train_step_pjit(cfg, opt, 32, mesh=mesh)
        # Params will be auto-sharded: embed_tokens on vocab/model, experts on E.
        # Batch is sharded on "data".

    If mesh is None this falls back to jit (same as make_train_step single-host).
    """
    loss_fn = make_loss_fn(cfg, ce_chunk, remat)

    def step(params, opt_state, x, y, lr):
        (loss, (ce, aux)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, x, y)
        # NOTE: for pjit/shard_map, grads are already sharded on data axis;
        # do NOT pmean here unless inside a named axis context (pmap/shard_map).
        # Keeping this as no-op for single-host mesh avoids unbound axis error.
        # For multi-host data-parallel with shard_map, caller should wrap step
        # with shard_map and handle reduction externally.
        opt_state = _set_lr_in_state(opt_state, lr)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, ce, aux

    if mesh is None:
        return jax.jit(step)
    from jax.sharding import NamedSharding, PartitionSpec as P
    # M4 fix: real sharding instead of stub. Build in/out shardings.
    # Data sharding for batch (B,S) -> data axis
    data_sharding = NamedSharding(mesh, P("data", None) if "data" in mesh.axis_names else P())
    # We create a dummy params pytree to derive spec shapes; but we can lazily use jit with in_shardings as pytrees
    # Here we return a jit with explicit in_shardings that will be resolved at call time via device_put.
    # To allow caller to pass already-sharded arrays, we use jit with shardings.
    # Note: opt_state sharding mirrors params (replicated or model-sharded for Adam moments).
    # Use jit with static mesh: caller should device_put params with _make_param_shardings before first step.
    try:
        # Attempt to create a pjit with explicit shardings; if this fails we fall back to jit
        return jax.jit(
            step,
            in_shardings=(None, None, data_sharding, data_sharding, None),
            out_shardings=(None, None, None, None, None),
        )
    except Exception as e:
        print(f"  [pjit] warning: could not create sharded jit ({e}), falling back to jit")
        return jax.jit(step)


def make_gen_step(cfg):
    @jax.jit
    def step(params, ids):
        logits, _, _ = M.forward(cfg, params, ids, training=False)
        return jnp.argmax(logits[:, -1, :], axis=-1)
    return step


CKPT_VERSION = 2

def save_state(path, cfg, params, opt_state, step, key):
    import dataclasses
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # L4 fix: explicit asdict + version tag, not raw __dict__
    cfg_dict = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg.__dict__)
    with open(path, "wb") as f:
        pickle.dump({
            "version": CKPT_VERSION,
            "config": cfg_dict,
            "params": params,
            "opt_state": opt_state,
            "step": step,
            "key": key,
        }, f)
    print(f"  checkpoint v{CKPT_VERSION} -> {path}")


def hf_publish(path, repo, token, keep=3):
    """Publish a checkpoint to the HF Hub so the NEXT Kaggle version can resume from it.

    Why this exists: /kaggle/working does NOT persist across Kaggle versions, and the
    Kaggle API cannot fetch a specific version's output (ListKernelSessionOutput has a
    version_label field the backend rejects with 404). The Hub is the only working
    transport between sessions -- and it is fast (2.51GB in ~23s).

    Best-effort by design: a failed upload must never kill training.
    """
    if not repo or not token:
        return False
    name = os.path.basename(path)
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo,
                        repo_type="model")
        print(f"  [hf] published {name} -> {repo}", flush=True)
    except Exception as e:
        print(f"  [hf] publish FAILED (non-fatal): {type(e).__name__}: {str(e)[:200]}",
              flush=True)
        return False
    # prune old remote copies so the repo doesn't grow without bound (~2.5GB each).
    # keep the newest `keep`; the local dir already holds 2 as well.
    try:
        import re as _re3
        files = api.list_repo_files(repo, repo_type="model")
        ck = []
        for f in files:
            m = _re3.search(r"ckpt_(\d+)\.pkl$", f)
            if m:
                ck.append((int(m.group(1)), f))
        ck.sort(reverse=True)
        for _st, _f in ck[keep:]:
            try:
                api.delete_file(_f, repo_id=repo, repo_type="model")
                print(f"  [hf] pruned remote {_f}", flush=True)
            except Exception:
                pass
    except Exception as e:
        print(f"  [hf] prune skipped ({type(e).__name__})", flush=True)
    return True


def load_state(path):
    with open(path, "rb") as f:
        st = pickle.load(f)
    # backward compat: v1 had raw __dict__ without version
    if "version" not in st:
        print(f"  [ckpt] legacy v1 checkpoint (no version), migrating")
        st["version"] = 1
    if st["version"] < CKPT_VERSION:
        print(f"  [ckpt] checkpoint v{st['version']} < current v{CKPT_VERSION}: fields may be missing, using defaults")
    # Re-hydrate config dataclass with defaults for new fields
    cfg_dict = st["config"]
    try:
        cfg = MoREConfig(**{k: v for k, v in cfg_dict.items() if k in MoREConfig.__dataclass_fields__})
        # fill any missing fields with defaults by re-instantiating
        for k, field in MoREConfig.__dataclass_fields__.items():
            if k not in cfg_dict:
                print(f"  [ckpt] missing field {k!r}, using default {field.default!r}")
        st["config_obj"] = cfg
    except Exception as e:
        print(f"  [ckpt] warning: could not rehydrate MoREConfig: {e}")
        st["config_obj"] = None
    return st


def _first(p):
    """pmap leaves with out_axes=(None, ...) are already single-device (replicated)."""
    return p


def schedule(step, lr, lr_min, warmup, total):
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= total:
        return lr_min
    t = (step - warmup) / max(total - warmup, 1)
    return lr_min + 0.5 * (lr - lr_min) * (1 + np.cos(np.pi * t))


def build_config(args) -> MoREConfig:
    # 12B scale presets bypass engram_kw and return factory directly (no local training needed for param inspection)
    if getattr(args, "config", None) in ("12b-3840", "12b-4096", "12b"):
        # hidden via factory + allow overrides from CLI
        hidden = 3840 if args.config in ("12b-3840", "12b") else 4096
        # optional override: --hidden 4096 or --intermediate 1024
        if getattr(args, "hidden_size", None):
            hidden = args.hidden_size
        inter = getattr(args, "intermediate_size", 1024) or 1024
        from .config import get_12b_config
        return get_12b_config(
            hidden_size=hidden,
            intermediate_size=inter,
            param_dtype=getattr(args, "param_dtype", "bfloat16"),
            compute_dtype=getattr(args, "compute_dtype", "bfloat16"),
            max_seq_len=args.seq_len,
        )
    # 500M preset: 24 flat MSA2 layers, Engram (3,5-gram) at layers 2 and 4.
    if getattr(args, "config", None) == "500m":
        from .config import get_500m_config
        return get_500m_config(
            max_seq_len=args.seq_len,
            param_dtype=getattr(args, "param_dtype", "float32"),
            compute_dtype=getattr(args, "compute_dtype", "float32"),
        )
    # Engram layer: explicit --engram_layers wins; default MSA idx 2 (3:1).
    # For 2:2 ["kda","kda","msa","msa"] pass --engram_layers 3 (2nd MSA).
    _engram_layers = getattr(args, "engram_layers", None)
    if isinstance(_engram_layers, str):
        _engram_layers = [int(x) for x in _engram_layers.split(",") if x.strip()!=""]
    # default: when --engram set without explicit layers, put on MSA layer (2) as requested
    if args.engram and _engram_layers is None:
        _engram_layers = [2]  # 3:1 layer_types ["kda","kda","msa","kda"] → MSA is idx 2
    engram_kw = dict(
        engram_enabled=args.engram,
        engram_vocab_size=args.engram_vocab_size,
        engram_max_ngram=3,
        engram_n_embed=args.engram_n_embed,
        engram_n_head=args.engram_n_head,
        engram_kernel_size=args.engram_kernel_size,
        engram_seed=args.seed,
        engram_pad_id=0,
        engram_layers=_engram_layers,
    )
    # M5 fix: dtype policy - use CLI if provided, else auto bfloat16 on TPU
    param_dtype = getattr(args, "param_dtype", "float32")
    compute_dtype = getattr(args, "compute_dtype", "float32")
    # auto-detect TPU for sensible default if user left defaults
    if param_dtype == "float32" and compute_dtype == "float32":
        try:
            devs = jax.devices()
            if any("tpu" in d.platform.lower() or "TPU" in d.device_kind for d in devs):
                # Keep params float32 for determinism but compute in bf16 for throughput
                # User can override with --param_dtype bfloat16 --compute_dtype bfloat16 for full bf16
                compute_dtype = "bfloat16"
                print(f"  [dtype] TPU detected, auto compute_dtype=bfloat16 (override with --compute_dtype)")
        except Exception:
            pass
    # --- layer pattern overrides (CLI, default = full MSA2) ---
    # --layer_pattern "kda,kda,msa,kda" restores the legacy 3:1 KDA:MSA2 mix.
    _lp = getattr(args, "layer_pattern", None)
    if isinstance(_lp, str) and _lp.strip():
        _layer_types = [t.strip().lower() for t in _lp.split(",") if t.strip()]
        assert len(_layer_types) == 4 and set(_layer_types) <= {"kda", "msa", "msa2", "mla"}, \
            f"--layer_pattern must be 4 csv of kda/msa, got {_lp!r}"
        _layer_types = ["msa" if t in ("msa2", "mla") else t for t in _layer_types]
    else:
        _layer_types = ["msa", "msa", "msa", "msa"]  # full MSA2 (paper MSA2)
    _kda_chunk = int(getattr(args, "kda_chunk_size", 512) or 512)
    _msa_block = int(getattr(args, "msa_block_size", 16) or 16)
    _msa_topk = int(getattr(args, "msa_topk", 128) or 128)
    _msa_dim = int(getattr(args, "msa_index_dim", 128) or 128)
    # MSA2 token budget = block*topk stays 2k at any seq_len (16*128=2048, paper).
    if args.config == "tinystories":
        cfg = MoREConfig(
            vocab_size=50257, hidden_size=384, intermediate_size=768,
            num_attention_heads=6, num_key_value_heads=2, head_dim=64,
            max_seq_len=args.seq_len, max_recursion_depth=4,
            num_experts=8, num_local_experts=8, num_shared_experts=1, top_k=1,
            router_hidden_size=64, kda_state_size=64, kda_chunk_size=_kda_chunk,
            layer_types=list(_layer_types),
            msa_block_size=_msa_block, msa_topk=_msa_topk, msa_index_dim=_msa_dim, msa_kl_coef=0.02,
            load_balancing_loss_coef=args.aux_coef, recursion_aux_coef=args.rec_aux_coef,
            rms_norm_eps=1e-6,
            initializer_range=0.02,
            param_dtype=param_dtype,
            compute_dtype=compute_dtype,
            **engram_kw,
        )
    else:
        # default 250M-class: H=1024, 16 heads, GQA 8 kv, inter=1072 -> ~250.5M params
        # with 2:2 pattern (override via --intermediate_size / --layer_pattern).
        _hidden = int(getattr(args, "hidden_size", None) or 1024)
        _inter = int(getattr(args, "intermediate_size", None) or 768)
        # H must stay heads*head_dim (16*64=1024); guard custom H
        _nh, _nkv, _hd = 16, 8, 64
        if _hidden == 1024:
            _nh, _nkv, _hd = 16, 8, 64
        cfg = MoREConfig(
            vocab_size=50257, hidden_size=_hidden, intermediate_size=_inter,
            num_attention_heads=_nh, num_key_value_heads=_nkv, head_dim=_hd,
            max_seq_len=args.seq_len, max_recursion_depth=4,
            num_experts=8, num_local_experts=8, num_shared_experts=1, top_k=2,
            router_hidden_size=128, kda_state_size=64, kda_chunk_size=_kda_chunk,
            layer_types=list(_layer_types),
            msa_block_size=_msa_block, msa_topk=_msa_topk, msa_index_dim=_msa_dim, msa_kl_coef=0.02,
            load_balancing_loss_coef=args.aux_coef, recursion_aux_coef=args.rec_aux_coef,
            rms_norm_eps=1e-6,
            initializer_range=0.02,
            param_dtype=param_dtype,
            compute_dtype=compute_dtype,
            **engram_kw,
        )
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tinystories", choices=["tinystories", "default", "500m", "12b-3840", "12b-4096", "12b"])
    ap.add_argument("--hidden_size", type=int, default=None, help="override hidden (12b: 3840/4096; default: 1024)")
    ap.add_argument("--intermediate_size", type=int, default=None, help="override per-expert intermediate (12b default 1024; default-config default 768; 1072 -> ~250M with 2:2)")
    ap.add_argument("--layer_pattern", type=str, default=None, help="csv layer pattern, e.g. 'kda,kda,msa,kda' for legacy 3:1 (default full MSA2)")
    ap.add_argument("--kda_chunk_size", type=int, default=512, help="KDA chunked-scan chunk (1024 for 16k keeps XLA unroll <=16)")
    ap.add_argument("--msa_block_size", type=int, default=16, help="MSA2 block size Bk (16*128=2048 constant budget)")
    ap.add_argument("--msa_topk", type=int, default=128, help="MSA2 top-k blocks (budget=Bk*topk=2048, paper)")
    ap.add_argument("--msa_index_dim", type=int, default=128, help="MSA2 index head dim d_I")
    ap.add_argument("--dry_run", action="store_true", help="for 12b: only build config + count params, no training (no local training)")
    ap.add_argument("--seq_len", type=int, default=512, help="For TPU v5e compile: 1024 <3min, 2048 <5min, 4096 <10min, 8192 ~15-30min, 16384 >2h may hit idle timeout")
    ap.add_argument("--batch_size", type=int, default=16, help="Must divide #devices when using pmap (no mesh); with --mesh batch is global")
    ap.add_argument("--total_steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_min", type=float, default=3e-5)
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--accum", type=int, default=4, help="Grad accum steps; effective tokens = batch*seq*accum")
    ap.add_argument("--aux_coef", type=float, default=0.02, help="MoE load-balancing coef (doubled from 0.01 to fix expert collapse)")
    ap.add_argument("--rec_aux_coef", type=float, default=0.07,
                    help="recursion depth-push aux: pushes router toward deeper loops (restored from 0.03 to 0.07; was 0.1)")
    ap.add_argument("--ce_chunk", type=int, default=32)
    ap.add_argument("--log_every", type=int, default=1)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--gen_every", type=int, default=1000)
    ap.add_argument("--gen_prompt", type=str, default="Once upon a time,")
    ap.add_argument("--gen_len", type=int, default=32)
    ap.add_argument("--data_dir", type=str, default="./tinystories_data")
    ap.add_argument("--out_dir", type=str, default="./jax_run")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--max_files", type=int, default=None)
    ap.add_argument("--max_stories", type=int, default=None)
    ap.add_argument("--max_tokens", type=int, default=None)
    ap.add_argument("--stream", action="store_true",
                    help="process the dataset one parquet shard at a time (peak RAM = 1 shard)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-remat", action="store_true",
                    help="disable gradient rematerialization (default: on, bounds HBM)")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--fineweb", action="store_true",
                    help="train on local FineWeb-Edu parquet (--fineweb_source)")
    ap.add_argument("--fineweb_source", type=str, default=None,
                    help="folder containing fineweb-edu-dedup-10b train-*.parquet")
    # --- SmollM corpus (HuggingFaceTB/smollm-corpus) ---
    ap.add_argument("--smollm", action="store_true",
                    help="train on HuggingFaceTB/smollm-corpus (cosmopedia-v2 + fineweb-edu-dedup via HF Hub)")
    ap.add_argument("--smollm_subsets", type=str, default="cosmopedia-v2,fineweb-edu-dedup",
                    help="comma-separated subsets of smollm-corpus (default: both)")
    ap.add_argument("--smollm_weights", type=str, default=None,
                    help="comma-separated sampling weights for subsets, e.g. '0.5,0.5' (default: equal, interleaved)")
    ap.add_argument("--smollm_max_files", type=int, default=None,
                    help="max files TOTAL across all smollm subsets (e.g. 10 for smoke)")
    ap.add_argument("--smollm_max_per_subset", type=int, default=None,
                     help="max files per subset (overrides total if set)")
    ap.add_argument("--smollm_sliding", action="store_true",
                     help="sliding window for smollm-corpus (cosmopedia-v2 104 shards): disk holds window shards only")
    ap.add_argument("--smollm_window", type=int, default=4, help="sliding window size for smollm (default 4 ~4.4GB)")
    ap.add_argument("--smollm_overlap", type=int, default=1, help="overlap shards kept across slide (default 1)")
    ap.add_argument("--smollm_no_shuffle", action="store_true", help="disable shuffle for smollm sliding order")
    ap.add_argument("--smollm2", action="store_true",
                     help="train on EleutherAI/SmolLM2-135M-10B (85 shards, 10B tokens, data/train-*.parquet)")
    ap.add_argument("--smollm2_max_files", type=int, default=None,
                     help="max files for SmolLM2 10B (e.g. 2 for smoke, 85 for full 10B)")
    ap.add_argument("--smollm2_offset", type=int, default=0,
                     help="start offset for SmolLM2 shards (for disk-friendly phased training 0,4,8...)")
    ap.add_argument("--smollm2_reuse_cache", action="store_true",
                     help="reuse 4 cache slots (smollm2_shard0..3) when doing phased 3-4 shard downloads to keep disk ~2.4GB")
    ap.add_argument("--smollm2_sliding", action="store_true",
                     help="single-session sliding window: keep optimizer/params resident, disk window=4 shards overlapped=1 (no phased save/resume)")
    ap.add_argument("--smollm2_window", type=int, default=4, help="sliding window size (shards on disk, default 4 ~2.4GB)")
    ap.add_argument("--smollm2_overlap", type=int, default=1, help="overlap shards kept across window slide (default 1)")
    ap.add_argument("--smollm2_no_shuffle", action="store_true", help="disable shuffle for sliding order (default shuffled)")
    # --- Dtype (M5) ---
    ap.add_argument("--param_dtype", type=str, default="float32", choices=["float32","bfloat16","float16"],
                    help="param storage dtype (float32 default; bfloat16 on TPU for HBM/throughput)")
    ap.add_argument("--compute_dtype", type=str, default="float32", choices=["float32","bfloat16","float16"],
                    help="matmul compute dtype (rmsnorm always float32); auto bf16 on TPU if left default")
    # --- Mesh for pjit (M4) ---
    ap.add_argument("--mesh", type=str, default=None,
                    help="pjit mesh shape like '2' (data) or '2,4' (data,model); enables FSDP sharding for H>=1024")
    # --- Engram (DeepSeek 2601.07372) ---
    ap.add_argument("--engram", action="store_true",
                    help="enable Engram 2,3-gram conditional memory (residual after embedding)")
    ap.add_argument("--engram_vocab_size", type=int, default=8192,
                    help="Engram base vocab per n-gram before prime inflation (tiny 8192, paper 646k)")
    ap.add_argument("--engram_n_embed", type=int, default=64,
                    help="Engram embedding dim per n-gram (E=(max_n-1)*n_embed)")
    ap.add_argument("--engram_n_head", type=int, default=4,
                    help="Engram heads per n-gram (D_head=n_embed//n_head)")
    ap.add_argument("--engram_kernel_size", type=int, default=4,
                     help="Engram short-conv kernel size")
    ap.add_argument("--engram_layers", type=str, default=None,
                     help="comma list of layer indices for Engram (e.g. '2' for MSA recursion layer, '1,2'); default None→global, default when --engram is '2'")
    args = ap.parse_args()

    # Boot fingerprint: proves from inside how many trainers are alive, when
    # each booted, and who launched it (parent pid). Printed FIRST so it shows
    # even if a TPU race kills this process seconds later.
    import uuid as _uuid
    import time as _btime
    _boot_id = _uuid.uuid4().hex[:8]
    print(f"  [boot] id={_boot_id} pid={os.getpid()} ppid={os.getppid()} "
          f"t={_btime.strftime('%H:%M:%S')} argv={' '.join(__import__('sys').argv[:6])}",
          flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train.log")

    # JAX compilation cache must be set BEFORE first jit — warn if set late
    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", "")
    if cache_dir:
        print(f"  [cache] JAX_COMPILATION_CACHE_DIR={cache_dir}")
    else:
        print(f"  [cache] WARNING: JAX_COMPILATION_CACHE_DIR not set — first compile will be slow. Set env before 'import jax' for caching.")
        # set a default to allow second-run caching even if set late
        os.environ["JAX_COMPILATION_CACHE_DIR"] = "/tmp/jax_cache"
        os.makedirs("/tmp/jax_cache", exist_ok=True)

    devices = jax.devices()
    # Single-process guard (defense in depth; the notebook also lockfiles):
    # refuse to train if another live `python -m jax_mokre.train` exists on
    # this VM, since concurrent trains contend for the same TPU HBM.
    try:
        import subprocess as _ps_sub
        _me = os.getpid()
        _ps = _ps_sub.run(["ps", "-eo", "pid,args"], capture_output=True,
                          text=True, timeout=10).stdout
        for _line in _ps.splitlines()[1:]:
            _parts = _line.split(None, 1)
            if len(_parts) != 2:
                continue
            try:
                _pid = int(_parts[0])
            except ValueError:
                continue
            _toks = _parts[1].split()
            if (_pid != _me and "-m" in _toks
                    and any("jax_mokre" in t for t in _toks)):
                try:
                    os.kill(_pid, 0)
                except OSError:
                    continue  # stale ps entry
                print(f"  [guard] another jax_mokre.train alive (pid={_pid}) — "
                      f"exiting to avoid TPU contention", flush=True)
                return
        print(f"  [guard] no sibling trainer (self pid={_me}) — proceeding",
              flush=True)
    except Exception as _e:
        print(f"  [guard] sibling check skipped ({_e})", flush=True)
    # FSDP/pjit handles data sharding itself — don't also pmap-reshape when mesh is set
    dist = len(devices) > 1 and not getattr(args, "mesh", None)
    if getattr(args, "mesh", None):
        print(f"  [dist] mesh set — using pjit/FSDP, pmap dist disabled (dist={dist})")
    else:
        print(f"JAX devices: {devices}  dist={dist}")
        if args.seq_len > 4096 and args.batch_size > 8:
            print(f"  [compile] WARNING: seq_len={args.seq_len} with batch {args.batch_size} will compile slowly (>20min). Consider --seq_len 2048 --batch_size 32 for fast compile, or auto chunk scaling will help but still heavy.")

    # Optional mesh for pjit path (M4): --mesh 2,4 -> (data=2, model=4)
    # For short seq (<=2048), data-only sharding OOMs with 35G HBM (pmap is 8x more efficient)
    # so auto-fallback to pmap for --mesh 8 with short seq.
    mesh = None
    if getattr(args, "mesh", None):
        # auto-fallback: data-only mesh + short seq -> use pmap instead (saves HBM)
        if args.mesh.strip() == "8" and args.seq_len <= 2048:
            print(f"  [mesh] auto-fallback: --mesh 8 with seq_len={args.seq_len} would OOM 35G (pjit data-only); using pmap instead (dist). Use --mesh 2,4 or no mesh for short seq.")
            mesh = None
        else:
            try:
                from jax.sharding import Mesh
                devs = np.array(jax.devices())
                dims = [int(x) for x in args.mesh.split(",")]
                if len(dims) == 1:
                    mesh = Mesh(devs.reshape(dims[0]), ("data",))
                elif len(dims) == 2:
                    mesh = Mesh(devs.reshape(dims[0], dims[1]), ("data", "model"))
                else:
                    raise ValueError("mesh must be like '2' or '2,4'")
                print(f"  [mesh] {mesh.axis_names} shape {mesh.shape}")
            except Exception as e:
                print(f"  [mesh] failed to create mesh {args.mesh}: {e}")
                mesh = None
        # Recompute dist if we fell back from mesh 8
        if mesh is None and getattr(args, "mesh", None):
            dist = len(devices) > 1
            print(f"  [dist] fallback active — dist={dist} (pmap will handle sharding)")
            # clear mesh arg so later code uses pmap path
            args.mesh = None

    cfg = build_config(args)
    print(f"Config: hidden={cfg.hidden_size} heads={cfg.num_attention_heads} "
          f"kv={cfg.num_key_value_heads} experts={cfg.num_local_experts} "
          f"topk={cfg.top_k} layers={len(cfg.layer_types)} depth={cfg.max_recursion_depth} "
          f"blocks={cfg.num_recursion_blocks} dtype={cfg.param_dtype}/{cfg.compute_dtype} "
          f"engram={cfg.engram_enabled} engram_layers={getattr(cfg,'engram_layers',None)} ngrams={getattr(cfg,'engram_ngrams',None)} "
          f"msa2_lookahead={cfg.msa2_lookahead}")
    if cfg.engram_enabled:
        print(f"  Engram: max_ngram={cfg.engram_max_ngram} ngrams={cfg.engram_ngrams} layers={cfg.engram_layers} (only layer 2)")
    _nh2, _ng2, _d2, _dr2, _hi2 = cfg.msa2_head_geometry
    print(f"  MSA2: Hq={_nh2} Hkv={_ng2} d_h={_d2} d_R={_dr2} d_v={_d2-_dr2} H_I={_hi2} "
          f"B={cfg.msa_block_size} k={cfg.msa_topk} C={cfg.msa2_index_window} (shared-KV MQA, exp-free indexer)")
    # dry_run for 12B: count params analytically, no allocation / no training (respects 'no local training')
    if getattr(args, "dry_run", False):
        # analytic count without materializing 12B params on CPU (would OOM 40GB)
        try:
            from .config import get_12b_config as _g
            # use analytic helper
            H, NH, NG, Hd, Inter, E = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size, cfg.num_local_experts
            per_kda = NH*Hd*H + NG*Hd*H + NG*Hd*H + H*NH*Hd + NG*(Hd+1)*H + NG*(Hd+1) + H + NG*Hd
            _nh2, _ng2, _d2, _dr2, _hi2 = cfg.msa2_head_geometry
            _first_is_msa = bool(cfg.layer_types) and cfg.layer_types[0] == "msa"
            per_msa = _nh2*_d2*H + _ng2*_d2*H + H*_nh2*(_d2-_dr2) + _hi2*cfg.msa_index_dim*H + cfg.msa_index_dim*H + _hi2*cfg.msa_index_dim + 2*cfg.msa_index_dim + H
            per_moe = E*H + E*Inter*H + E*Inter*H + E*H*Inter + Inter*H + Inter*H + H*Inter + H
            per_kda_l = per_kda + per_moe + 2*H
            per_msa_l = per_msa + per_moe + 2*H
            n_kda = cfg.layer_types.count("kda"); n_msa = cfg.layer_types.count("msa")
            total_block = n_kda*per_kda_l + n_msa*per_msa_l
            embed = cfg.vocab_size*H + H
            first = (per_msa if _first_is_msa else per_kda) + per_moe + 2*H
            last = per_moe + H
            router = H*cfg.router_hidden_size + cfg.max_recursion_depth*cfg.router_hidden_size + H
            # engram analytic via static
            from .model import _engram_static
            static = _engram_static(cfg)
            total_N = sum(static["primes_list"]); D_head = cfg.engram_n_embed // cfg.engram_n_head
            E_emb = len(cfg.engram_ngrams)*cfg.engram_n_embed if cfg.engram_ngrams else 0
            engram_p = total_N*D_head + H*E_emb*2 + H*cfg.engram_kernel_size + 3*H if cfg.engram_enabled else 0
            total = total_block + embed + first + last + router + engram_p
            per_moe_a = E*H + cfg.top_k*Inter*H + cfg.top_k*Inter*H + cfg.top_k*H*Inter + Inter*H + Inter*H + H*Inter + H
            per_kda_a = per_kda + per_moe_a + 2*H
            per_msa_a = per_msa + per_moe_a + 2*H
            active_block = n_kda*per_kda_a + n_msa*per_msa_a
            active = active_block + embed + ((per_msa if _first_is_msa else per_kda) + per_moe_a + 2*H) + (per_moe_a + H) + router + engram_p
            print(f"  [dry_run] 12B analytic: total={total/1e9:.2f}B  active={active/1e9:.2f}B  engram={engram_p/1e6:.2f}M  (no params materialized, no local training)")
            print(f"  Layers: 48 (4*12) = {n_kda} KDA + {n_msa} MSA2, each attn+MoE (16 experts top2), MoR depth 4 in middle (22+4x4+22)")
            print(f"  Hidden {cfg.hidden_size} intermediate {cfg.intermediate_size} experts {cfg.num_experts}x{cfg.top_k} -> active ratio {active/total:.1%}")
        except Exception as e:
            print(f"  [dry_run] analytic failed: {e}")
        print("  dry_run complete — no training launched (as requested 'no local training').")
        return

    rng = jax.random.PRNGKey(args.seed)

    if args.resume and os.path.exists(args.resume):
        st = load_state(args.resume)
        params = st["params"]
        opt_state = st["opt_state"]
        start_step = st["step"] + 1
        rng = st["key"]
        # L4: if checkpoint has config_obj, optionally verify compatibility
        if st.get("config_obj") is not None:
            ckpt_cfg = st["config_obj"]
            cur_cfg = cfg
            if ckpt_cfg.hidden_size != cur_cfg.hidden_size or ckpt_cfg.layer_types != cur_cfg.layer_types:
                print(f"  [ckpt] WARNING: checkpoint hidden {ckpt_cfg.hidden_size} layers {ckpt_cfg.layer_types} != current {cur_cfg.hidden_size} {cur_cfg.layer_types}")
        print(f"Resumed from {args.resume} at step {start_step} (v{st.get('version',1)})")
        # Resume device_put: pickle restores HOST-numpy params/opt -> put on device ONCE.
        # Without this, pmap H2D-transfers ~1.5GB every micro-step: resumed phases run
        # ~10x slow and churn fragments HBM -> E0101. Fresh phases are immune
        # (init_model arrays stay device-resident). Mesh path below re-shards anyway.
        params = jax.tree_util.tree_map(lambda x: jax.device_put(x) if isinstance(x, np.ndarray) else x, params)
        opt_state = jax.tree_util.tree_map(lambda x: jax.device_put(x) if isinstance(x, np.ndarray) else x, opt_state)
        jax.block_until_ready((params, opt_state))
        print("  [ckpt] params/opt resident device buffers (single transfer, reused)")
    else:
        params = M.init_model(cfg, rng)
        rng, _ = jax.random.split(rng)
        start_step = 0
        opt_state = None
        print(f"Initialized model: {M.count_params(params):,} params")

    base_opt = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.inject_hyperparams(optax.adamw)(learning_rate=0.0, b1=0.9, b2=0.95, eps=1e-8, weight_decay=args.weight_decay),
    )
    opt = optax.MultiSteps(base_opt, every_k_schedule=args.accum)

    if opt_state is None:
        opt_state = opt.init(params)

    # Choose pjit vs pmap path
    if mesh is not None:
        step_fn = make_train_step_pjit(cfg, opt, args.ce_chunk, mesh=mesh, remat=not args.no_remat)
        # Optionally shard params for pjit (best-effort)
        if len(mesh.devices) > 1:
            try:
                from jax.sharding import PartitionSpec as P, NamedSharding
                # Shard params eagerly for pjit
                param_shardings = _make_param_shardings(params, mesh)
                params = jax.device_put(params, param_shardings)
                opt_state = jax.device_put(opt_state, jax.tree_util.tree_map(lambda _: NamedSharding(mesh, P()), opt_state) if hasattr(opt_state, "_fields") else opt_state)
                print(f"  [pjit] params sharded on mesh {mesh.axis_names}")
            except Exception as e:
                print(f"  [pjit] shard put failed ({e}), using replicated")
    else:
        step_fn = make_train_step(cfg, opt, args.ce_chunk, dist, remat=not args.no_remat)
    gen_fn = make_gen_step(cfg)

    from transformers import GPT2TokenizerFast
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    if args.smollm:
        subsets = [s.strip() for s in args.smollm_subsets.split(",") if s.strip()]
        weights = None
        if args.smollm_weights:
            weights = [float(w) for w in args.smollm_weights.split(",")]
            assert len(weights) == len(subsets), "--smollm_weights must match --smollm_subsets length"
            s = sum(weights)
            weights = [w/s for w in weights]
        print(f"Dataset: HuggingFaceTB/smollm-corpus subsets={subsets} weights={weights}")
        if getattr(args, "smollm_sliding", False):
            # sliding window for cosmopedia-v2 (104 shards, ~28B tokens): disk holds
            # window shards only (~4x1.1GB=4.4GB), resume-aware via skip_steps=start_step.
            _sub = subsets[0] if subsets else "cosmopedia-v2"
            assert len(subsets) == 1, "--smollm_sliding requires single subset (use --smollm_subsets cosmopedia-v2)"
            data_iter = D.sliding_smollm_iter(tokenizer, args.data_dir, _sub,
                                              args.batch_size, args.seq_len,
                                              args.total_steps, window=args.smollm_window,
                                              overlap=args.smollm_overlap,
                                              shuffle=not args.smollm_no_shuffle,
                                              rng=np.random.default_rng(args.seed),
                                              skip_steps=start_step)
            print(f"Dataset: HuggingFaceTB/smollm-corpus SLIDING subset={_sub} window={args.smollm_window} overlap={args.smollm_overlap} (start_step={start_step}, total={args.total_steps} steps)")
        elif weights is not None and len(subsets) == 2:
            # weighted mixture: download each subset's shards separately so weights matter
            shards_a = D.ensure_smollm_shards(tokenizer, args.data_dir,
                                              subsets=[subsets[0]],
                                              max_files_per_subset=args.smollm_max_per_subset,
                                              max_files_total=args.smollm_max_files)
            shards_b = D.ensure_smollm_shards(tokenizer, args.data_dir,
                                              subsets=[subsets[1]],
                                              max_files_per_subset=args.smollm_max_per_subset,
                                              max_files_total=args.smollm_max_files)
            n_shards = len(shards_a) + len(shards_b)
            steps_per_shard = max(int(np.ceil(args.total_steps / max(n_shards, 1))), 1)
            data_iter = D.mixture_stream_iter(shards_a, shards_b,
                                              args.batch_size, args.seq_len,
                                              steps_per_shard,
                                              weight_a=weights[0])
            print(f"  mixture_stream: {len(shards_a)} + {len(shards_b)} shards, "
                  f"weight_a={weights[0]:.2f} steps_per_shard={steps_per_shard}")
        else:
            shards = D.ensure_smollm_shards(tokenizer, args.data_dir,
                                            subsets=subsets,
                                            max_files_per_subset=args.smollm_max_per_subset,
                                            max_files_total=args.smollm_max_files)
            n_shards = len(shards)
            steps_per_shard = max(int(np.ceil(args.total_steps / n_shards)), 1)
            data_iter = D.stream_iter(shards, args.batch_size, args.seq_len,
                                      steps_per_shard)
            print(f"Dataset: smollm-corpus streamed across {n_shards} shard(s), "
                  f"{steps_per_shard} steps/shard (uniform interleave)")
    elif args.fineweb:
        if not args.fineweb_source:
            raise SystemExit("--fineweb requires --fineweb_source=<folder of train-*.parquet>")
        shards = D.ensure_fineweb_shards(tokenizer, args.data_dir,
                                         args.fineweb_source,
                                         max_shards=args.max_files)
        n_shards = len(shards)
        steps_per_shard = max(int(np.ceil(args.total_steps / n_shards)), 1)
        data_iter = D.stream_iter(shards, args.batch_size, args.seq_len,
                                  steps_per_shard)
        print(f"Dataset: FineWeb-Edu streamed across {n_shards} shard(s), "
              f"{steps_per_shard} steps/shard")
    elif args.smollm2:
        if getattr(args, "smollm2_sliding", False):
            # sliding window with resume: skip to shard window containing start_step
            data_iter = D.sliding_smolm2_iter(tokenizer, args.data_dir, args.batch_size, args.seq_len,
                                              args.total_steps, window=args.smollm2_window, overlap=args.smollm2_overlap,
                                              shuffle=not args.smollm2_no_shuffle, rng=np.random.default_rng(args.seed),
                                              skip_steps=start_step)
            print(f"Dataset: EleutherAI/SmolLM2-135M-10B SLIDING window={args.smollm2_window} overlap={args.smollm2_overlap} (85 shards, start_step={start_step}, total={args.total_steps} steps)")
        else:
            shards = D.ensure_smolm2_shards(tokenizer, args.data_dir, max_files=args.smollm2_max_files, offset=args.smollm2_offset, reuse_cache_slot=args.smollm2_reuse_cache)
            n_shards = len(shards)
            steps_per_shard = max(int(np.ceil(args.total_steps / max(n_shards, 1))), 1)
            data_iter = D.stream_iter(shards, args.batch_size, args.seq_len, steps_per_shard)
            print(f"Dataset: EleutherAI/SmolLM2-135M-10B streamed across {n_shards} shard(s) offset={args.smollm2_offset} reuse={args.smollm2_reuse_cache}, {steps_per_shard} steps/shard (~10B tokens, 85 shards disk-friendly 3-4 at a time)")
    elif args.synthetic:
        rngd = np.random.default_rng(args.seed)
        tokens = rngd.integers(0, cfg.vocab_size, size=100_000, dtype=np.uint16)
        data_iter = D.make_iter(tokens, args.batch_size, args.seq_len)
        print("Dataset: synthetic")
    else:
        if args.stream:
            shards = D.ensure_shards(args.split, tokenizer, args.data_dir,
                                     max_files=args.max_files,
                                     max_stories=args.max_stories)
            n_shards = len(shards)
            steps_per_shard = max(int(np.ceil(args.total_steps / n_shards)), 1)
            data_iter = D.stream_iter(shards, args.batch_size, args.seq_len,
                                      steps_per_shard)
            print(f"Dataset: {args.split} streamed across {n_shards} shard(s), "
                  f"{steps_per_shard} steps/shard")
        else:
            tokens = D.ensure_tokens(args.split, tokenizer, args.data_dir,
                                     max_files=args.max_files,
                                     max_stories=args.max_stories,
                                     max_tokens=args.max_tokens)
            data_iter = D.make_iter(tokens, args.batch_size, args.seq_len)
            print(f"Dataset: {args.split} tokens={tokens.shape[0]:,}")

    per = max(args.batch_size // len(devices), 1)
    if dist and args.batch_size % len(devices) != 0:
        raise SystemExit(
            f"--batch_size {args.batch_size} must be divisible by "
            f"{len(devices)} device(s); got per-device batch {per}")
    step_tokens = per * args.seq_len * len(devices)

    step = start_step
    losses = []
    last_good = (params, opt_state)
    t0 = time.time()
    t0_steps = step  # micro-steps done at last log line (for honest tok/s)

    def log(step_, loss, aux, lr_, tok_per_s, breakdown=None):
        line = f"step={step_} loss={float(loss):.4f} aux={float(aux):.5f} lr={lr_:.2e} tok/s={tok_per_s:.0f}"
        if breakdown is not None:
            # decomposed aux (H2): first / router_lb / router_push / block / last
            bd = {k: float(v) for k, v in breakdown.items()}
            line += f" aux_bd=[first={bd['first']:.4f} lb={bd['router_lb']:.4f} push={bd['router_push']:.4f} block={bd['block']:.4f} last={bd['last']:.4f}]"
        # flush=True: stdout is block-buffered when not a TTY. Kaggle SIGKILLs at the
        # 9h limit, so unflushed lines are LOST from the log viewer (v8 lost 1060 steps).
        # train.log (the file) always had them; only the viewer went missing.
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    def sample(step_):
        ids = tokenizer.encode(args.gen_prompt, add_special_tokens=False)
        ids = np.asarray(ids[:16], dtype=np.int32)[None, :]
        gen_params = params
        out = list(ids[0])
        for _ in range(args.gen_len):
            nxt = np.asarray(gen_fn(gen_params, ids))
            out.append(int(nxt[0]))
            ids = np.concatenate([ids, nxt[:, None]], axis=1)[:, -cfg.max_seq_len:]
        text = tokenizer.decode(out)
        print(f"  sample@{step_}: {text!r}", flush=True)
        with open(log_path, "a") as f:
            f.write(f"sample@{step_}: {text!r}\n")

    # Pre-compile keepalive: heartbeat every 60s during XLA compilation (no dummy step)
    # Previous warmup dummy caused 35G HBM OOM on data-only mesh (full-batch compilation)
    # so we only heartbeat and let the first real step compile.
    print(f"  [compile] starting first step compilation (seq_len={args.seq_len}, batch={args.batch_size}, mesh={'yes' if mesh else 'no'} — this may take 3-15min)...", flush=True)
    import threading as _th, time as _time2
    _compile_t0 = time.time()
    _stop_hb = _th.Event()
    def _hb():
        while not _stop_hb.wait(60):
            elapsed = time.time() - _compile_t0
            print(f"  [compile heartbeat] {elapsed:.0f}s compiling... (TPU idle watchdog: still alive)", flush=True)
    _hb_thread = _th.Thread(target=_hb, daemon=True)
    _hb_thread.start()
    # TPU keep-alive: Kaggle kills the TPU after 2h idle, and XLA compilation of
    # a 16k-context step is host-side (TPU idle). Every 5 min run a trivial TPU
    # op from THIS process (safe: same process that owns the TPU) to reset the
    # idle watchdog. Stopped together with the heartbeat after the first step.
    _stop_ka = _th.Event()
    def _keepalive():
        while not _stop_ka.wait(300):
            try:
                _t = jax.device_put(jnp.ones((32, 32), dtype=jnp.float32))
                jax.block_until_ready(_t + 1)
            except Exception:
                pass
    _ka_thread = _th.Thread(target=_keepalive, daemon=True)
    _ka_thread.start()
    # No dummy compile — first real step will compile. Heartbeat will be stopped after first step completes.

    while step < args.total_steps:
        x, y = next(data_iter)
        # Mesh (pjit/FSDP) handles sharding via NamedSharding, keep (B,S) 2D; pmap uses (devices, per, S) 3D
        if mesh is not None:
            # keep 2D (B=8, S=16384) — device_put with data_sharding will shard axis 0 across mesh['data']
            x = jnp.asarray(x)
            y = jnp.asarray(y)
        elif dist:
            x = x.reshape(len(devices), -1, args.seq_len)
            y = y.reshape(len(devices), -1, args.seq_len)
            x = jnp.asarray(x)
            y = jnp.asarray(y)
        else:
            x = x[:per]
            y = y[:per]
            x = jnp.asarray(x)
            y = jnp.asarray(y)
        lr = schedule(step, args.lr, args.lr_min, args.warmup_steps, args.total_steps)
        lr = jnp.asarray(lr, dtype=jnp.float32)

        params, opt_state, loss, ce, aux = step_fn(params, opt_state, x, y, lr)
        # Stop heartbeat after first successful compilation (first step may take 3-15min)
        if step == start_step:
            _stop_hb.set()
            _stop_ka.set()
            print(f"  [compile] first step compiled in {time.time()-_compile_t0:.1f}s, heartbeat stopped", flush=True)

        loss_v = float(np.asarray(loss).mean())
        if np.isfinite(loss_v):
            last_good = (params, opt_state)
        else:
            params, opt_state = last_good
            args.lr = max(args.lr * 0.5, 1e-6)
            print(f"  !! NaN at step {step}: loss={loss_v}; lr halved to {args.lr}")
            with open(log_path, "a") as f:
                f.write(f"step={step} loss=NaN lr_halved lr={args.lr:.2e}\n")

        losses.append(loss_v)
        step += 1

        if step % args.log_every == 0 or step == start_step + 1:
            # t0 may span several steps: count exact micro-steps since last log
            tok_per_s = step_tokens * max(step - t0_steps, 1) / max(time.time() - t0, 1e-6)
            breakdown = None
            # H2: decomposed aux logging (only single-device to avoid pmap overhead)
            if not dist:
                try:
                    _, _, _, breakdown = M.forward(cfg, params, x, training=True, return_aux_breakdown=True)
                except Exception:
                    breakdown = None
            log(step, loss_v, float(np.asarray(aux).mean()),
                lr, tok_per_s, breakdown)
            t0 = time.time()
            t0_steps = step

        if step % args.ckpt_every == 0:
            _ckpt_path = os.path.join(args.out_dir, f"ckpt_{step}.pkl")
            save_state(_ckpt_path, cfg,
                       params,
                       opt_state, step, rng)
            # publish to the Hub so the NEXT Kaggle version resumes from here
            hf_publish(_ckpt_path,
                       os.environ.get("HF_CKPT_REPO", ""),
                       os.environ.get("HF_TOKEN", ""))
            # rotation: each ckpt is ~3-4GB (params+Adam); keep newest 2 so a
            # 218k-step run with ckpt_every=1400 (~156 ckpts) can't fill disk.
            try:
                import glob as _g2
                import re as _re2
                def _cs(_p):
                    _m = _re2.search(r"ckpt_(\d+)\.pkl", _p)
                    return int(_m.group(1)) if _m else -1
                _all = sorted(_g2.glob(os.path.join(args.out_dir, "ckpt_*.pkl")),
                              key=_cs)
                for _old in _all[:-2]:
                    try:
                        os.remove(_old)
                        print(f"  [ckpt] rotated out {os.path.basename(_old)}",
                              flush=True)
                    except OSError:
                        pass
            except Exception as _e:
                print(f"  [ckpt] rotation skipped ({_e})", flush=True)

        if step % args.gen_every == 0:
            sample(step)

        if step >= args.total_steps:
            break

    save_state(os.path.join(args.out_dir, "final.pkl"), cfg,
               params,
               opt_state, step, rng)
    print(f"Done. {step} steps. final avg loss (last 50): {np.mean(losses[-50:]):.4f}")


if __name__ == "__main__":
    main()
