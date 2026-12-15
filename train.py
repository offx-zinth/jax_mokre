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

# Persistent XLA compilation cache: MUST be set before `import jax` so every
# run/session reuses compiled kernels (same shapes/seq buckets). Defaults to
# ./jax_cache in cwd (Kaggle /kaggle/working); optionally synced to/from the
# HF hub repo in HF_CKPT_REPO (see _hf_download_cache in main).
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(os.getcwd(), "jax_cache"))
os.makedirs(os.environ["JAX_COMPILATION_CACHE_DIR"], exist_ok=True)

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
    # Legacy recursion (len-4 block / recursive-24) already rematerializes
    # per layer inside forward (_ckpt_mor); an outer remat here would
    # recompute the whole forward again in backward (double recompute).
    _legacy = len(cfg.layer_types) == 4 or M._is_recursive_24(cfg)
    fwd = jax.remat(_fwd) if (remat and not _legacy) else _fwd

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


def _make_shardings(tree, mesh):
    """FSDP sharding pytree: shard each array leaf on the mesh "model" axis
    along its first dimension divisible by the model-axis size (replicated
    if none / no model axis). Works for params and optimizer state (moments
    mirror param shapes); non-array leaves (optax counts) pass through.

    Expert weights (E,M,H): axis0 (E) when divisible, else axis1 — either is
    ZeRO-3 sharding (GSPMD all-gathers per matmul). Embed (50257,H): axis0
    indivisible -> hidden axis. This is the memory win on v5e-8: states
    (params+grads+Adam) drop from ~29GB replicated to ~29GB/n_model per
    device for this ~2.9B bf16 preset."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    if mesh is None or "model" not in mesh.axis_names:
        return jax.tree_util.tree_map(
            lambda v: NamedSharding(mesh, P()) if isinstance(v, jax.Array) else v, tree)
    ms = mesh.shape["model"]
    def _spec(v):
        if not isinstance(v, jax.Array) or v.ndim == 0:
            return v if not isinstance(v, jax.Array) else NamedSharding(mesh, P())
        for ax in range(v.ndim):
            if v.shape[ax] % ms == 0:
                spec = [None] * v.ndim
                spec[ax] = "model"
                return NamedSharding(mesh, P(*spec))
        return NamedSharding(mesh, P())
    return jax.tree_util.tree_map(_spec, tree)


def _make_param_shardings(params, mesh):
    return _make_shardings(params, mesh)


def make_train_step_pjit(cfg, opt, ce_chunk, mesh=None, remat=True, params=None, opt_state=None):
    """pjit DP+FSDP step on an explicit mesh (axes "data" and/or "model").

    Params/optimizer state are sharded on "model" (ZeRO-3/FSDP via
    _make_shardings, in AND out shardings so buffers stay sharded across
    steps — no per-step all-gather-to-replicated); batch is sharded on
    "data". Local losses/grads are scaled by 1/data_degree inside the step
    so GSPMD's all-reduce yields the global-batch mean (matching pmap pmean).

    Requires example params/opt_state pytrees to derive shardings; falls
    back to plain jit if mesh/params are missing or sharding construction
    fails (caller in main() passes both and device_puts sharded state).
    """
    loss_fn = make_loss_fn(cfg, ce_chunk, remat)
    has_data = mesh is not None and "data" in mesh.axis_names
    ndata = mesh.shape["data"] if has_data else 1

    def step(params, opt_state, x, y, lr):
        (loss, (ce, aux)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, x, y)
        if has_data and ndata > 1:
            # Local mean -> global mean: GSPMD all-reduces (sums) replicated
            # outputs/grads across the data axis, so scale by 1/ndata here.
            # (jax.lax.psum by axis_name is shard_map-only; not used.)
            grads = jax.tree_util.tree_map(lambda g: g / ndata, grads)
            loss, ce, aux = loss / ndata, ce / ndata, aux / ndata
        opt_state = _set_lr_in_state(opt_state, lr)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, ce, aux

    if mesh is None or params is None or opt_state is None:
        return jax.jit(step)
    from jax.sharding import NamedSharding, PartitionSpec as P
    try:
        param_sh = _make_shardings(params, mesh)
        opt_sh = _make_shardings(opt_state, mesh)
        data_sharding = NamedSharding(mesh, P("data", None) if has_data else P())
        jitted = jax.jit(
            step,
            in_shardings=(param_sh, opt_sh, data_sharding, data_sharding, None),
            out_shardings=(param_sh, opt_sh, None, None, None),
        )
        def run(*a):
            with jax.set_mesh(mesh):
                return jitted(*a)
        return run
    except Exception as e:
        print(f"  [pjit] warning: could not create sharded jit ({e}), falling back to jit")
        return jax.jit(step)


def make_gen_step(cfg, param_shardings=None, mesh=None):
    def step(params, ids):
        logits, _, _ = M.forward(cfg, params, ids, training=False)
        return jnp.argmax(logits[:, -1, :], axis=-1)
    if param_shardings is not None and mesh is not None:
        jitted = jax.jit(step, in_shardings=(param_shardings, None), out_shardings=None)
        def run(params, ids):
            with jax.set_mesh(mesh):
                return jitted(params, ids)
        return run
    return jax.jit(step)


CKPT_VERSION = 2

def save_state(path, cfg, params, opt_state, step, key, include_opt=True):
    import dataclasses
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # L4 fix: explicit asdict + version tag, not raw __dict__
    cfg_dict = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg.__dict__)
    # Atomic: write tmp + fsync + replace, so a crash mid-save never
    # corrupts the previous good checkpoint (Kaggle session kills).
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({
            "version": CKPT_VERSION,
            "config": cfg_dict,
            "params": params,
            "opt_state": opt_state if include_opt else None,
            "step": step,
            "key": key,
        }, f, protocol=4)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    print(f"  checkpoint v{CKPT_VERSION} -> {path}{' (params-only)' if not include_opt else ''}")


def _pack_tree_chunks(tree, max_bytes=512 * 1024 * 1024):
    """Serialize an array pytree to in-memory ZIP chunks (no disk).

    Returns (chunks, treedef_b64, paths): chunks = [(bytes, [leaf_idx...])],
    paths = [tuple,...] for array leaves in flatten order. Pure/numpy-only
    so it is unit-testable without network or TPU."""
    import base64
    import io
    import zipfile
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    arr_leaves = [l for l in leaves if isinstance(l, jax.Array)]
    paths = []
    def _collect(path, leaf):
        if isinstance(leaf, jax.Array):
            paths.append(tuple(str(p) for p in path))
        return leaf
    jax.tree_util.tree_map_with_path(_collect, tree)
    chunks, buf, idxs, nbytes = [], io.BytesIO(), [], 0
    zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED)
    for li, leaf in enumerate(arr_leaves):
        arr = np.asarray(leaf)
        if idxs and nbytes + arr.nbytes > max_bytes:
            zf.close(); chunks.append((buf.getvalue(), idxs)); buf = io.BytesIO(); zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED); idxs, nbytes = [], 0
        bio = io.BytesIO(); np.save(bio, arr)
        zf.writestr(f"a{li}.npy", bio.getvalue())
        idxs.append(li); nbytes += arr.nbytes
    if idxs:
        zf.close(); chunks.append((buf.getvalue(), idxs))
    else:
        zf.close()
    return chunks, base64.b64encode(pickle.dumps(treedef)).decode(), paths


def _unpack_tree_chunks(chunks, treedef_b64, n_leaves):
    """Inverse of _pack_tree_chunks for one tree (given its chunk list)."""
    import base64
    import io
    import zipfile
    out = [None] * n_leaves
    for data, _idxs in chunks:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                li = int(name[1:-4])
                arr = np.load(io.BytesIO(z.read(name)))
                if arr.dtype.kind == "V" and arr.dtype.itemsize == 2:  # bf16 saved as void2
                    import ml_dtypes
                    arr = arr.view(ml_dtypes.bfloat16)
                out[li] = jnp.asarray(arr)
    treedef = pickle.loads(base64.b64decode(treedef_b64))
    return jax.tree_util.tree_unflatten(treedef, out)


def hf_save_state_direct(repo, token, cfg, params, opt_state, step, key, include_opt=True, api=None):
    """Stream a full checkpoint straight to HF Hub — nothing touches disk.

    Leaves are packed into <=512MB in-memory ZIP chunks (peak RAM ~1GB) and
    uploaded one by one; manifest.json goes LAST (commit marker: a step
    without manifest is incomplete and ignored on resume). Remote rotation
    keeps newest 2 step dirs. `api` injectable for tests."""
    import dataclasses
    import io
    import json as _json
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
    manifest = {"step": int(step), "key": [int(x) for x in np.asarray(key).tolist()],
                "cfg": dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg.__dict__),
                "chunks": []}
    for tree_name, tree in (("params", params), ("opt", opt_state if include_opt else None)):
        if tree is None:
            manifest[tree_name + "_treedef"] = None
            manifest[tree_name + "_paths"] = []
            continue
        chunks, td_b64, paths = _pack_tree_chunks(tree)
        manifest[tree_name + "_treedef"] = td_b64
        manifest[tree_name + "_paths"] = [list(p) for p in paths]
        for ci, (data, _idxs) in enumerate(chunks):
            fname = f"ckpt/step{int(step)}/{tree_name}_{ci}.npz"
            api.upload_file(path_or_fileobj=io.BytesIO(data), path_in_repo=fname,
                            repo_id=repo, repo_type="model")
            manifest["chunks"].append({"file": fname, "tree": tree_name})
    api.upload_file(path_or_fileobj=io.BytesIO(_json.dumps(manifest).encode()),
                    path_in_repo=f"ckpt/step{int(step)}/manifest.json",
                    repo_id=repo, repo_type="model")
    # remote rotation: keep newest 2 step dirs (best-effort)
    try:
        from huggingface_hub import list_repo_files
        import re as _re
        files = list_repo_files(repo, repo_type="model", token=token)
        steps = sorted({int(m.group(1)) for f in files for m in [_re.match(r"ckpt/step(\d+)/", f)] if m})
        for s in steps[:-2]:
            for f in files:
                if f.startswith(f"ckpt/step{s}/"):
                    api.delete_file(f, repo_id=repo, repo_type="model")
    except Exception as e:
        print(f"  [hf-ckpt] remote prune skipped ({type(e).__name__})", flush=True)
    print(f"  [hf-ckpt] step {step} streamed to HF {repo} (no local file)", flush=True)


def hf_load_state(repo, token, step=None):
    """Load a direct-to-HF checkpoint (see hf_save_state_direct)."""
    import io
    import json as _json
    import zipfile
    from huggingface_hub import hf_hub_download, list_repo_files
    import re as _re
    files = list_repo_files(repo, repo_type="model", token=token)
    mans = sorted({int(m.group(1)) for f in files for m in [_re.match(r"ckpt/step(\d+)/manifest\.json$", f)] if m})
    if not mans:
        raise FileNotFoundError(f"no ckpt/step*/manifest.json in {repo}")
    use_step = int(step) if step is not None else mans[-1]
    mp = hf_hub_download(repo, f"ckpt/step{use_step}/manifest.json", repo_type="model", token=token)
    manifest = _json.loads(open(mp, "rb").read())
    trees = {}
    for tree_name in ("params", "opt"):
        td = manifest.get(tree_name + "_treedef")
        if td is None:
            trees[tree_name] = None
            continue
        n_leaves = len(manifest[tree_name + "_paths"])
        chunks = []
        for ci, ch in enumerate([c for c in manifest["chunks"] if c["tree"] == tree_name]):
            fp = hf_hub_download(repo, ch["file"], repo_type="model", token=token)
            chunks.append((open(fp, "rb").read(), None))
        trees[tree_name] = _unpack_tree_chunks(chunks, td, n_leaves)
    st = {"version": CKPT_VERSION, "params": trees["params"], "opt_state": trees["opt"],
          "step": int(manifest.get("step", use_step)), "key": jax.random.PRNGKey(0)}
    try:
        st["key"] = jax.numpy.asarray(manifest["key"], dtype=jax.numpy.uint32)
    except Exception:
        pass
    try:
        cfgd = manifest.get("cfg") or {}
        st["config_obj"] = MoREConfig(**{k: v for k, v in cfgd.items() if k in MoREConfig.__dataclass_fields__})
    except Exception:
        st["config_obj"] = None
    return st


def _zip_cache(cache_dir, zip_path):
    import zipfile
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for root, _dirs, files in os.walk(cache_dir):
            for fn in files:
                fp = os.path.join(root, fn)
                z.write(fp, os.path.relpath(fp, cache_dir))


def _hf_download_cache(cache_dir, repo, token):
    """Pull jax_cache.zip from HF hub into cache_dir (before first compile)."""
    try:
        if os.path.isdir(cache_dir) and os.listdir(cache_dir):
            print(f"  [cache] local cache present ({len(os.listdir(cache_dir))} files), skipping HF download", flush=True)
            return
        from huggingface_hub import hf_hub_download
        zp = hf_hub_download(repo, "jax_cache.zip", repo_type="model", token=token)
        import zipfile
        with zipfile.ZipFile(zp) as z:
            z.extractall(cache_dir)
        print(f"  [cache] restored compilation cache from HF {repo}", flush=True)
    except Exception as e:
        print(f"  [cache] HF cache download skipped ({type(e).__name__}: {str(e)[:120]})", flush=True)


def _hf_upload_cache_async(cache_dir, repo, token):
    """Background zip (stored, no CPU compression) + upload of compile cache."""
    import tempfile
    import threading
    def _job():
        try:
            zp = os.path.join(tempfile.gettempdir(), "jax_cache.zip")
            _zip_cache(cache_dir, zp)
            from huggingface_hub import HfApi
            HfApi(token=token).upload_file(path_or_fileobj=zp, path_in_repo="jax_cache.zip",
                                            repo_id=repo, repo_type="model")
            print("  [cache] uploaded jax_cache.zip to HF", flush=True)
        except Exception as e:
            print(f"  [cache] HF cache upload skipped ({type(e).__name__}: {str(e)[:120]})", flush=True)
    threading.Thread(target=_job, daemon=True).start()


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


def _seq_bucket(progress, start=2048, final=1000000):
    """Log curriculum bucket: start -> final (1M) geometric in training
    progress, snapped down to a power-of-two multiple of start (final
    bucket is exactly `final`). Attention budget stays fixed at
    msa_block_size*msa_topk tokens/query (2048 in the 500m preset) at
    every bucket — only the training window grows."""
    if progress >= 1.0:
        return int(final)
    if progress <= 0.0 or final <= start:
        return int(start)
    seq = start * (final / start) ** progress
    b = start * (2 ** int(np.floor(np.log2(max(seq / start, 1.0)))))
    return int(min(b, final))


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
    # 500M preset: recursive 24-block x depth4, Engram (3,5-gram) at layers 2 and 4.
    if getattr(args, "config", None) == "500m":
        from .config import get_500m_config
        return get_500m_config(
            max_seq_len=args.seq_len,
            param_dtype=getattr(args, "param_dtype", "bfloat16"),
            compute_dtype=getattr(args, "compute_dtype", "bfloat16"),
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
    param_dtype = getattr(args, "param_dtype", "bfloat16")
    compute_dtype = getattr(args, "compute_dtype", "bfloat16")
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
    ap.add_argument("--seq_len", type=int, default=None, help="start seq len (default: 2048 for --config 500m, else 512); with --seq_schedule log this is the warmup length")
    ap.add_argument("--seq_final", type=int, default=1000000, help="final seq len for --seq_schedule log (default 1M)")
    ap.add_argument("--seq_schedule", type=str, default=None, choices=["fixed", "log"], help="seq curriculum: log = geometric growth start->seq_final bucketed by powers of two (default: log for --config 500m, else fixed); attention budget stays msa_block*topk tokens")
    ap.add_argument("--batch_size", type=int, default=None, help="global batch (default: 8/device multi-device, 16 single); must divide #devices under pmap, data-axis under mesh")
    ap.add_argument("--total_steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_min", type=float, default=3e-5)
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--accum", type=int, default=None, help="Grad accum steps (default: 1 multi-device, 4 single); effective tokens = batch*seq*accum")
    ap.add_argument("--aux_coef", type=float, default=0.02, help="MoE load-balancing coef (doubled from 0.01 to fix expert collapse)")
    ap.add_argument("--rec_aux_coef", type=float, default=0.07,
                    help="recursion depth-push aux: pushes router toward deeper loops (restored from 0.03 to 0.07; was 0.1)")
    ap.add_argument("--ce_chunk", type=int, default=32)
    ap.add_argument("--log_every", type=int, default=10, help="log + host-sync cadence (steps); loss syncs only here to keep TPU dispatch async")
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--ckpt_mode", type=str, default="auto", choices=["auto", "full", "params"], help="checkpoint contents: auto=params-only when free disk <45GB (Kaggle 20GB working), else full; params-only resume loses Adam moments (brief relearn)")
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
    ap.add_argument("--rolling_window", type=int, default=4, help="TinyStories stream: rolling window of tokenized shards in RAM (0=legacy load-all stream_iter; background tokenization prefetch)")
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
    ap.add_argument("--param_dtype", type=str, default="bfloat16", choices=["float32","bfloat16","float16"],
                    help="param storage dtype (bfloat16 default)")
    ap.add_argument("--compute_dtype", type=str, default="bfloat16", choices=["float32","bfloat16","float16"],
                    help="matmul compute dtype (bfloat16 default; rmsnorm always float32)")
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

    # Compilation cache dir was set pre-import (top of file); pull the shared
    # zip from HF before first compile so this session reuses prior kernels.
    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", "")
    print(f"  [cache] JAX_COMPILATION_CACHE_DIR={cache_dir}")
    _hf_repo = os.environ.get("HF_CKPT_REPO", "")
    _hf_token = os.environ.get("HF_TOKEN", "")
    if _hf_repo and _hf_token:
        _hf_download_cache(cache_dir, _hf_repo, _hf_token)

    devices = jax.devices()
    # Resolve seq-start / schedule (500m: 2k warmup -> 1M log; else fixed 512).
    if args.seq_len is None:
        args.seq_len = 2048 if args.config == "500m" else 512
    if args.seq_schedule is None:
        args.seq_schedule = "log" if args.config == "500m" else "fixed"
    # Machine-adaptive policy from measured resources (Kaggle v5e-8 host:
    # 20GB working disk, RAM/CPU vary by VM allocation — measured, not assumed).
    try:
        import shutil as _shutil
        _du = _shutil.disk_usage(os.getcwd())
        _free_gb = _du.free / 1e9
        _ram_gb = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
        print(f"  [resources] cpu={os.cpu_count()} ram~{_ram_gb:.1f}GB disk_free={_free_gb:.1f}GB/{_du.total/1e9:.1f}GB cwd={os.getcwd()}", flush=True)
    except Exception:
        _free_gb = 999.0
    _include_opt = (args.ckpt_mode == "full") or (args.ckpt_mode == "auto" and _free_gb >= 45)
    print(f"  [ckpt] mode={'full' if _include_opt else 'params-only'} (free disk {_free_gb:.1f}GB; latest-2; HF direct {'on' if (_hf_repo and _hf_token) else 'off'})", flush=True)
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
    # Mesh: explicit --mesh wins; otherwise auto DP+FSDP on >=8 devices.
    # v5e-8 = 16 devices, 128GiB total HBM (16GiB/chip): replicated bf16
    # states (~29GB incl. grad buffer for this ~2.9B preset) cannot fit a
    # chip, so FSDP (model axis) is required. Auto: model=min(8,ndev),
    # data=ndev//model (16 dev -> data2 x model8, states ~3.7GB/device).
    mesh = None
    if getattr(args, "mesh", None):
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
            args.mesh = None
    elif len(devices) >= 8:
        try:
            from jax.sharding import Mesh
            devs = np.array(jax.devices())
            _md = min(8, len(devices))
            mesh = Mesh(devs.reshape(len(devices) // _md, _md), ("data", "model"))
            print(f"  [mesh] auto DP+FSDP {mesh.axis_names} shape {mesh.shape} on {len(devices)} devices (128GiB HBM slice: FSDP required, replicated states ~29GB/chip would OOM)")
        except Exception as e:
            print(f"  [mesh] auto mesh failed ({e}); falling back to pmap DP")
            mesh = None
    dist = len(devices) > 1 and mesh is None
    print(f"JAX devices: {devices}  dist(pmap)={dist} mesh={mesh.axis_names if mesh else None}")
    # Device-aware batch/accum defaults (explicit flags win): per-data-shard
    # batch 8 bounds remat checkpoints (97 layer inputs for recursive-24);
    # accum targets ~262k tok/update.
    _data_deg = mesh.shape["data"] if (mesh is not None and "data" in mesh.axis_names) else len(devices)
    if args.batch_size is None:
        args.batch_size = 16 * _data_deg if len(devices) > 1 else 16
    if args.accum is None:
        _tok = max(args.batch_size * args.seq_len, 1)
        args.accum = int(min(16, max(1, round(262144 / _tok))))
    if mesh is not None and _data_deg > 1 and args.batch_size % _data_deg != 0:
        raise SystemExit(f"--batch_size {args.batch_size} must be divisible by data degree {_data_deg}")
    print(f"  [batch] global={args.batch_size} data_deg={_data_deg} per_data_shard={args.batch_size // max(_data_deg, 1)} accum={args.accum} seq={args.seq_len} tok/update={args.batch_size * args.seq_len * args.accum:,}")
    if args.seq_len > 4096 and args.batch_size > 8:
        print(f"  [compile] WARNING: seq_len={args.seq_len} with batch {args.batch_size} will compile slowly (>20min). Consider --seq_len 2048 --batch_size 32 for fast compile, or auto chunk scaling will help but still heavy.")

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

    if args.resume and (os.path.exists(args.resume) or args.resume.startswith("hf:")):
        if args.resume.startswith("hf:"):
            _spec = args.resume[3:]
            if ":" in _spec and _spec.rsplit(":", 1)[1].isdigit():
                _repo_s, _step_s = _spec.rsplit(":", 1)
                st = hf_load_state(_repo_s, _hf_token, int(_step_s))
            else:
                st = hf_load_state(_spec, _hf_token, None)
        else:
            st = load_state(args.resume)
        params = st["params"]
        opt_state = st.get("opt_state")  # None for params-only ckpts -> fresh opt below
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
        step_fn = make_train_step_pjit(cfg, opt, args.ce_chunk, mesh=mesh, remat=not args.no_remat,
                                       params=params, opt_state=opt_state)
        try:
            params = jax.device_put(params, _make_shardings(params, mesh))
            opt_state = jax.device_put(opt_state, _make_shardings(opt_state, mesh))
            jax.block_until_ready((params, opt_state))
            print(f"  [pjit] params+opt sharded (FSDP) on mesh {mesh.axis_names}")
        except Exception as e:
            print(f"  [pjit] shard put failed ({e}); first step will reshard")
    else:
        step_fn = make_train_step(cfg, opt, args.ce_chunk, dist, remat=not args.no_remat)
    gen_fn = make_gen_step(cfg, _make_shardings(params, mesh) if mesh is not None else None, mesh)

    from transformers import GPT2TokenizerFast
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    _make_data_iter = None  # set for token-array sources (seq-schedule recreatable)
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
            if n_shards == 1:  # single shard (e.g. cosmopedia 100k): recreatable for seq curriculum
                _sm_rng = np.random.default_rng(args.seed + 999)
                _make_data_iter = lambda seq, batch: D.make_iter(shards[0], batch, seq, rng=_sm_rng)
                data_iter = _make_data_iter(args.seq_len, args.batch_size)
            else:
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
        tokens = rngd.integers(0, cfg.vocab_size, size=8_000_000, dtype=np.uint16)
        _make_data_iter = lambda seq, batch: D.make_iter(tokens, batch, seq, rng=rngd)
        data_iter = _make_data_iter(args.seq_len, args.batch_size)
        print("Dataset: synthetic")
    else:
        if args.stream:
            if args.rolling_window and args.rolling_window > 0:
                data_iter = D.rolling_window_iter(
                    args.split, tokenizer, args.data_dir, args.batch_size, args.seq_len,
                    args.total_steps, window=args.rolling_window,
                    rng=np.random.default_rng(args.seed), max_files=args.max_files,
                    delete_on_evict=(_free_gb < 30))
                print(f"Dataset: {args.split} ROLLING window={args.rolling_window} "
                      f"delete_on_evict={_free_gb < 30} (bg tokenize, mmap window, parquet blobs deleted)")
            else:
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
            _data_rng = np.random.default_rng(args.seed + 12345)
            _make_data_iter = lambda seq, batch: D.make_iter(tokens, batch, seq, rng=_data_rng)
            data_iter = _make_data_iter(args.seq_len, args.batch_size)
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

    # Seq curriculum (log): bucketed seq_len grows start->seq_final; batch
    # shrinks to keep ~16k tokens/data-shard/step, and seqs >16k/shard are
    # consumed in <=16k-token chunks (attention budget stays
    # msa_block*topk=2048 tok/query; chunks are independent windows).
    _chunk_queue = []
    _cur_bucket = None
    _seq_warned = False
    _seq_counter = 0  # sequences drawn (for short-context replay cadence)
    while step < args.total_steps:
        if not _chunk_queue:
            if args.seq_schedule == "log" and _make_data_iter is not None:
                _prog = min(max((step - start_step) / max(args.total_steps - start_step, 1), 0.0), 1.0)
                _bucket = _seq_bucket(_prog, args.seq_len, args.seq_final)
                # Strategic replay: every 8th sequence stays at warmup length
                # so short-context skill (where most general learning happens)
                # is not forgotten while the window extends.
                _replay = (_seq_counter % 8 == 7)
                if _replay:
                    _bucket = args.seq_len
                _batch = _data_deg * max(1, 32768 // _bucket)
                if _bucket != _cur_bucket:
                    if not _replay:
                        print(f"  [seq] step={step} seq_len {_cur_bucket}->{_bucket} batch={_batch} (attention budget {cfg.msa_block_size * cfg.msa_topk} tok fixed)", flush=True)
                    data_iter = _make_data_iter(_bucket, _batch)
                    _cur_bucket = _bucket
                _seq_counter += 1
            elif args.seq_schedule == "log" and not _seq_warned:
                print(f"  [seq] WARNING stream/sliding source not recreatable; seq pinned at {args.seq_len} (log schedule needs token-array source)", flush=True)
                _seq_warned = True
            _x, _y = next(data_iter)
            _S = _x.shape[1]
            _per_shard = max(_x.shape[0] // max(_data_deg, 1), 1)
            _C = max(1024, 32768 // _per_shard)
            _chunk_queue = [(_x[:, _i:_i + _C], _y[:, _i:_i + _C]) for _i in range(0, _S, _C)]
        x, y = _chunk_queue.pop(0)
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

        # Host-sync only at log/ckpt/gen cadence: float(loss) every step
        # forces a device->host sync per step and serializes TPU dispatch.
        # NaN recovery likewise checks at sync points only.
        step += 1
        _sync = (step % args.log_every == 0 or step == start_step + 1
                 or step % args.ckpt_every == 0 or step % args.gen_every == 0)
        if _sync:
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
            if step % args.log_every == 0 or step == start_step + 1:
                # t0 may span several steps: count exact micro-steps since last log
                tok_per_s = x.size * max(step - t0_steps, 1) / max(time.time() - t0, 1e-6)  # x.size = tokens/chunk-step (varies with seq schedule)
                breakdown = None
                # H2: decomposed aux logging (only single-device to avoid pmap overhead)
                if not dist and mesh is None:
                    try:
                        _, _, _, breakdown = M.forward(cfg, params, x, training=True, return_aux_breakdown=True)
                    except Exception:
                        breakdown = None
                log(step, loss_v, float(np.asarray(aux).mean()),
                    lr, tok_per_s, breakdown)
                t0 = time.time()
                t0_steps = step

        if step % args.ckpt_every == 0:
            if _hf_repo and _hf_token:
                # Direct-to-HF: stream full state to hub in background;
                # nothing is ever written to local disk.
                import threading as _th3
                def _up_dir(_step=step):
                    try:
                        hf_save_state_direct(_hf_repo, _hf_token, cfg, params, opt_state, _step, rng, include_opt=_include_opt)
                    except Exception as e:
                        print(f"  [hf-ckpt] direct save failed ({type(e).__name__}: {str(e)[:160]})", flush=True)
                _th3.Thread(target=_up_dir, daemon=True).start()
                _hf_upload_cache_async(cache_dir, _hf_repo, _hf_token)
            else:
                _ckpt_path = os.path.join(args.out_dir, f"ckpt_{step}.pkl")
                # Bound disk BEFORE writing (atomic tmp doubles transient size):
                # prune to latest-1 first so peak = old + tmp <= 2 files.
                try:
                    import glob as _gp2
                    import re as _rp2
                    def _cs2(_p):
                        _m = _rp2.search(r"ckpt_(\d+)\.pkl$", _p)
                        return int(_m.group(1)) if _m else -1
                    _pre = sorted(_gp2.glob(os.path.join(args.out_dir, "ckpt_*.pkl")), key=_cs2)
                    while len(_pre) >= 2:
                        try:
                            os.remove(_pre.pop(0))
                        except OSError:
                            pass
                except Exception:
                    pass
                save_state(_ckpt_path, cfg, params, opt_state, step, rng, include_opt=_include_opt)
                # Local rotation: keep newest 2 on disk.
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

    if _hf_repo and _hf_token:
        hf_save_state_direct(_hf_repo, _hf_token, cfg, params, opt_state, step, rng, include_opt=_include_opt)  # blocking: session ending
        _hf_upload_cache_async(cache_dir, _hf_repo, _hf_token)
    else:
        _final_path = os.path.join(args.out_dir, "final.pkl")
        save_state(_final_path, cfg, params, opt_state, step, rng, include_opt=_include_opt)
    print(f"Done. {step} steps. final avg loss (last 50): {np.mean(losses[-50:]):.4f}")


if __name__ == "__main__":
    main()
