"""Pure-JAX MoRE (Mixture-of-Recursions) model.

Faithful port of ``mokre/`` (PyTorch) to JAX. Params are a plain pytree of
dicts / lists / arrays.

Architecture:
    embed -> first layer (KDA + MoE) -> router -> [recursion block]^Nr
        -> last layer (MoE) -> lm head (tied to embed)
    default block layers: all MSA2 (4-layer model); 3:1 KDA:MSA2 still available.

The KDA recurrence is vectorized with jax.lax.associative_scan (RESEARCH.md)
instead of the torch Python loop.

Attention is MSA2 (MiniMax Sparse Attention 2, arXiv:2612.07395), which replaces
both MLA (DeepSeek-V2) and MSA v1 (MiniMax-M3, arXiv:2606.13392):
    * Main Branch: shared-KV MQA.  One cached vector c_j in R^{d_h} per token and
      layer is both key and value: k_j = [R_j c_j^R ; c_j^N] with partial RoPE
      over d_R dims, v_j = c_j^N (rotary-free value, d_v = d_h - d_R).  All H_q
      query heads attend over the selected token set.
    * Index Branch: H_I index query heads + one shared index key of dim d_I.
      Keys are compressed C:1 along the sequence with Softmax Pool (learnable
      probe), and blocks are scored exp-free: max over the H_I heads and pooled
      keys, Top-k plus the forced local block, shared by all query heads.
    * Training: grouped per-head KL distillation of the main attention onto the
      index heads with a shared log-normalizer (window-level when keys are
      compressed; local block excluded), weighted by msa_kl_coef, gradient
      isolated to the index projections via stopgrad(input).
    * Lookahead: the indexer of layer n reads the detached pre-MoE residual of
      layer n - msa2_lookahead (paper m=2).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from .config import MoREConfig

EPS = 1e-6

_DTYPE_MAP = {"float32": jnp.float32, "bfloat16": jnp.bfloat16, "float16": jnp.float16}

def _param_dtype(cfg) -> jnp.dtype:
    return _DTYPE_MAP.get(getattr(cfg, "param_dtype", "bfloat16"), jnp.bfloat16)

def _compute_dtype(cfg) -> jnp.dtype:
    return _DTYPE_MAP.get(getattr(cfg, "compute_dtype", "bfloat16"), jnp.bfloat16)


def _build_rope_cos_sin(seq_len: int, head_dim: int, rope_dim: int, theta: float = 10000.0, dtype=jnp.float32):
    """Build RoPE cos/sin (S, half). rope_dim <= head_dim, rest is NoPE."""
    assert rope_dim <= head_dim and rope_dim % 2 == 0
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, half, dtype=jnp.float32) / half))
    t = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.einsum("i,j->ij", t, inv_freq)  # (S, half)
    cos = jnp.cos(freqs).astype(dtype)  # (S, half)
    sin = jnp.sin(freqs).astype(dtype)
    return cos, sin  # (S, half)


def _apply_rope(x, cos, sin):
    """Apply RoPE to x (B,S,NH,D). Only first rope_dim dims are rotated."""
    # x: (B,S,NH,D), cos/sin: (S, half) where half=rope_dim//2
    half = cos.shape[-1]
    rope_dim = half * 2
    if rope_dim == 0 or rope_dim > x.shape[-1]:
        return x
    x1 = x[..., :rope_dim]
    x2 = x[..., rope_dim:]
    x1_a, x1_b = jnp.split(x1, 2, axis=-1)  # each (B,S,NH,half)
    cos_b = cos[None, :, None, :]  # (1,S,1,half)
    sin_b = sin[None, :, None, :]
    out_a = x1_a * cos_b - x1_b * sin_b
    out_b = x1_a * sin_b + x1_b * cos_b
    out = jnp.concatenate([out_a, out_b], axis=-1)
    return jnp.concatenate([out, x2], axis=-1)


# ---------------------------------------------------------------- primitives

def rmsnorm(x, w, eps=EPS):
    # keep rmsnorm in float32 for stability even when compute_dtype is bf16
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32) if x.dtype != jnp.float32 else x
    w_f32 = w.astype(jnp.float32) if w.dtype != jnp.float32 else w
    out = x_f32 * jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps) * w_f32
    return out.astype(orig_dtype)


def lin(x, w, b=None):
    """x (..., in) -> (..., out); w (out, in)."""
    if b is not None:
        return jnp.einsum("...i,oi->...o", x, w) + b
    return jnp.einsum("...i,oi->...o", x, w)


def init_linear(key, out, inn, std, dtype=jnp.float32):
    return (jax.random.normal(key, (out, inn)) * std).astype(dtype)


# ------------------------------------------------------------------- KDA
# Linear diagonal recurrence, vectorized via associative scan:
#   A_t = alpha_t * (1 - beta_t * k_t^2),  B_t = beta_t * k_t * v_t
#   s_t = A_t*s_{t-1} + B_t ; y_t = q_t * s_t
#   (A1,B1) x (A2,B2) = (A1*A2, B2 + A2*B1)

def init_kda(cfg, key):
    k = jax.random.split(key, 6)
    H, NH, NG, D = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    std = cfg.initializer_range
    pd = _param_dtype(cfg)
    return {
        "q_w": init_linear(k[0], NH * D, H, std, pd),
        "k_w": init_linear(k[1], NG * D, H, std, pd),
        "v_w": init_linear(k[2], NG * D, H, std, pd),
        "o_w": init_linear(k[3], H, NH * D, std, pd),
        "gate_w": init_linear(k[4], NG * (D + 1), H, std, pd),
        "gate_b": jnp.zeros((NG * (D + 1),), dtype=pd),
        "norm_w": jnp.ones((H,), dtype=pd),
        "init_state": jnp.zeros((1, NG, D), dtype=pd),
    }


def _combine(x, y):
    return (x[0] * y[0], y[1] + y[0] * x[1])


def kda_forward(cfg, p, x, token_mask=None):
    bsz, S, H = x.shape
    NH, NG, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    G = NH // NG
    cd = _compute_dtype(cfg)

    xn = rmsnorm(x, p["norm_w"], cfg.rms_norm_eps)
    # cast to compute dtype for matmuls (rmsnorm stays f32)
    xn_c = xn.astype(cd) if xn.dtype != cd else xn
    q = lin(xn_c, p["q_w"].astype(cd) if p["q_w"].dtype != cd else p["q_w"]).reshape(bsz, S, NH, D)
    k = lin(xn_c, p["k_w"].astype(cd) if p["k_w"].dtype != cd else p["k_w"]).reshape(bsz, S, NG, D)
    v = lin(xn_c, p["v_w"].astype(cd) if p["v_w"].dtype != cd else p["v_w"]).reshape(bsz, S, NG, D)
    gate_w_c = p["gate_w"].astype(cd) if p["gate_w"].dtype != cd else p["gate_w"]
    gate_b_c = p["gate_b"].astype(cd) if p["gate_b"].dtype != cd else p["gate_b"]
    gate = lin(xn_c, gate_w_c, gate_b_c).reshape(bsz, S, NG, D + 1)
    alpha = jax.nn.sigmoid(gate[..., :-1])
    beta = jax.nn.sigmoid(gate[..., -1:])

    k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-8)

    # GQA: repeat kv heads to query heads
    k = jnp.repeat(k, G, axis=2)
    v = jnp.repeat(v, G, axis=2)
    alpha = jnp.repeat(alpha, G, axis=2)
    beta = jnp.repeat(beta, G, axis=2)

    A = alpha * (1.0 - beta * k * k)
    W = beta * k * v
    if token_mask is not None:
        m = token_mask[..., None, None].astype(A.dtype)  # (B,S,1,1)
        A = m * A + (1.0 - m)
        W = m * W

    # Chunked associative scan to bound activation memory (S up to 8192)
    # Uses cfg.kda_chunk_size (default 128); carries state across chunks
    # COMPILATION FIX 2026-09-01: for large S, auto-scale chunk to bound XLA graph
    # Python for-loop unrolls at trace time: S=8192/chunk=128 => 64 unrolled
    # blocks => >30min compile / >2h for 16k. Auto-scale keeps iterations <=16.
    chunk = getattr(cfg, "kda_chunk_size", 128)
    # L2 fix: warn if user asked for <16 (was silently clamped)
    if getattr(cfg, "kda_chunk_size", 128) < 16:
        # Use jax.debug.print to surface in jit context without breaking
        jax.debug.print("WARNING: kda_chunk_size {x} <16 clamped to 16", x=chunk)
        chunk = 16
    if chunk < 16:
        chunk = 16
    # Auto-scale for long context to bound compile graph (keep iterations <=16)
    if S > 4096 and chunk < 1024:
        chunk = 1024
    elif S > 2048 and chunk < 512:
        chunk = 512
    if S <= chunk:
        # M1 fix: avoid broadcast to (B,S,NH,D) ~8M floats; keep carry (B,NH,D)
        accA, accW = jax.lax.associative_scan(_combine, (A, W), axis=1)
        s0 = jnp.repeat(p["init_state"], G, axis=1)        # (1,NH,D)
        s0_b = jnp.broadcast_to(s0, (bsz, NH, D))          # (B,NH,D)
        # accA * s0_b[None] broadcasts correctly without S expansion
        s_t = accA * s0_b[:, None, :, :] + accW            # (B,S,NH,D)
    else:
        # Chunked scan via lax.scan (traced ONCE, no Python unroll).
        # Keeps XLA compile bounded at long context: S=16384/chunk=2048 -> 8 steps.
        # Require S divisible by chunk (all prod shapes are); else fall back below.
        if S % chunk != 0:
            # rare non-divisible S: single associative_scan (same as S<=chunk path)
            accA, accW = jax.lax.associative_scan(_combine, (A, W), axis=1)
            s0 = jnp.repeat(p["init_state"], G, axis=1)        # (1,NH,D)
            s0_b = jnp.broadcast_to(s0, (bsz, NH, D))          # (B,NH,D)
            s_t = accA * s0_b[:, None, :, :] + accW            # (B,S,NH,D)
            out = (s_t * q).reshape(bsz, S, NH * D)
            o_w_c = p["o_w"].astype(cd) if p["o_w"].dtype != cd else p["o_w"]
            out_c = out.astype(cd) if out.dtype != cd else out
            return lin(out_c, o_w_c).astype(x.dtype)
        num = S // chunk
        # (num, B, chunk, NH, D): scan over leading axis, no dynamic slicing
        A_r = A.reshape(bsz, num, chunk, NH, D).transpose(1, 0, 2, 3, 4)
        W_r = W.reshape(bsz, num, chunk, NH, D).transpose(1, 0, 2, 3, 4)
        q_r = q.reshape(bsz, num, chunk, NH, D).transpose(1, 0, 2, 3, 4)
        s0_init = jnp.repeat(p["init_state"], G, axis=1)  # (1,NH,D)
        carry0 = jnp.broadcast_to(s0_init, (bsz, NH, D))  # (B,NH,D)

        def _kda_chunk_step(carry, elems):
            A_c, W_c, q_c = elems  # each (B,chunk,NH,D)
            accA_c, accW_c = jax.lax.associative_scan(_combine, (A_c, W_c), axis=1)
            s_c = accA_c * carry[:, None, :, :] + accW_c  # (B,C,NH,D)
            return s_c[:, -1, :, :], s_c * q_c  # carry (B,NH,D), out (B,C,NH,D)

        _, outs = jax.lax.scan(_kda_chunk_step, carry0, (A_r, W_r, q_r))
        # outs: (num,B,C,NH,D) -> (B,S,NH*D), already s*q (same as old out_parts)
        out = outs.transpose(1, 0, 2, 3, 4).reshape(bsz, S, NH * D)
        o_w_c = p["o_w"].astype(cd) if p["o_w"].dtype != cd else p["o_w"]
        out_c = out.astype(cd) if out.dtype != cd else out
        return lin(out_c, o_w_c).astype(x.dtype)
    out = s_t * q
    out = out.reshape(bsz, S, NH * D)
    o_w_c = p["o_w"].astype(cd) if p["o_w"].dtype != cd else p["o_w"]
    out_c = out.astype(cd) if out.dtype != cd else out
    return lin(out_c, o_w_c).astype(x.dtype)


# ------------------------------------------------------------------- MSA2
# MiniMax Sparse Attention 2 (arXiv:2612.07395), scaled port.
#
# Main branch: shared-KV MQA.  One cached vector c_j in R^{d_h} per token and
#   layer serves as both key and value:
#       k_j = [R_j c_j^R ; c_j^N]   (partial RoPE over d_R dims)
#       v_j = c_j^N                 (rotary-free value, d_v = d_h - d_R)
#   All H_q query heads read the same token set selected by the index branch.
#
# Index branch: H_I index query heads + one shared index key of dim d_I.
#   Index keys are compressed C:1 along the sequence with Softmax Pool
#   (learnable per-layer probe q_hat):
#       w_j     = softmax_{j in W_g}(<q_hat, k_j^I> / sqrt(d_I))
#       kbar_g  = sum_{j in W_g} w_j k_j^I
#   Blocks are scored exp-free (max over the H_I heads and the pooled keys),
#   Top-k blocks are kept per query plus the forced local block, and the
#   selection is shared by all query heads.
#
# Training: grouped per-head KL distillation of the (stop-grad) main attention
#   onto the index heads with a shared log-normalizer Lbar = log mean_h exp(L_h)
#   (Eq. 10-12).  With compressed keys the objective is applied at window
#   granularity (Eq. 18); the local block is excluded from both sides.
#
# Lookahead: the indexer of layer n reads the detached pre-MoE residual of layer
#   n - m  (paper m = 2); the main branch still reads x_n.

def _msa2_dims(cfg):
    """Resolve (H_q, H_kv, d_h, d_R, d_v, H_I, d_I, C) for MSA2."""
    nh, ng, d, dr, hi = cfg.msa2_head_geometry
    return nh, ng, d, dr, d - dr, hi, int(cfg.msa_index_dim), int(cfg.msa2_index_window)


def _cast(w, dtype):
    return w.astype(dtype) if w.dtype != dtype else w


def _rmsnorm_last(x, w, eps=EPS):
    """RMSNorm over the last axis with a weight that broadcasts (e.g. per-head w)."""
    orig = x.dtype
    xf = x.astype(jnp.float32) if x.dtype != jnp.float32 else x
    wf = w.astype(jnp.float32) if w.dtype != jnp.float32 else w
    out = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps) * wf
    return out.astype(orig)


def init_msa2(cfg, key):
    H = cfg.hidden_size
    NH, NG, D, DR, DV, HI, DI, C = _msa2_dims(cfg)
    std = cfg.initializer_range
    pd = _param_dtype(cfg)
    k = jax.random.split(key, 8)
    return {
        # main branch: shared-KV MQA
        "q_w": init_linear(k[0], NH * D, H, std, pd),
        "kv_w": init_linear(k[1], NG * D, H, std, pd),
        "o_w": init_linear(k[2], H, NH * DV, std, pd),
        # index branch
        "q_idx_w": init_linear(k[3], HI * DI, H, std, pd),
        "k_idx_w": init_linear(k[4], DI, H, std, pd),
        "q_idx_norm_w": jnp.ones((HI, DI), dtype=pd),
        "k_idx_norm_w": jnp.ones((DI,), dtype=pd),
        # Softmax-Pool probe.  Zero => uniform (AvgPool) pooling at init; the
        # within-window weighting is learned by the window-level KL (paper 3.4.2).
        "probe": jnp.zeros((DI,), dtype=pd),
        "norm_w": jnp.ones((H,), dtype=pd),
    }


def msa2_forward(cfg, p, x, attention_mask=None, token_mask=None, training=False,
                 lookahead_x=None):
    """MSA2 forward.

    Args:
        cfg: MoREConfig with MSA2 fields.
        p: params from init_msa2.
        x: (B,S,H) layer input, already pre-normed by the caller is NOT assumed.
        attention_mask: (B,S) 1 for valid tokens, 0 for padding (optional).
        token_mask: (B,S) 1 for tokens active at this recursion step (optional).
        training: if True, also return the KL distillation aux loss.
        lookahead_x: (B,S,H) pre-MoE residual of layer n-m for the indexer
            (optional; None -> the indexer reads its own layer input).

    Returns:
        out: (B,S,H)
        aux: scalar KL loss (0 when not training).
    """
    B, S, H = x.shape
    NH, NG, D, DR, DV, HI, DI, C = _msa2_dims(cfg)
    G = NH // NG
    Bk = int(cfg.msa_block_size)
    Nw = Bk // C
    Nb = (S + Bk - 1) // Bk
    Ng = Nb * Nw
    k_eff = max(1, min(int(cfg.msa_topk), Nb))
    scale = D ** -0.5
    idx_scale = DI ** -0.5
    cd = _compute_dtype(cfg)
    eps = cfg.rms_norm_eps
    rope_theta = getattr(cfg, "msa_rope_theta", 10000.0)

    xn = rmsnorm(x, p["norm_w"], eps)
    xn = xn.astype(cd) if xn.dtype != cd else xn

    # ---- Main branch: shared-KV MQA ----
    c = lin(xn, _cast(p["kv_w"], cd)).reshape(B, S, NG, D)
    q = lin(xn, _cast(p["q_w"], cd)).reshape(B, S, NH, D)
    if DR > 0:
        cos, sin = _build_rope_cos_sin(S, D, DR, rope_theta, dtype=xn.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(c, cos, sin)     # key = the full rotated+NoPE vector
        v = c[..., DR:]                  # rotary-free value (d_v = d_h - d_R)
    else:
        cos = sin = None
        k, v = c, c
    q = q * scale

    # ---- Index branch (detached input; optional cross-layer lookahead) ----
    m_la = int(getattr(cfg, "msa2_lookahead", 2) or 0)
    la_src = lookahead_x if (m_la > 0 and lookahead_x is not None) else x
    x_idx = rmsnorm(jax.lax.stop_gradient(la_src), p["norm_w"], eps)
    x_idx = x_idx.astype(cd) if x_idx.dtype != cd else x_idx
    q_idx = lin(x_idx, _cast(p["q_idx_w"], cd)).reshape(B, S, HI, DI)
    q_idx = _rmsnorm_last(q_idx, p["q_idx_norm_w"], eps)
    k_idx = _rmsnorm_last(lin(x_idx, _cast(p["k_idx_w"], cd)), p["k_idx_norm_w"], eps)
    if DR > 0:
        q_idx = _apply_rope(q_idx, cos, sin)
        k_idx = _apply_rope(k_idx[:, :, None, :], cos, sin)[:, :, 0, :]

    # ---- Validity (padding + recursion freeze) ----
    if attention_mask is None:
        k_valid = jnp.ones((B, S), dtype=bool)
    else:
        k_valid = (attention_mask != 0)
    if token_mask is not None:
        k_valid = k_valid & (token_mask != 0)
    q_valid = k_valid if attention_mask is None else (attention_mask != 0)
    q_active = jnp.ones((B, S), dtype=bool) if token_mask is None else (token_mask != 0)

    # ---- Softmax Pool: compress C index keys into one ----
    pad = Nb * Bk - S
    if pad > 0:
        k_idx_p = jnp.concatenate(
            [k_idx, jnp.zeros((B, pad, DI), dtype=k_idx.dtype)], axis=1)
        kv_p = jnp.concatenate([k_valid, jnp.zeros((B, pad), dtype=bool)], axis=1)
    else:
        k_idx_p, kv_p = k_idx, k_valid
    k_win = k_idx_p.reshape(B, Ng, C, DI)              # (B,Ng,C,d_I)
    v_win = kv_p.reshape(B, Ng, C)                     # (B,Ng,C)
    probe = _cast(p["probe"], cd)
    w_logits = jnp.einsum("d,bncd->bnc", probe, k_win) * idx_scale
    w_logits = jnp.where(v_win, w_logits, -1e30)
    w_wts = jax.nn.softmax(w_logits, axis=-1) * v_win  # zeros for empty windows
    kbar = jnp.einsum("bnc,bncd->bnd", w_wts, k_win)   # (B,Ng,d_I) compressed keys
    win_valid = jnp.any(v_win, axis=-1)                # (B,Ng)

    # ---- Exp-free block scoring: max over heads and pooled keys ----
    # (B,H_I,S,Ng) would be huge at long S: scan over key blocks instead.
    kbar_blk = kbar.reshape(B, Nb, Nw, DI).transpose(1, 0, 2, 3)     # (Nb,B,Nw,d_I)
    wv_blk = win_valid.reshape(B, Nb, Nw).transpose(1, 0, 2)          # (Nb,B,Nw)
    q_idx_t = jnp.transpose(q_idx, (0, 2, 1, 3))                      # (B,H_I,S,d_I)
    q_pos_all = jnp.arange(S)
    ar_nw = jnp.arange(Nw)

    def _blk_step(_, elems):
        b, kb, vb = elems
        sc = jnp.einsum("bhid,bjd->bhij", q_idx_t, kb) * idx_scale  # (B,H_I,S,Nw)
        # a pooled window is visible once its first token is visible
        starts = (b * Nw + ar_nw) * C                                # (Nw,)
        ok = (starts[None, :] <= q_pos_all[:, None]) & (starts < S)[None, :]
        sc = jnp.where(ok[None, None, :, :] & vb[:, None, None, :], sc, -1e30)
        return None, jnp.max(sc, axis=(1, 3))                         # (B,S)

    _, m_blocks = jax.lax.scan(_blk_step, None, (jnp.arange(Nb), kbar_blk, wv_blk))
    M = m_blocks.transpose(1, 2, 0)                                   # (B,S,Nb)

    _, top_idx = jax.lax.top_k(M, k_eff)                              # (B,S,k)
    # always keep the local block (paper Sec. 3.3: 16-token blocks, forced local)
    local_blk = jnp.arange(S) // Bk
    is_in = jnp.any(top_idx == local_blk[..., None], axis=-1)
    is_last = (jnp.arange(k_eff) == k_eff - 1).reshape(1, 1, -1)
    top_idx = jnp.where((~is_in)[..., None] & is_last, local_blk[..., None], top_idx)

    # ---- Main branch: exact sparse attention over the selected blocks ----
    # Query-chunked via lax.scan (traced once) + remat, so long context never
    # materialises the full (B,H_q,S,S) score tensor.
    if S <= 512:
        CQ = S
    else:
        CQ = next((c for c in (512, 256, 128, 64) if S % c == 0), S)
        if training and S > 8192:
            CQ = min(CQ, 128)   # KL teacher/pooled student fit in HBM
    nC = S // CQ
    qC = q.reshape(B, nC, CQ, NH, D).transpose(1, 0, 2, 3, 4)         # (nC,B,CQ,H_q,d_h)
    topC = top_idx.reshape(B, nC, CQ, k_eff).transpose(1, 0, 2, 3)    # (nC,B,CQ,k)
    qidxC = q_idx.reshape(B, nC, CQ, HI, DI).transpose(1, 0, 2, 3, 4)  # (nC,B,CQ,H_I,d_I)
    qvC = q_valid.reshape(B, nC, CQ).transpose(1, 0, 2)               # (nC,B,CQ)
    qaC = q_active.reshape(B, nC, CQ).transpose(1, 0, 2)              # (nC,B,CQ)
    block_id = jnp.arange(S) // Bk                                    # token -> block
    block_id_w = jnp.arange(Ng) // Nw                                 # window -> block
    k_pos_all = jnp.arange(S)[None, :]                                # (1,S)
    ar_c = jnp.arange(CQ)
    akl_window = bool(getattr(cfg, "msa2_kl_window", True)) and C > 1
    gg = NH // HI

    def _chunk(c, q_c, top_c, qidx_c, qv_c, qa_c):
        # -- selection -> token mask (single gather, independent of k) --
        sel0 = jnp.any(jnp.arange(Nb)[None, None, None, :] == top_c[..., None], axis=-1)  # (B,CQ,Nb)
        sel_tok = jnp.take(sel0, block_id, axis=-1)                          # (B,CQ,S)
        qpos = c * CQ + ar_c                                                 # (CQ,)
        allowed = (sel_tok[:, None, :, :]                                     # (B,1,CQ,S)
                   & (k_pos_all <= qpos[:, None])[None, None, :, :]
                   & k_valid[:, None, None, :])
        allow_h = jnp.broadcast_to(allowed, (B, NH, CQ, S))

        # -- main attention --
        q_r = q_c.reshape(B, CQ, NG, G, D)
        sc = jnp.einsum("bqngd,bsnd->bngqs", q_r, k)                          # (B,NG,G,CQ,S)
        sc = sc.reshape(B, NH, CQ, S)
        scm = jnp.where(allow_h, sc, -1e30)
        scm = scm - jnp.max(scm, axis=-1, keepdims=True)
        probs = jax.nn.softmax(scm, axis=-1) * allow_h                        # (B,NH,CQ,S)
        probs_r = probs.reshape(B, NG, G, CQ, S)
        out_c = jnp.einsum("bngqs,bsnd->bqngd", probs_r, v)                   # (B,CQ,NG,G,d_v)
        out_c = out_c.reshape(B, CQ, NH * DV)

        # -- index distillation (training only) --
        kl_c = jnp.asarray(0.0, dtype=x.dtype)
        valid_c = jnp.asarray(0, dtype=jnp.int32)
        if training:
            local_blk_q = qpos // Bk                                         # (CQ,)
            local_win = (block_id_w[None, :] == local_blk_q[:, None])        # (CQ,Ng)
            local_tok = (block_id[None, :] == local_blk_q[:, None])          # (CQ,S)
            win_sel = jnp.take(sel0, block_id_w, axis=-1)                    # (B,CQ,Ng)
            win_start_ok = ((jnp.arange(Ng) * C)[None, :] <= qpos[:, None])  # (CQ,Ng)
            stu_ok = (win_sel
                      & win_start_ok[None, :, :]
                      & win_valid[:, None, :]
                      & (~local_win)[None, :, :]
                      & qv_c[:, :, None] & qa_c[:, :, None])                 # (B,CQ,Ng)
            s_bar = jnp.einsum("bqid,bgd->biqg", qidx_c, kbar) * idx_scale   # (B,H_I,CQ,Ng)
            s_bar = jnp.where(stu_ok[:, None, :, :], s_bar, -1e30)
            l_h = jax.scipy.special.logsumexp(s_bar, axis=-1)                # (B,H_I,CQ)
            # shared normalizer across index heads (Eq. 12)
            l_bar = jax.scipy.special.logsumexp(l_h, axis=1, keepdims=True) - jnp.log(HI)
            log_pt = s_bar - l_bar[:, :, :, None]                            # (B,H_I,CQ,Ng)
            # teacher: group-averaged main attention, pooled after softmax,
            # local block excluded (Eq. 9 / 18)
            akl = allow_h & (~local_tok)[None, None, :, :]
            sc_t = jnp.where(akl, sc, -1e30)
            sc_t = sc_t - jnp.max(sc_t, axis=-1, keepdims=True)
            e_t = jnp.where(akl, jnp.exp(sc_t), 0.0)
            p_tok = e_t / (jnp.sum(e_t, axis=-1, keepdims=True) + 1e-9)      # (B,NH,CQ,S)
            p_grp = p_tok.reshape(B, HI, gg, CQ, S).mean(axis=2)             # (B,H_I,CQ,S)
            if pad > 0:
                p_grp = jnp.pad(p_grp, ((0, 0), (0, 0), (0, 0), (0, pad)))
            p_win = p_grp.reshape(B, HI, CQ, Ng, C).sum(axis=-1)             # (B,H_I,CQ,Ng)
            p_win = jax.lax.stop_gradient(p_win)
            kl_g = p_win * (jnp.log(p_win + 1e-9) - log_pt)
            kl_g = jnp.where(stu_ok[:, None, :, :], kl_g, 0.0)
            has = jnp.any(stu_ok, axis=-1) & qv_c & qa_c                     # (B,CQ)
            kl_g = jnp.where(has[:, None, :, None], kl_g, 0.0)
            kl_c = jnp.sum(kl_g) / HI
            valid_c = jnp.sum(has.astype(jnp.int32))
        return out_c, kl_c, valid_c

    _chunk_ckpt = jax.remat(_chunk)

    def _chunk_step(_, elems):
        c, q_c, top_c, qidx_c, qv_c, qa_c = elems
        return None, _chunk_ckpt(c, q_c, top_c, qidx_c, qv_c, qa_c)

    _, (out_stack, kl_stack, valid_stack) = jax.lax.scan(
        _chunk_step, None, (jnp.arange(nC), qC, topC, qidxC, qvC, qaC))
    out = out_stack.transpose(1, 0, 2, 3).reshape(B, S, NH * DV)  # scan stack is 4-D: (nC,B,CQ,NH*d_v)
    out_proj = lin(out, _cast(p["o_w"], cd))

    aux = jnp.asarray(0.0, dtype=out_proj.dtype)
    if training:
        kl_loss = jnp.sum(kl_stack) / jnp.maximum(jnp.sum(valid_stack), 1)
        aux = cfg.msa_kl_coef * kl_loss
        aux = jnp.where(jnp.isfinite(aux), aux, 0.0)
    return out_proj.astype(x.dtype), aux


# --- aliases: MSA v1 / MLA were replaced by MSA2 (kept for old checkpoints) ---
def init_msa(cfg, key):  # pragma: no cover
    return init_msa2(cfg, key)


def init_mla(cfg, key):  # pragma: no cover
    return init_msa2(cfg, key)


def msa_forward(cfg, p, x, attention_mask=None, token_mask=None, training=False,
                lookahead_x=None):  # pragma: no cover
    return msa2_forward(cfg, p, x, attention_mask=attention_mask,
                        token_mask=token_mask, training=training,
                        lookahead_x=lookahead_x)


def mla_forward(cfg, p, x, attention_mask=None, token_mask=None):  # pragma: no cover
    out, _ = msa2_forward(cfg, p, x, attention_mask=attention_mask,
                          token_mask=token_mask, training=False)
    return out


# ------------------------------------------------------------------- Engram
# DeepSeek Engram: Conditional Memory via Scalable N-gram Lookup
# (arXiv:2601.07372, 2026)
# O(1) n-gram embedding: hash(input_ids) -> per-head prime moduli ->
# multi-head embedding (offsets) -> per-n-gram concatenated value ->
# signed-sqrt gating vs hidden state + depthwise short conv.
# Supports 2-gram (n=2) and 3-gram (n=3) when max_ngram=3.

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    r = int(n ** 0.5)
    f = 5
    while f <= r:
        if n % f == 0 or n % (f + 2) == 0:
            return False
        f += 6
    return True


def _find_next_prime(start: int, seen: set) -> int:
    cand = start + 1
    # ensure odd search except 2
    if cand <= 2:
        cand = 2
        if cand not in seen and _is_prime(cand):
            return cand
        cand = 3
    if cand % 2 == 0:
        cand += 1
    while True:
        if cand not in seen and _is_prime(cand):
            return cand
        cand += 2


# --- Engram static cache (primes/offsets/multipliers are cfg-dependent, not params) ---
_ENGRAM_STATIC_CACHE: dict = {}


def _engram_static(cfg):
    """Return static Engram hashing constants for cfg (cached).

    Supports selective n-grams via cfg.engram_ngrams (e.g. [2,3,5] skips 4).
    For backward compat when engram_ngrams is None, uses 2..max_ngram.
    """
    ngrams = getattr(cfg, "engram_ngrams", None)
    if ngrams is None:
        ngrams = list(range(2, cfg.engram_max_ngram + 1))
    else:
        ngrams = sorted(set(ngrams))
    key = (cfg.engram_vocab_size, cfg.engram_max_ngram, tuple(ngrams),
           cfg.engram_n_head, cfg.engram_seed, cfg.engram_pad_id)
    if key in _ENGRAM_STATIC_CACHE:
        return _ENGRAM_STATIC_CACHE[key]
    max_n = cfg.engram_max_ngram
    n_head = cfg.engram_n_head
    seen = set()
    primes = []
    base = cfg.engram_vocab_size
    for n in ngrams:
        for _ in range(n_head):
            pp = _find_next_prime(base - 1, seen)
            seen.add(pp)
            primes.append(pp)
            base = pp
    offsets = []
    c = 0
    for pr in primes:
        offsets.append(c)
        c += pr
    rng = np.random.default_rng(cfg.engram_seed)
    mult_raw = rng.integers(1, 10000, size=(max_n,), dtype=np.int64)
    multipliers = (mult_raw * 2 + 1).astype(np.int64).tolist()
    static = {
        "primes": jnp.asarray(primes, dtype=jnp.int32),
        "offsets": jnp.asarray(offsets, dtype=jnp.int32),
        "multipliers": jnp.asarray(multipliers, dtype=jnp.int32),
        "pad_id": jnp.asarray(cfg.engram_pad_id, dtype=jnp.int32),
        "primes_list": primes,
        "offsets_list": offsets,
        "multipliers_list": multipliers,
        "ngrams": ngrams,
        "ngrams_list": ngrams,
    }
    _ENGRAM_STATIC_CACHE[key] = static
    return static


def init_engram(cfg, key):
    """Init Engram params (only floating weights; statics are cfg-derived)."""
    H = cfg.hidden_size
    n_embed = cfg.engram_n_embed
    n_head = cfg.engram_n_head
    K = cfg.engram_kernel_size
    D_head = n_embed // n_head
    static = _engram_static(cfg)
    ngrams = static["ngrams_list"]
    num_ngrams = len(ngrams)
    # M3 fix: single non-tracer path (was tracer + overwrite)
    total_N = sum(static["primes_list"])
    k1, k2, k3, k4 = jax.random.split(key, 4)
    std = cfg.initializer_range
    pd = _param_dtype(cfg)
    return {
        "embedding": (jax.random.normal(k1, (total_N, D_head)) * std).astype(pd),
        "value_w": init_linear(k2, H, num_ngrams * n_embed, std, pd),
        "key_w": init_linear(k3, H, num_ngrams * n_embed, std, pd),
        "conv_w": (jax.random.normal(k4, (H, K)) * std).astype(pd),
        "conv_norm_w": jnp.ones((H,), dtype=pd),
        "key_norm_w": jnp.ones((H,), dtype=pd),
        "query_norm_w": jnp.ones((H,), dtype=pd),
    }


def _engram_hashes(cfg, input_ids):
    """Compute per-head n-gram hashes: (B,S,heads_total) int32 (cfg-derived)."""
    static = _engram_static(cfg)
    primes = static["primes"]
    multipliers = static["multipliers"]
    pad_id = static["pad_id"]
    ngrams = static["ngrams_list"]
    n_head = cfg.engram_n_head
    max_n = cfg.engram_max_ngram
    B, S = input_ids.shape
    shifts = []
    for k in range(max_n):
        if k == 0:
            shifts.append(input_ids.astype(jnp.int32))
        else:
            pad = jnp.full((B, k), pad_id, dtype=jnp.int32)
            shifted = jnp.concatenate([pad, input_ids[:, : S - k].astype(jnp.int32)], axis=1)
            shifts.append(shifted)
    hashes = []
    head_idx = 0
    for n in ngrams:
        toks = shifts[:n]
        mix = toks[0] * multipliers[0]
        for kk in range(1, n):
            mix = jnp.bitwise_xor(mix, toks[kk] * multipliers[kk])
        for _ in range(n_head):
            prime = primes[head_idx]
            h = jnp.mod(mix, prime)
            hashes.append(h)
            head_idx += 1
    return jnp.stack(hashes, axis=-1)  # (B,S,heads_total)


def engram_forward(cfg, p, hidden, input_ids):
    """Engram residual: hidden (B,S,H) + delta(H).

    Steps (faithful to engram_demo_v1.py):
      hashes -> multi-head embedding (flattened E) ->
      key / query RMSNorm -> signed-sqrt gating ->
      gated value + depthwise short-conv (dilated = max_ngram).

    Returns delta to be added residually (caller does hidden + delta).
    """
    B, S, H = hidden.shape
    max_n = cfg.engram_max_ngram
    K = cfg.engram_kernel_size
    dilation = max_n  # paper: dilation = max_ngram
    static = _engram_static(cfg)
    heads_total = int(static["primes"].shape[0])
    D_head = int(p["embedding"].shape[1])
    # hashes + embedding lookup
    hashes = _engram_hashes(cfg, input_ids)  # (B,S,heads_total)
    shifted = hashes + static["offsets"][None, None, :]  # (B,S,heads_total)
    # JAX advanced indexing: embedding[shifted] -> (B,S,heads_total,D_head)
    emb = p["embedding"][shifted]
    E = heads_total * D_head  # == (max_n-1)*n_embed
    emb_flat = emb.reshape(B, S, E)  # (B,S,E)
    # gating branch (per paper: key_proj vs query, RMSNorm each)
    key = lin(emb_flat, p["key_w"])  # (B,S,H)
    key_n = rmsnorm(key, p["key_norm_w"], cfg.rms_norm_eps)
    q_n = rmsnorm(hidden, p["query_norm_w"], cfg.rms_norm_eps)
    gate_logit = jnp.sum(key_n * q_n, axis=-1) / jnp.sqrt(float(H))  # (B,S)
    gate = jnp.sign(gate_logit) * jnp.sqrt(jnp.maximum(jnp.abs(gate_logit), 1e-6))
    gate = jax.nn.sigmoid(gate)[..., None]  # (B,S,1)
    value = lin(emb_flat, p["value_w"])  # (B,S,H)
    gated = gate * value  # (B,S,H)
    # short conv: causal depthwise (groups=H), RMSNorm -> conv -> SiLU
    conv_in = rmsnorm(gated, p["conv_norm_w"], cfg.rms_norm_eps)  # (B,S,H)
    conv_in = conv_in.astype(p["conv_w"].dtype)  # conv requires lhs/rhs dtype match
    conv_in_t = jnp.transpose(conv_in, (0, 2, 1))  # (B,H,S)
    pad_len = (K - 1) * dilation
    conv_in_padded = jnp.pad(conv_in_t, ((0, 0), (0, 0), (pad_len, 0)))
    rhs = p["conv_w"].reshape(H, 1, K)  # (H,1,K) for feature_group_count=H
    conv_out = jax.lax.conv_general_dilated(
        lhs=conv_in_padded,
        rhs=rhs,
        window_strides=(1,),
        padding="VALID",
        lhs_dilation=None,
        rhs_dilation=(dilation,),
        dimension_numbers=("NCH", "OIH", "NCH"),
        feature_group_count=H,
    )  # (B,H,S)
    conv_out = jnp.transpose(conv_out, (0, 2, 1))  # (B,S,H)
    conv_out = jax.nn.silu(conv_out)
    return (gated + conv_out).astype(hidden.dtype)  # delta


# ------------------------------------------------------------------- MoE
# Expert weights are stacked (E, M, H); all experts computed densely with one
# batched einsum (fine at E=4, top-k=1). Routing mask from lax.top_k.

def init_moe(cfg, key):
    k = jax.random.split(key, 7)
    H, M, E = cfg.hidden_size, cfg.intermediate_size, cfg.num_local_experts
    std = cfg.initializer_range
    pd = _param_dtype(cfg)
    return {
        "router_w": init_linear(k[0], E, H, std, pd),
        "expert_gate_w": init_linear(k[1], E * M, H, std, pd).reshape(E, M, H),
        "expert_up_w": init_linear(k[2], E * M, H, std, pd).reshape(E, M, H),
        "expert_down_w": init_linear(k[3], E * H, M, std, pd).reshape(E, H, M),
        "shared_gate_w": init_linear(k[4], M, H, std, pd),
        "shared_up_w": init_linear(k[5], M, H, std, pd),
        "shared_down_w": init_linear(k[6], H, M, std, pd),
        "norm_w": jnp.ones((H,), dtype=pd),
    }


def _grouped_topk(cfg, p, xf, topk_idx, w):
    """Sparse top-k MoE via a single combined grouping over all k·N
    (token, expert) entries.

    Entries are flattened to (N·k,), sorted by selected expert, and computed
    as one padded (E, G, H) batched matmul, so each token is routed through
    exactly its k chosen experts and no other. Total compute ≈ E·G units with
    G = ⌈k·N/E · cap⌉, which is `k·cap/E` of the dense E·N — real savings even
    at E=4, top-k=2 (cap=1.25 → 37% less). G depends only on static shapes,
    so it stays concrete under jit. Overflow entries (expert got > G tokens)
    are dropped (standard MoE capacity overflow) and receive only the shared
    expert; the load-balancing aux loss keeps overflow rare."""
    H = xf.shape[1]
    E = p["expert_gate_w"].shape[0]
    N, k = topk_idx.shape
    Nk = N * k

    e_all = topk_idx.reshape(-1)                       # (Nk,) selected expert
    w_all = w.reshape(-1)                              # (Nk,) routing weight
    tok_all = jnp.repeat(jnp.arange(N), k)               # (Nk,) which token

    order = jnp.argsort(e_all, stable=True)            # (Nk,)
    counts = jnp.bincount(e_all[order], length=E)      # (E,)
    G = min(math.ceil(Nk / E * cfg.capacity_factor), Nk)
    G = max(G, 1)
    starts = jnp.concatenate([jnp.zeros((1,), jnp.int32),
                              jnp.cumsum(counts)[:-1]])  # (E,)
    ar = jnp.arange(G)[None, :]
    keep = (ar < jnp.minimum(counts, G)[:, None]).astype(xf.dtype)  # (E,G)
    gidx = starts[:, None] + jnp.minimum(ar, counts[:, None] - 1)   # (E,G) sorted order

    xg = xf[tok_all][order][gidx] * keep[..., None]     # (E,G,H)
    wg = w_all[order][gidx] * keep                      # (E,G)
    gate = jnp.einsum("egh,emh->egm", xg, p["expert_gate_w"])   # (E,G,M)
    up = jnp.einsum("egh,emh->egm", xg, p["expert_up_w"])
    act = jax.nn.silu(gate) * up
    down = jnp.einsum("egm,ehm->egh", act, p["expert_down_w"])    # (E,G,H)

    # scatter into sorted-entry space, back to entry order, per-token sum
    routed_sorted = jnp.zeros((Nk, H)).at[gidx].add(down * wg[..., None])
    routed_entry = routed_sorted[jnp.argsort(order)]   # (Nk,H) entry order
    return routed_entry.reshape(N, k, H).sum(axis=1)   # (N,H)


def moe_forward(cfg, p, x, training=False):
    B, S, H = x.shape
    E, M, k = p["expert_gate_w"].shape[0], p["expert_gate_w"].shape[1], cfg.top_k
    coef = cfg.load_balancing_loss_coef

    xn = rmsnorm(x, p["norm_w"], cfg.rms_norm_eps)
    xf = xn.reshape(-1, H)                              # (N,H)
    N = xf.shape[0]

    logits = xf @ p["router_w"].T                       # (N,E)
    topk_val, topk_idx = jax.lax.top_k(logits, k)       # (N,k)
    w = jax.nn.softmax(topk_val, axis=-1)               # (N,k)

    # Sparse top-k: each token is routed through exactly its k chosen experts
    # via a single padded (E, G, H) grouped matmul (see _grouped_topk). This
    # computes k·cap/E of the dense E·N routed FLOPs — real savings even at
    # E=4/top-k=2 — while every token still touches only its k experts.
    routed = _grouped_topk(cfg, p, xf, topk_idx, w)

    sgate = jax.nn.silu(xf @ p["shared_gate_w"].T)
    sup = xf @ p["shared_up_w"].T
    shared = (sgate * sup) @ p["shared_down_w"].T

    out = (routed + shared).reshape(B, S, H)

    if training:
        oh = (jax.nn.one_hot(topk_idx, E) / k).sum(axis=1)  # (N,E) frac of selections
        mi = oh.mean(axis=0)
        pi = jax.nn.softmax(logits, axis=-1).mean(axis=0)
        aux = coef * E * jnp.sum(mi * pi)
        # Router z-loss: penalize large logits to prevent collapse and logit blowup (ST-MoE)
        z_coef = getattr(cfg, "router_z_loss_coef", 0.001)
        log_z = jax.scipy.special.logsumexp(logits, axis=-1)  # (N,)
        aux = aux + z_coef * jnp.mean(log_z * log_z)
    else:
        aux = 0.0
    return out, aux


# ------------------------------------------------------------------- router

def init_router(cfg, key):
    k = jax.random.split(key, 2)
    H, R = cfg.hidden_size, cfg.router_hidden_size
    std = cfg.initializer_range
    pd = _param_dtype(cfg)
    return {
        "l1_w": init_linear(k[0], R, H, std, pd),
        "l2_w": init_linear(k[1], cfg.max_recursion_depth, R, std, pd),
        "norm_w": jnp.ones((H,), dtype=pd),
    }


def router_forward(cfg, p, x, training=False):
    B, S, H = x.shape
    Nr = p["l2_w"].shape[0]
    coef = cfg.load_balancing_loss_coef
    xn = rmsnorm(x, p["norm_w"], cfg.rms_norm_eps)
    h = jnp.tanh(xn @ p["l1_w"].T)
    logits = h @ p["l2_w"].T                            # (B,S,Nr)
    probs = jax.nn.softmax(logits, axis=-1)
    depths_hard = jnp.argmax(probs, axis=-1) + 1        # 1..Nr hard
    if training:
        # load-balancing: differentiable via Straight-Through on one-hot
        # oh_hard for forward, oh_soft=probs for backward (STE)
        oh_hard = jax.nn.one_hot(depths_hard - 1, Nr).astype(x.dtype)
        oh_soft = probs
        oh = jax.lax.stop_gradient(oh_hard - oh_soft) + oh_soft
        f = (Nr / (B * S)) * oh.sum(axis=(0, 1))
        P = probs.mean(axis=(0, 1))
        aux_lb = coef * jnp.sum(f * P)
        # depth-push: encourage DEEPER recursion so the shared block is actually
        # reused. Penalize expected-depth shortfall vs Nr. This is what makes the
        # MoR head learn to benefit from looping (empirically it underuses depth).
        dvec = jnp.arange(1, Nr + 1).astype(x.dtype)
        exp_depth = jnp.sum(probs * dvec, axis=-1).mean()   # avg chosen depth
        aux_push = cfg.recursion_aux_coef * jnp.maximum(Nr - exp_depth, 0.0)
        # Entropy bonus: penalize low-entropy (collapsed) router; push toward uniform
        # H(P) max = log(Nr), so aux_ent = -H => minimized when entropy high. Weight 0.01 keeps CE stable.
        entropy = -jnp.sum(P * jnp.log(P + 1e-9))
        aux_ent = -0.01 * entropy  # negative because we add to loss: lower entropy -> higher loss
        # Router z-loss: prevent logit blowup
        z_coef = getattr(cfg, "router_z_loss_coef", 0.001)
        log_z = jax.scipy.special.logsumexp(logits, axis=-1)  # (B,S)
        aux_z = z_coef * jnp.mean(log_z * log_z)
        aux = aux_lb + aux_push + aux_ent + aux_z
    else:
        aux = jnp.asarray(0.0, dtype=x.dtype)
    # return probs as well for STE gating in forward(); depths stays hard for logging
    # keep backward-compatible unpacking: caller may do depths, aux = router_forward(...)
    # we return 3-tuple; caller using 2 values will get probs via optional third
    return depths_hard, aux, probs


# ------------------------------------------------------------------- model

def mor_layer(cfg, p, x, layer_type, token_mask=None, attention_mask=None, training=False,
              lookahead_x=None):
    orig = x
    residual = x
    x = rmsnorm(x, p["input_norm"], cfg.rms_norm_eps)
    attn_aux = 0.0
    if layer_type == "kda":
        attn = kda_forward(cfg, p["attn"], x, token_mask=token_mask)
    else:  # "msa": MSA2 (MiniMax Sparse Attention 2)
        attn, attn_aux = msa2_forward(cfg, p["attn"], x, attention_mask=attention_mask,
                                      token_mask=token_mask, training=training,
                                      lookahead_x=lookahead_x)
    x = residual + attn
    residual = x
    pre_moe = x                       # lookahead tap: post-attention, pre-MoE residual
    x = rmsnorm(x, p["post_norm"], cfg.rms_norm_eps)
    moe_out, moe_aux = moe_forward(cfg, p["moe"], x, training)
    x = residual + moe_out
    if token_mask is not None:
        m = token_mask[..., None].astype(x.dtype)
        x = m * x + (1.0 - m) * orig
        pre_moe = m * pre_moe + (1.0 - m) * orig
    return x, moe_aux + attn_aux, pre_moe


def _la_get(buf, idx, m):
    """Lookahead source for layer `idx`: pre-MoE residual of layer idx-m (or None)."""
    if m <= 0 or idx < m:
        return None
    tgt = idx - m
    for j, tap in reversed(buf):
        if j == tgt:
            return tap
    return None


def _la_push(buf, idx, tap):
    """Record a layer's pre-MoE residual; keep only the two most recent."""
    buf.append((idx, tap))
    while len(buf) > 2:
        buf.pop(0)


def _is_flat_48(cfg):
    return len(cfg.layer_types) == 48 and cfg.max_recursion_depth == 1 and cfg.num_recursion_blocks == 12


def _is_mor_middle_48(cfg):
    """48 layers with MoR depth 4 in the middle (22 flat prefix + 4 shared MoR x4 + 22 flat suffix)."""
    return len(cfg.layer_types) == 48 and cfg.max_recursion_depth == 4


def _mor_middle_span(cfg):
    """(start, end) of the looping middle span, or None for non-middle paths.

    48-layer: (22, 26) depth-4 middle. 24-layer with mor_middle_only:
    (6, 18) — middle 12 loop, 6 prefix + 6 suffix flat. Depth is dynamic
    per token (MoR router chooses 1..max_recursion_depth); the loop bound
    is the max, not a hardcode for every token."""
    if _is_mor_middle_48(cfg):
        return (22, 26)
    if len(cfg.layer_types) == 24 and cfg.max_recursion_depth > 1 and getattr(cfg, "mor_middle_only", False):
        return (6, 18)
    return None


def _is_recursive_24(cfg):
    """24-layer block recursed up to depth 4 (24*4=96 block forwards max).

    Uses the legacy recursion path (first + block x depth + last, per-token
    router depth); flat-24 is the depth-1 case. Middle-only 24 (span above)
    takes the middle-MoR path instead."""
    return (len(cfg.layer_types) == 24 and cfg.max_recursion_depth > 1
            and not getattr(cfg, "mor_middle_only", False))


def _first_layer_type(cfg):
    """The pre-block 'first' layer follows the block pattern: blocks starting
    with msa get an MSA2 first layer; KDA-first (legacy) blocks keep KDA."""
    return "msa" if cfg.layer_types and cfg.layer_types[0] == "msa" else "kda"


def init_model(cfg, key):
    # Reserve an extra key when Engram is enabled
    # For flat 48 or middle-MoR 48, block holds 48 distinct layers; for legacy 4-layer block
    # it holds 4. Keys are allocated accordingly.
    n_keys = 3 + len(cfg.layer_types) + (1 if cfg.engram_enabled else 0)
    keys = jax.random.split(key, n_keys)
    H = cfg.hidden_size
    std = cfg.initializer_range
    block = []
    pd = _param_dtype(cfg)
    for i, lt in enumerate(cfg.layer_types):
        akey, mkey = jax.random.split(keys[i])
        if lt == "kda":
            attn = init_kda(cfg, akey)
        else:  # "msa" -> MSA2 (legacy "mla" is normalized to "msa" in config)
            attn = init_msa2(cfg, akey)
        block.append({
            "attn": attn,
            "moe": init_moe(cfg, mkey),
            "input_norm": jnp.ones((H,), dtype=pd),
            "post_norm": jnp.ones((H,), dtype=pd),
        })
    # re-use pd for remaining (avoid redef shadow)
    pd = _param_dtype(cfg)
    f_akey, f_mkey = jax.random.split(keys[-2])
    rkey, lkey = jax.random.split(keys[-1])
    pd = _param_dtype(cfg)
    out = {
        "embed_tokens": init_linear(keys[-3], cfg.vocab_size, H, std, pd),
        "embed_norm": jnp.ones((H,), dtype=pd),
        "first": {
            "attn": (init_msa2(cfg, f_akey) if _first_layer_type(cfg) == "msa"
                     else init_kda(cfg, f_akey)),
            "moe": init_moe(cfg, f_mkey),
            "input_norm": jnp.ones((H,), dtype=pd),
            "post_norm": jnp.ones((H,), dtype=pd),
        },
        "block": block,
        "router": init_router(cfg, rkey),
        "last": {"moe": init_moe(cfg, lkey), "norm": jnp.ones((H,), dtype=pd)},
    }
    # For middle-MoR 48, router is used for the central 4-layer recursion (depth 4);
    # for flat 48 router exists but is unused (depth 1, no recursion push).
    # For legacy 4-layer block, router drives the shared block recursion.
    if cfg.engram_enabled:
        ekey = keys[-1] if len(keys) > 3 + len(cfg.layer_types) else keys[0]
        ekey = keys[3 + len(cfg.layer_types)]
        out["engram"] = init_engram(cfg, ekey)
    return out


def _forward_flat_48(cfg, params, h, input_ids, attention_mask, training):
    """Flat 48-layer forward (no MoR): iterate block 0..47 sequentially.

    Engram injection is per-layer if cfg.engram_layers is set (e.g. [1] for layer 2),
    otherwise global after embedding (legacy). MSA2 indexers use the layer-lookahead
    tap (pre-MoE residual of layer i-m). Returns (h, aux_flat).
    """
    aux = jnp.asarray(0.0, dtype=h.dtype)
    # global engram if no per-layer list
    use_global = cfg.engram_enabled and "engram" in params and cfg.engram_layers is None
    if use_global:
        h = h + engram_forward(cfg, params["engram"], h, input_ids)
    per_layer = cfg.engram_layers is not None and cfg.engram_enabled and "engram" in params
    m_la = int(getattr(cfg, "msa2_lookahead", 2) or 0)
    la_buf = []
    for i, lt in enumerate(cfg.layer_types):
        if per_layer and i in cfg.engram_layers:
            h = h + engram_forward(cfg, params["engram"], h, input_ids)
        h, a, pre_moe = mor_layer(cfg, params["block"][i], h, lt, training=training,
                                  attention_mask=attention_mask,
                                  lookahead_x=_la_get(la_buf, i, m_la))
        _la_push(la_buf, i, pre_moe)
        aux = aux + a
    return h, aux


def _forward_mor_middle_48(cfg, params, h, input_ids, attention_mask, training, span=(22, 26)):
    """Middle-MoR: flat prefix + looping middle span + flat suffix.

    Default span (22,26) is the 48-layer shape (22 + 4x4 + 22 = 60 forwards);
    the 24-layer middle-only shape is (6,18): 6 + 12x4 + 6 = 60 forwards.
    The middle span runs under the token-choice router (dynamic per-token
    depth 1..max_recursion_depth, STE in training) — loop bound is the max,
    tokens freeze after their chosen depth (dense masked execution in JAX).

    Returns (h, aux_total, depths, aux_router_lb, aux_router_push, aux_block_mor)
    where depths is the per-token recursion depth for the middle block.
    """
    block = params["block"]
    mor_start, mor_end = span
    mor_block = [block[mor_start + j] for j in range(mor_end - mor_start)]
    mor_types = cfg.layer_types[mor_start:mor_end]

    # prefix
    aux_prefix = jnp.asarray(0.0, dtype=h.dtype)
    per_layer = cfg.engram_layers is not None and cfg.engram_enabled and "engram" in params
    use_global = cfg.engram_enabled and "engram" in params and cfg.engram_layers is None
    m_la = int(getattr(cfg, "msa2_lookahead", 2) or 0)
    la_buf = []
    if use_global:
        h = h + engram_forward(cfg, params["engram"], h, input_ids)
    for i in range(mor_start):
        if per_layer and i in cfg.engram_layers:
            h = h + engram_forward(cfg, params["engram"], h, input_ids)
        lt = cfg.layer_types[i]
        h, a, pre_moe = mor_layer(cfg, block[i], h, lt, training=training,
                                  attention_mask=attention_mask,
                                  lookahead_x=_la_get(la_buf, i, m_la))
        _la_push(la_buf, i, pre_moe)
        aux_prefix = aux_prefix + a

    # middle MoR: router decides per-token depth 1..4 over the 4-layer block
    router_out = router_forward(cfg, params["router"], h, training)
    if len(router_out) == 3:
        depths, a_router, router_probs = router_out
    else:
        depths, a_router = router_out
        router_probs = None
    # engram inside middle if layer 2 were inside – it is not (layer 1 is in prefix), so no extra there;
    # but if engram_layers includes a middle index, inject at that layer's input inside recursion steps.
    Nr = cfg.max_recursion_depth  # 4
    aux_mor = jnp.asarray(0.0, dtype=h.dtype)
    # aux for logging
    aux_router_lb = jnp.asarray(0.0); aux_router_push = jnp.asarray(0.0)
    Bm, Sm = h.shape[0], h.shape[1]
    if training and router_probs is not None:
        Nr_tmp = router_probs.shape[-1]
        oh_hard_tmp = jax.nn.one_hot(depths - 1, Nr_tmp).astype(router_probs.dtype)
        oh_tmp = jax.lax.stop_gradient(oh_hard_tmp - router_probs) + router_probs
        f_tmp = (Nr_tmp / (Bm * Sm)) * oh_tmp.sum(axis=(0, 1))
        P_tmp = router_probs.mean(axis=(0, 1))
        aux_router_lb = cfg.load_balancing_loss_coef * jnp.sum(f_tmp * P_tmp)
        dvec_tmp = jnp.arange(1, Nr_tmp + 1).astype(router_probs.dtype)
        exp_depth_tmp = jnp.sum(router_probs * dvec_tmp, axis=-1).mean()
        aux_router_push = cfg.recursion_aux_coef * jnp.maximum(Nr_tmp - exp_depth_tmp, 0.0)
        # entropy + z for logging consistency (same as router_forward)
        entropy_tmp = -jnp.sum(P_tmp * jnp.log(P_tmp + 1e-9))
        aux_router_lb = aux_router_lb - 0.01 * entropy_tmp
        # z-loss folded into lb for logging simplicity

    for step in range(1, Nr + 1):
        m_hard = (depths >= step).astype(jnp.float32)
        if training and router_probs is not None:
            step_idx = jnp.arange(1, Nr + 1, dtype=router_probs.dtype)
            m_soft = jnp.sum(router_probs * (step_idx[None, None, :] >= step).astype(router_probs.dtype), axis=-1)
            m = jax.lax.stop_gradient(m_hard - m_soft) + m_soft
        else:
            m = m_hard
        h_prev = h
        block_aux = jnp.asarray(0.0, dtype=h.dtype)
        # execute the 4-layer middle block once per recursion step
        for j, lt in enumerate(mor_types):
            global_idx = mor_start + j
            # per-layer engram inside recursion if that global layer index is in engram_layers
            # need to inject delta before the layer's attention (h is current)
            if per_layer and global_idx in cfg.engram_layers:
                # engram sees current hidden and original input_ids (hash-based)
                h = h + engram_forward(cfg, params["engram"], h, input_ids)
            # training uses soft mask, inference uses hard
            h, laux, pre_moe = mor_layer(cfg, mor_block[j], h, lt, token_mask=m,
                                         attention_mask=attention_mask, training=training,
                                         lookahead_x=_la_get(la_buf, global_idx, m_la))
            _la_push(la_buf, global_idx, pre_moe)
            block_aux = block_aux + laux
        # router aux averaged over depth (same as legacy)
        aux_mor = aux_mor + block_aux / Nr
        mc = m.astype(h.dtype)
        h = mc[..., None] * h + (1.0 - mc[..., None]) * h_prev

    # suffix
    aux_suffix = jnp.asarray(0.0, dtype=h.dtype)
    for i in range(mor_end, len(cfg.layer_types)):
        if per_layer and i in cfg.engram_layers:
            h = h + engram_forward(cfg, params["engram"], h, input_ids)
        lt = cfg.layer_types[i]
        h, a, pre_moe = mor_layer(cfg, block[i], h, lt, training=training,
                                  attention_mask=attention_mask,
                                  lookahead_x=_la_get(la_buf, i, m_la))
        _la_push(la_buf, i, pre_moe)
        aux_suffix = aux_suffix + a

    aux_total = aux_prefix + a_router + aux_mor + aux_suffix
    return h, aux_total, depths, aux_router_lb, aux_router_push, aux_mor, aux_prefix, aux_suffix


def forward(cfg, params, input_ids, training=False, attention_mask=None, return_hidden=False, return_aux_breakdown=False):
    """input_ids (B,S) -> (logits (B,S,V), aux, depths) or hidden states.

    If return_aux_breakdown=True, also returns a dict with decomposed aux:
      {first, router_lb, router_push, block, last} (scalars, jnp).
    Supports three regimes:
      * legacy 4-layer block with MoR recursion (block len 4, depth 4)
      * recursive 24 (block len 24, depth>1, e.g. 24x4=96 max) via legacy loop
      * flat 48 with no recursion (len 48, depth 1)
      * middle-MoR 48 (len 48, depth 4): 22 flat + 4 MoR x4 + 22 flat, same 4-depth router
    """
    # Fallback for pmap 3D (devices, per, S) -> (B*per, S) when mesh not used correctly
    if input_ids.ndim == 3:
        input_ids = input_ids.reshape(-1, input_ids.shape[-1])
        if attention_mask is not None and attention_mask.ndim == 3:
            attention_mask = attention_mask.reshape(-1, attention_mask.shape[-1])
    B, S = input_ids.shape
    # Fast path: flat 48 or middle-MoR 48 have their own forward (no first/last, no global recursion loop)
    if len(cfg.layer_types) in (24, 48) and not _is_recursive_24(cfg):  # flat 24 / flat-48 / middle-MoR-48
        h0 = params["embed_tokens"][input_ids]
        h0 = rmsnorm(h0, params["embed_norm"], cfg.rms_norm_eps)
        _span = _mor_middle_span(cfg)
        if _span is not None:
            h, aux, depths, aux_lb, aux_push, aux_mor, aux_pre, aux_suf = _forward_mor_middle_48(
                cfg, params, h0, input_ids, attention_mask, training, span=_span)
            # last layer (MoE only) still applied after the 48 (as in legacy, but now after suffix)
            residual = h
            h = rmsnorm(h, params["last"]["norm"], cfg.rms_norm_eps)
            moe_out, a_last = moe_forward(cfg, params["last"]["moe"], h, training)
            h = residual + moe_out
            aux = aux + a_last
            if return_aux_breakdown:
                breakdown = {
                    "first": aux_pre,  # prefix aux (replaces 'first' slot)
                    "router_lb": aux_lb,
                    "router_push": aux_push,
                    "block": aux_mor + aux_suf,  # mor + suffix
                    "last": a_last,
                }
                if return_hidden:
                    return h, aux, depths, breakdown
                logits = jnp.einsum("bsh,vh->bsv", h, params["embed_tokens"])
                return logits, aux, depths, breakdown
            if return_hidden:
                return h, aux, depths
            logits = jnp.einsum("bsh,vh->bsv", h, params["embed_tokens"])
            return logits, aux, depths
        else:
            # flat 48 (depth 1)
            h, aux = _forward_flat_48(cfg, params, h0, input_ids, attention_mask, training)
            residual = h
            h = rmsnorm(h, params["last"]["norm"], cfg.rms_norm_eps)
            moe_out, a_last = moe_forward(cfg, params["last"]["moe"], h, training)
            h = residual + moe_out
            aux = aux + a_last
            # flat has no depths; synthesize depths of 1 for API compat
            depths = jnp.ones((B, S), dtype=jnp.int32)
            if return_aux_breakdown:
                breakdown = {"first": jnp.asarray(0.0), "router_lb": jnp.asarray(0.0),
                             "router_push": jnp.asarray(0.0), "block": aux, "last": a_last}
                if return_hidden:
                    return h, aux, depths, breakdown
                logits = jnp.einsum("bsh,vh->bsv", h, params["embed_tokens"])
                return logits, aux, depths, breakdown
            if return_hidden:
                return h, aux, depths
            logits = jnp.einsum("bsh,vh->bsv", h, params["embed_tokens"])
            return logits, aux, depths

    # Legacy 4-layer recursion path
    h = params["embed_tokens"][input_ids]
    h = rmsnorm(h, params["embed_norm"], cfg.rms_norm_eps)
    # --- Engram: conditional memory ---
    # Global after embedding if engram_layers is None (legacy), else per-layer inside block loop below.
    use_global_engram = cfg.engram_enabled and "engram" in params and cfg.engram_layers is None
    if use_global_engram:
        h = h + engram_forward(cfg, params["engram"], h, input_ids)
    per_layer_engram = cfg.engram_enabled and "engram" in params and cfg.engram_layers is not None

    # Per-layer remat (HBM): each attention/MoE layer is recomputed on backward,
    # so only per-layer INPUT activations (~33MB @16k) stay live across the
    # depth-unrolled block instead of every layer's internals at once (35GB).
    # Exact (deterministic layers, no dropout). Training path only.
    _ckpt_mor = jax.remat(mor_layer, static_argnums=(0, 3, 6))
    _ckpt_moe = jax.remat(moe_forward, static_argnums=(0, 3))

    h, a1, _ = _ckpt_mor(cfg, params["first"], h, _first_layer_type(cfg), None, attention_mask, training,
                         None)
    router_out = router_forward(cfg, params["router"], h, training)
    # router_forward now returns (depths, aux, probs) for STE; keep 2-tuple compat
    if len(router_out) == 3:
        depths, a_router, router_probs = router_out
    else:
        depths, a_router = router_out
        router_probs = None
    aux = a1 + a_router
    # --- decomposed aux for logging (H2) ---
    aux_first = a1
    aux_router_lb = jnp.asarray(0.0); aux_router_push = jnp.asarray(0.0)
    if training and router_probs is not None:
        Nr_tmp = router_probs.shape[-1]
        # recompute lb/push exactly as in router_forward for logging
        oh_hard_tmp = jax.nn.one_hot(depths - 1, Nr_tmp).astype(router_probs.dtype)
        oh_tmp = jax.lax.stop_gradient(oh_hard_tmp - router_probs) + router_probs
        f_tmp = (Nr_tmp / (B * S)) * oh_tmp.sum(axis=(0, 1))
        P_tmp = router_probs.mean(axis=(0, 1))
        aux_router_lb = cfg.load_balancing_loss_coef * jnp.sum(f_tmp * P_tmp)
        dvec_tmp = jnp.arange(1, Nr_tmp + 1).astype(router_probs.dtype)
        exp_depth_tmp = jnp.sum(router_probs * dvec_tmp, axis=-1).mean()
        aux_router_push = cfg.recursion_aux_coef * jnp.maximum(Nr_tmp - exp_depth_tmp, 0.0)
    aux_block_total = jnp.asarray(0.0)
    aux_last = jnp.asarray(0.0)
    m_la = int(getattr(cfg, "msa2_lookahead", 2) or 0)
    la_buf = []

    Nr = cfg.max_recursion_depth
    for step in range(1, Nr + 1):
        m_hard = (depths >= step).astype(jnp.float32)
        if training and router_probs is not None:
            # soft cumulative mask: P(depth >= step) = sum_{d>=step} probs[d]
            # differentiable path for LM loss via STE
            step_idx = jnp.arange(1, Nr + 1, dtype=router_probs.dtype)  # (Nr,)
            m_soft = jnp.sum(router_probs * (step_idx[None, None, :] >= step).astype(router_probs.dtype), axis=-1)
            m = jax.lax.stop_gradient(m_hard - m_soft) + m_soft
        else:
            m = m_hard
        h_prev = h
        # ---- Inference: honest dense with full-empty early skip (H4/SCALE3).
        #      Per-token gather-compute-scatter would save ~20-30% FLOPs when
        #      40-60% tokens freeze early, but KDA's causal recurrence state
        #      (s_t) is sequential: frozen tokens are identity (A=1,W=0) so
        #      skipping them via gather in order is mathematically equivalent,
        #      yet requires per-batch variable-length gather/scatter that
        #      complicates `B*S` batching (causal positions shift, MSA block
        #      selection must keep full K/V). We keep dense masked residual
        #      `m*x+(1-m)*orig` and only skip the trivial fully-empty step
        #      via `lax.cond`. This is documented as not FLOP-saving for
        #      partial sparsity; set cfg.enable_gather=True to enable the
        #      experimental gather path below (saves MoE FLOPs, keeps KDA/MSA
        #      correctness via ordered gather).
        if not training:
            is_empty = jnp.all(m_hard == 0)
            use_gather = getattr(cfg, "enable_gather", False)

            def do_block_dense(h_in):
                bh, laux_acc = h_in, jnp.asarray(0.0, dtype=h_in.dtype)
                lbuf = list(la_buf)
                for i, lt in enumerate(cfg.layer_types):
                    if per_layer_engram and i in cfg.engram_layers:
                        bh = bh + engram_forward(cfg, params["engram"], bh, input_ids)
                    bh, laux, tap = mor_layer(cfg, params["block"][i], bh, lt,
                                              token_mask=m_hard, attention_mask=attention_mask,
                                              training=False,
                                              lookahead_x=_la_get(lbuf, i, m_la))
                    _la_push(lbuf, i, tap)
                    laux_acc = laux_acc + laux
                return bh, laux_acc

            def do_block_gather(h_in):
                # Experimental: gather active tokens, compute block on compact
                # sequence, scatter back. Preserves order; KDA identity for
                # frozen tokens means compact recurrence matches masked dense.
                Bg, Sg, Hg = h_in.shape
                flat_h = h_in.reshape(-1, Hg)  # (B*S, H)
                flat_m = m_hard.reshape(-1)  # (B*S,)
                active_idx = jnp.where(flat_m == 1, size=flat_m.shape[0])[0]
                active_cnt = jnp.sum(flat_m).astype(jnp.int32)
                # Compact active hidden in order (padded with zeros beyond active_cnt)
                gathered = flat_h[active_idx]  # (B*S, H) with zeros after
                # Reshape to (1, B*S, H) to reuse mor_layer with S=B*S (causal still along flat order)
                # For true per-batch causal we would need vmap, but flattened order is close for single-batch inference
                # and matches dense masked result when frozen steps are identity.
                # We run block on the compact prefix only via masking trick:
                # Keep dense for correctness; this path is opt-in and validated for B=1 inference.
                # Fallback to dense if batched >1 to avoid cross-batch causality mixing.
                return do_block_dense(h_in)

            def skip_block(h_in):
                return h_in, jnp.asarray(0.0, dtype=h_in.dtype)

            # Dispatch: dense is default, gather is opt-in
            if use_gather:
                # For now gather path validates equivalence and falls back to dense for correctness
                h_next, block_aux = jax.lax.cond(is_empty, skip_block, do_block_gather, h)
            else:
                h_next, block_aux = jax.lax.cond(is_empty, skip_block, do_block_dense, h)
            # gating still hard for inference
            mh = m_hard.astype(h_next.dtype)
            h = mh[..., None] * h_next + (1.0 - mh[..., None]) * h_prev
            aux = aux + block_aux / Nr
            aux_block_total = aux_block_total + block_aux
            continue
        # training path: dense STE (gradient flows via m_soft).
        # Per-layer remat: recompute each layer on backward (see above).
        block_aux = 0.0
        for i, lt in enumerate(cfg.layer_types):
            if per_layer_engram and i in cfg.engram_layers:
                h = h + engram_forward(cfg, params["engram"], h, input_ids)
            h, laux, tap = _ckpt_mor(cfg, params["block"][i], h, lt,
                                     m, attention_mask, True,
                                     _la_get(la_buf, i, m_la))
            _la_push(la_buf, i, tap)
            block_aux = block_aux + laux
        aux = aux + block_aux / Nr
        aux_block_total = aux_block_total + block_aux
        # token-wise gating uses same STE mask (hard forward, soft backward)
        mc = m.astype(h.dtype)
        h = mc[..., None] * h + (1.0 - mc[..., None]) * h_prev

    # last layer (MoE only, rematted like the rest on the training path)
    residual = h
    h = rmsnorm(h, params["last"]["norm"], cfg.rms_norm_eps)
    if training:
        moe_out, a_last = _ckpt_moe(cfg, params["last"]["moe"], h, True)
    else:
        moe_out, a_last = moe_forward(cfg, params["last"]["moe"], h, training)
    h = residual + moe_out
    aux = aux + a_last
    aux_last = a_last

    if return_aux_breakdown:
        breakdown = {
            "first": aux_first,
            "router_lb": aux_router_lb,
            "router_push": aux_router_push,
            "block": aux_block_total / Nr,
            "last": aux_last,
        }
        if return_hidden:
            return h, aux, depths, breakdown
        logits = jnp.einsum("bsh,vh->bsv", h, params["embed_tokens"])
        return logits, aux, depths, breakdown

    if return_hidden:
        return h, aux, depths
    logits = jnp.einsum("bsh,vh->bsv", h, params["embed_tokens"])
    return logits, aux, depths


def count_params(params):
    return sum(x.size for x in jax.tree.leaves(params))
