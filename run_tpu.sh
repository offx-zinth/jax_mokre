#!/usr/bin/env bash
# Launch MoRE TinyStories training on a TPU v5e-1 (16GB HBM) host.
# Run from the repo root:  bash jax_mokre/run_tpu.sh [extra args ...]

set -euo pipefail

# --- JAX for TPU (Colab / Kaggle / TPU VM all use the same wheel) ----------
pip install -q --upgrade "jax[tpu]" \
    -f https://storage.googleapis.com/jax-releases/lts/jax_releases.html || true
pip install -q optax transformers huggingface_hub pyarrow

python3 -c "import jax; print('devices:', jax.devices())"

# --- Training ----------------------------------------------------------------
# Kaggle TPU v5e-8: 8 chips/devices, 128GB HBM total (16GB/chip), 20GB
# /kaggle/working disk, host CPU/RAM vary by VM. Same script works on any
# TPU VM by env overrides (CONFIG/TOTAL_STEPS/ROLLING_WINDOW/extra args).
# - Mesh/batch/accum auto: DP+FSDP (data x model) on >=8 devices, else pmap DP.
# - Seq (500m): log curriculum 2048 warmup -> 1M (attention budget fixed 2048).
# - Data: rolling-window streaming (bg tokenize, window shards in RAM, disk-thin).
# - Ckpt: params-only latest-2 when disk <45GB; set HF_CKPT_REPO/HF_TOKEN to
#   save checkpoints + jax_cache.zip directly to HF Hub instead of local disk.
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$PWD/jax_cache}"
mkdir -p jax_run "$JAX_COMPILATION_CACHE_DIR"
python3 -m jax_mokre.train \
    --config "${CONFIG:-500m}" \
    --stream \
    --rolling_window "${ROLLING_WINDOW:-4}" \
    --total_steps "${TOTAL_STEPS:-40000}" \
    --lr 3e-4 \
    --warmup_steps 2000 \
    --data_dir ./tinystories_data \
    --out_dir ./jax_run \
    --ckpt_every "${CKPT_EVERY:-2000}" \
    --gen_every "${GEN_EVERY:-500}" \
    --gen_prompt "Once upon a time," \
    "$@"