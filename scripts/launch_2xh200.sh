#!/usr/bin/env bash
# One-command 2xH200-NVL (140GB) Parallel v5 Training Launcher (~2.8-3.0 hours wall-clock, ~$21-22 total!)
# Exploits 140GB HBM3e VRAM to disable gradient checkpointing (--no-grad-ckpt) on ALL 5 models (~1.45x speedup)!
#   GPU 0 (~2.6h): Qwen3-14B-Base (keep=28, r=32) -> Qwen3-Embedding-8B v5 (fixed real \n, r=24)
#   GPU 1 (~2.9h): Gemma-2-9B (eager, r=24) -> GLM-4-9B-0414 (r=24) -> Llama-3.1-8B-Base (r=24)
#
# Usage on Vast.ai 2xH200-NVL:
#   1. Unzip h100_bundle_v5.zip into /workspace/name-that-llm && cd /workspace/name-that-llm
#   2. Put Kaggle token in ~/.kaggle/access_token (or ~/.kaggle/kaggle.json) & chmod 600 ~/.kaggle/*
#   3. Run:  tmux new -s train 'bash scripts/launch_2xh200.sh'
set -euo pipefail

mkdir -p logs outputs/oof outputs/checkpoints

echo "=== Installing dependencies (PyTorch already present on Vast.ai image) ==="
python -m pip install -q --upgrade pandas transformers accelerate peft sentencepiece protobuf rich pyarrow scikit-learn scipy safetensors kaggle six hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME="${HF_HOME:-$(pwd)/.hf_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ATTN="sdpa"
DATA="data/processed/ext_v5_hq.parquet"
test -f "$DATA" || { echo "ERROR: Missing $DATA"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "=== Launching 2 balanced H200-NVL (140GB) pipelines (ALL 5 models --no-grad-ckpt!) ==="

# GPU 0 (~2.6h): Qwen3-14B-Base (keep=28, r=32) -> Qwen3-Embedding-8B v5 (fixed real \n, r=24)
(
  export CUDA_VISIBLE_DEVICES=0
  echo "[GPU0] Starting Qwen3-14B-Base v5 (keep=28, r=32, --no-grad-ckpt) at $(date)"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-14B-Base --run-name qwen3_14b_v5 \
    --stage1-external "$DATA" --keep-layers 28 --pool-mode mean_no_bos \
    --max-len 384 --lora-r 32 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.0e-4 --weight-decay 0.04 --no-grad-ckpt --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-14B-Base --run-name qwen3_14b_v5_s2 \
    --init-from-ckpt outputs/checkpoints/qwen3_14b_v5/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --no-grad-ckpt --attn-impl "$ATTN"

  echo "[GPU0] Starting Qwen3-Embedding-8B v5 (fixed real newline, r=24, --no-grad-ckpt) at $(date)"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-Embedding-8B --run-name qwen3_emb_8b_v5 \
    --stage1-external "$DATA" --pool-mode last_token --append-eos \
    --instruct-prefix "Instruct: Identify the language model that generated the text based on its writing style.\nQuery: " \
    --max-len 448 --lora-r 24 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.2e-4 --weight-decay 0.04 --no-grad-ckpt --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-Embedding-8B --run-name qwen3_emb_8b_v5_s2 \
    --init-from-ckpt outputs/checkpoints/qwen3_emb_8b_v5/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --no-grad-ckpt --attn-impl "$ATTN"
  echo "[GPU0] ALL DONE at $(date)"
) > logs/gpu0_qwen14b_qwenemb.log 2>&1 &
PID0=$!

# GPU 1 (~2.9h): Gemma-2-9B (eager) -> GLM-4-9B-0414 -> Llama-3.1-8B-Base
(
  export CUDA_VISIBLE_DEVICES=1
  echo "[GPU1] Starting Gemma-2-9B v5 (eager softcapping parity, r=24, --no-grad-ckpt) at $(date)"
  python -m src.train_single_v4 \
    --model unsloth/gemma-2-9b --run-name gemma2_9b_v5 \
    --stage1-external "$DATA" --pool-mode mean_no_bos \
    --max-len 384 --lora-r 24 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.2e-4 --weight-decay 0.04 --no-grad-ckpt --attn-impl eager
  python -m src.train_single_v4 \
    --model unsloth/gemma-2-9b --run-name gemma2_9b_v5_s2 \
    --init-from-ckpt outputs/checkpoints/gemma2_9b_v5/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --no-grad-ckpt --attn-impl eager

  echo "[GPU1] Starting GLM-4-9B-0414 v5 (r=24, --no-grad-ckpt) at $(date)"
  python -m src.train_single_v4 \
    --model zai-org/GLM-4-9B-0414 --run-name glm4_9b_v5 \
    --stage1-external "$DATA" --pool-mode mean_no_bos \
    --max-len 384 --lora-r 24 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.2e-4 --weight-decay 0.04 --no-grad-ckpt --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model zai-org/GLM-4-9B-0414 --run-name glm4_9b_v5_s2 \
    --init-from-ckpt outputs/checkpoints/glm4_9b_v5/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --no-grad-ckpt --attn-impl "$ATTN"

  echo "[GPU1] Starting Llama-3.1-8B-Base v5 (r=24, --no-grad-ckpt) at $(date)"
  python -m src.train_single_v4 \
    --model unsloth/Meta-Llama-3.1-8B --run-name llama31_8b_v5 \
    --stage1-external "$DATA" --pool-mode mean_no_bos \
    --max-len 384 --lora-r 24 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.2e-4 --weight-decay 0.04 --no-grad-ckpt --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model unsloth/Meta-Llama-3.1-8B --run-name llama31_8b_v5_s2 \
    --init-from-ckpt outputs/checkpoints/llama31_8b_v5/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --no-grad-ckpt --attn-impl "$ATTN"
  echo "[GPU1] ALL DONE at $(date)"
) > logs/gpu1_gemma_glm_llama.log 2>&1 &
PID1=$!

echo "Started PIDs: GPU0=$PID0 GPU1=$PID1"
echo "Monitor live with:  tail -f logs/gpu*.log"
wait "$PID0" "$PID1"
echo "=== ALL 5 v5 MODELS COMPLETED! ==="
ls -lh outputs/oof/*_v5_s2_logits.npy

if [ -f "$HOME/.kaggle/access_token" ] || [ -f "$HOME/.kaggle/kaggle.json" ] || [ -n "${KAGGLE_API_TOKEN:-}" ]; then
  echo "=== Uploading to private Kaggle Dataset yongleliu/name-that-llm-ckpts-v5 ==="
  python scripts/upload_ckpts_v5.py
else
  echo "NOTE: No ~/.kaggle/access_token or ~/.kaggle/kaggle.json found; skipping auto-upload."
  echo "      Your 5 models are saved in outputs/checkpoints/*_v5_s2 and outputs/oof/*_v5_s2_logits.npy."
fi
