#!/usr/bin/env bash
# Phase 2 2xH200-NVL (140GB) Launcher (~3.2-3.5 hours wall-clock, ~$24-26 total!)
# Runs:
#   1) 4-Family Reference Causal-LM Token-Likelihood + Fast-DetectGPT Curvature precompute (~2.5 min total!)
#      (Qwen3-14B-Base, Gemma-2-9B, GLM-4-9B-0414, Llama-3.1-8B on official train.csv -> outputs/features/ref_*_train.parquet)
#   2) 4 Flagship Phase 2 Readers (ALL 100% Kaggle-verified & native FP16 on 2xT4, zero AWQ/quantization risk!):
#      GPU 0 (~3.1h):
#        - Ref-NLL: Qwen3-14B-Base + GLM-4-9B-0414 (~2 min)
#        - Qwen3-32B (keep=22/64 layers, ~23.3 GB FP16 on 2xT4, r=32, max_len=384)
#        - Qwen3-14B-Base Long-Context (keep=28/40 layers, r=24, max_len=768 -> full-passage cadence!)
#      GPU 1 (~3.1h):
#        - Ref-NLL: Gemma-2-9B (eager) + Llama-3.1-8B (~2 min)
#        - Gemma-2-27B (keep=18/46 layers, ~22.3 GB FP16 on 2xT4, eager softcapping, r=24, max_len=384)
#        - Qwen2.5-14B (keep=28/48 layers, ~19.5 GB FP16 on 2xT4, distinct pretraining from Qwen3, r=24, max_len=384)
#
# Usage on Vast.ai 2xH200-NVL:
#   nohup bash scripts/launch_phase2_2xh200.sh > logs/phase2_master.log 2>&1 &
set -euo pipefail

mkdir -p logs outputs/oof outputs/checkpoints outputs/features

echo "=== Installing dependencies ==="
python -m pip install -q --upgrade pandas transformers accelerate peft sentencepiece protobuf rich pyarrow scikit-learn scipy safetensors kaggle six hf_transfer lightgbm joblib
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME="${HF_HOME:-$(pwd)/.hf_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ATTN="sdpa"
DATA="data/processed/ext_v5_hq.parquet"
test -f "$DATA" || { echo "ERROR: Missing $DATA"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "=== Launching Phase 2 on 2xH200-NVL (140GB) ==="

# GPU 0: Ref-NLL (Qwen3-14B + GLM-4-9B) -> Qwen3-32B (keep=22) -> Qwen3-14B Long-Context (max_len=768)
(
  export CUDA_VISIBLE_DEVICES=0
  echo "[GPU0] Extracting Reference Causal-LM NLL + FDG curvature (Qwen3-14B-Base & GLM-4-9B-0414) at $(date)"
  python -m src.extract_ref_nll --model Qwen/Qwen3-14B-Base --prefix ref_qwen14b --max-len 384 --batch-size 16 --attn-impl "$ATTN"
  python -m src.extract_ref_nll --model zai-org/GLM-4-9B-0414 --prefix ref_glm4 --max-len 384 --batch-size 16 --attn-impl "$ATTN"

  echo "[GPU0] Training Qwen3-32B v6 (keep=22, r=32, --no-grad-ckpt) at $(date)"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-32B --run-name qwen3_32b_v6 \
    --stage1-external "$DATA" --keep-layers 22 --pool-mode mean_no_bos \
    --max-len 384 --lora-r 32 --micro-bs 8 --grad-accum 4 \
    --epochs 2 --lr 8.0e-5 --weight-decay 0.04 --no-grad-ckpt --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-32B --run-name qwen3_32b_v6_s2 \
    --init-from-ckpt outputs/checkpoints/qwen3_32b_v6/stage1_best \
    --micro-bs 8 --grad-accum 4 --epochs 2 --lr 1.5e-5 --weight-decay 0.06 \
    --save-last-epoch --no-grad-ckpt --attn-impl "$ATTN"

  echo "[GPU0] Training Qwen3-14B-Base Long-Context v6 (keep=28, max_len=768, r=24) at $(date)"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-14B-Base --run-name qwen3_14b_lc768_v6 \
    --stage1-external "$DATA" --keep-layers 28 --pool-mode mean_no_bos \
    --max-len 768 --lora-r 24 --micro-bs 8 --grad-accum 4 \
    --epochs 2 --lr 1.0e-4 --weight-decay 0.04 --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-14B-Base --run-name qwen3_14b_lc768_v6_s2 \
    --init-from-ckpt outputs/checkpoints/qwen3_14b_lc768_v6/stage1_best \
    --micro-bs 8 --grad-accum 4 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --attn-impl "$ATTN"
  echo "[GPU0] PHASE 2 ALL DONE at $(date)"
) > logs/phase2_gpu0.log 2>&1 &
PID0=$!

# GPU 1: Ref-NLL (Gemma-2-9B + Llama-3.1-8B) -> Gemma-2-27B (keep=18, eager) -> Qwen2.5-14B (keep=28)
(
  export CUDA_VISIBLE_DEVICES=1
  echo "[GPU1] Extracting Reference Causal-LM NLL + FDG curvature (Gemma-2-9B & Llama-3.1-8B) at $(date)"
  python -m src.extract_ref_nll --model unsloth/gemma-2-9b --prefix ref_gemma2 --max-len 384 --batch-size 16 --attn-impl eager
  python -m src.extract_ref_nll --model unsloth/Meta-Llama-3.1-8B --prefix ref_llama31 --max-len 384 --batch-size 16 --attn-impl "$ATTN"

  echo "[GPU1] Training Gemma-2-27B v6 (keep=18, eager softcapping, r=24) at $(date)"
  python -m src.train_single_v4 \
    --model unsloth/gemma-2-27b --run-name gemma2_27b_v6 \
    --stage1-external "$DATA" --keep-layers 18 --pool-mode mean_no_bos \
    --max-len 384 --lora-r 24 --micro-bs 8 --grad-accum 4 \
    --epochs 2 --lr 8.0e-5 --weight-decay 0.04 --attn-impl eager
  python -m src.train_single_v4 \
    --model unsloth/gemma-2-27b --run-name gemma2_27b_v6_s2 \
    --init-from-ckpt outputs/checkpoints/gemma2_27b_v6/stage1_best \
    --micro-bs 8 --grad-accum 4 --epochs 2 --lr 1.5e-5 --weight-decay 0.06 \
    --save-last-epoch --attn-impl eager

  echo "[GPU1] Training Qwen2.5-14B v6 (keep=28, r=24, --no-grad-ckpt) at $(date)"
  python -m src.train_single_v4 \
    --model Qwen/Qwen2.5-14B --run-name qwen25_14b_v6 \
    --stage1-external "$DATA" --keep-layers 28 --pool-mode mean_no_bos \
    --max-len 384 --lora-r 24 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.0e-4 --weight-decay 0.04 --no-grad-ckpt --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model Qwen/Qwen2.5-14B --run-name qwen25_14b_v6_s2 \
    --init-from-ckpt outputs/checkpoints/qwen25_14b_v6/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --no-grad-ckpt --attn-impl "$ATTN"
  echo "[GPU1] PHASE 2 ALL DONE at $(date)"
) > logs/phase2_gpu1.log 2>&1 &
PID1=$!

echo "Started Phase 2 PIDs: GPU0=$PID0 GPU1=$PID1"
echo "Monitor live with:  tail -f logs/phase2_gpu*.log"
wait "$PID0" "$PID1"
echo "=== ALL PHASE 2 MODELS & REF-NLL FEATURES COMPLETED! ==="
ls -lh outputs/oof/*_v6_s2_logits.npy outputs/features/ref_*_train.parquet

if [ -f "$HOME/.kaggle/access_token" ] || [ -f "$HOME/.kaggle/kaggle.json" ] || [ -n "${KAGGLE_API_TOKEN:-}" ]; then
  echo "=== Uploading Phase 2 checkpoints + Ref-NLL features to yongleliu/name-that-llm-ckpts-v6 ==="
  python scripts/upload_ckpts_phase2.py
fi
