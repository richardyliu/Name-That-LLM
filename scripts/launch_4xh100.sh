#!/usr/bin/env bash
# One-command 4xH100-80GB Parallel v5 Training Launcher (~2.2-2.5 hours wall-clock, ~$20-25 total!)
# Trains 5 maximally orthogonal pure single-passage models on `ext_v5_hq.parquet` (high-fidelity Open Pool v20):
#   GPU 0: Qwen3-14B-Base (keep=28, r=32)        -> ~2.2h
#   GPU 1: Gemma-2-9B (Google 256k vocab, r=24)  -> ~1.5h
#   GPU 2: GLM-4-9B-0414 (Zhipu family, r=24)    -> ~1.5h
#   GPU 3: Llama-3.1-8B-Base (r=24) -> then Qwen3-Embedding-8B v5 (fixed real \n!) -> ~2.5h
#
# Usage on a fresh 4xH100-80GB Ubuntu box (RunPod / Vast.ai):
#   1. Unzip h100_bundle_v5.zip into /workspace/name-that-llm && cd /workspace/name-that-llm
#   2. Put your Kaggle token in ~/.kaggle/access_token (chmod 600)
#   3. Run:  tmux new -s train 'bash scripts/launch_4xh100.sh'
set -euo pipefail

mkdir -p logs outputs/oof outputs/checkpoints

echo "=== Installing dependencies (PyTorch already present on H100 image) ==="
python -m pip install -q --upgrade pandas transformers accelerate peft sentencepiece protobuf rich pyarrow scikit-learn scipy safetensors kaggle six hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME="${HF_HOME:-$(pwd)/.hf_cache}"
export TOKENIZERS_PARALLELISM=false

# Use sdpa (PyTorch native FlashAttention-2 kernel on H100, zero compile wait!)
ATTN="sdpa"
DATA="data/processed/ext_v5_hq.parquet"
test -f "$DATA" || { echo "ERROR: Missing $DATA"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "=== Launching 4 parallel H100-80GB training pipelines ==="

# GPU 0: Qwen3-14B-Base (keep=28 layers, r=32, mean_no_bos) — ~2.2h total
(
  export CUDA_VISIBLE_DEVICES=0
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-14B-Base --run-name qwen3_14b_v5 \
    --stage1-external "$DATA" --keep-layers 28 --pool-mode mean_no_bos \
    --max-len 384 --lora-r 32 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.0e-4 --weight-decay 0.04 --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model Qwen/Qwen3-14B-Base --run-name qwen3_14b_v5_s2 \
    --init-from-ckpt outputs/checkpoints/qwen3_14b_v5/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --attn-impl "$ATTN"
) > logs/gpu0_qwen3_14b.log 2>&1 &
PID0=$!

# GPU 1: Gemma-2-9B (Google 256k vocab — 100% orthogonal to 0.730 Qwen lineup!) — ~1.5h total
# NOTE: Gemma-2 requires --attn-impl eager for exact attn_logit_softcapping=50.0 parity with T4 inference!
(
  export CUDA_VISIBLE_DEVICES=1
  python -m src.train_single_v4 \
    --model unsloth/gemma-2-9b --run-name gemma2_9b_v5 \
    --stage1-external "$DATA" --pool-mode mean_no_bos \
    --max-len 384 --lora-r 24 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.2e-4 --weight-decay 0.04 --attn-impl eager
  python -m src.train_single_v4 \
    --model unsloth/gemma-2-9b --run-name gemma2_9b_v5_s2 \
    --init-from-ckpt outputs/checkpoints/gemma2_9b_v5/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --attn-impl eager
) > logs/gpu1_gemma2_9b.log 2>&1 &
PID1=$!

# GPU 2: GLM-4-9B-0414 (Zhipu family — 100% orthogonal to 0.730 Qwen lineup!) — ~1.5h total
(
  export CUDA_VISIBLE_DEVICES=2
  python -m src.train_single_v4 \
    --model zai-org/GLM-4-9B-0414 --run-name glm4_9b_v5 \
    --stage1-external "$DATA" --pool-mode mean_no_bos \
    --max-len 384 --lora-r 24 --micro-bs 16 --grad-accum 2 \
    --epochs 2 --lr 1.2e-4 --weight-decay 0.04 --attn-impl "$ATTN"
  python -m src.train_single_v4 \
    --model zai-org/GLM-4-9B-0414 --run-name glm4_9b_v5_s2 \
    --init-from-ckpt outputs/checkpoints/glm4_9b_v5/stage1_best \
    --micro-bs 16 --grad-accum 2 --epochs 2 --lr 2.0e-5 --weight-decay 0.06 \
    --save-last-epoch --attn-impl "$ATTN"
) > logs/gpu2_glm4_9b.log 2>&1 &
PID2=$!

# GPU 3: Llama-3.1-8B-Base (~1.2h) -> then Qwen3-Embedding-8B v5 with FIXED real \n (~1.3h) — ~2.5h total
(
  export CUDA_VISIBLE_DEVICES=3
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
) > logs/gpu3_llama_and_qwenemb.log 2>&1 &
PID3=$!

echo "Started PIDs: GPU0=$PID0 GPU1=$PID1 GPU2=$PID2 GPU3=$PID3"
echo "Monitor live with:  tail -f logs/gpu*.log"
wait "$PID0" "$PID1" "$PID2" "$PID3"
echo "=== ALL 5 v5 MODELS COMPLETED! ==="
ls -lh outputs/oof/*_v5_s2_logits.npy

if [ -f "$HOME/.kaggle/access_token" ] || [ -f "$HOME/.kaggle/kaggle.json" ] || [ -n "${KAGGLE_API_TOKEN:-}" ]; then
  echo "=== Uploading to private Kaggle Dataset yongleliu/name-that-llm-ckpts-v5 ==="
  python scripts/upload_ckpts_v5.py
else
  echo "NOTE: No ~/.kaggle/access_token or ~/.kaggle/kaggle.json found; skipping auto-upload."
  echo "      Your 5 models are saved in outputs/checkpoints/*_v5_s2 and outputs/oof/*_v5_s2_logits.npy."
fi
