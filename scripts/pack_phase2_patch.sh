#!/usr/bin/env bash
# Lightweight (<100 KB) Phase 2 code+scripts patch zip to drop straight onto your 2xH200 box!
# (Since ext_v5_hq.parquet and train/test data are ALREADY on the H200 box from Wave 1!)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p outputs
rm -f outputs/phase2_patch_v6.zip
zip -r outputs/phase2_patch_v6.zip \
  src/extract_ref_nll.py \
  src/pb115_engine.py \
  src/train_meta_stacker.py \
  src/eval_single_passage.py \
  scripts/launch_phase2_2xh200.sh \
  scripts/upload_ckpts_phase2.py \
  -x "*/__pycache__/*" "*.pyc"

ls -lh outputs/phase2_patch_v6.zip
echo "Phase 2 lightweight patch ready! Unzip directly inside /workspace/name-that-llm and run: nohup bash scripts/launch_phase2_2xh200.sh > logs/phase2_master.log 2>&1 &"
