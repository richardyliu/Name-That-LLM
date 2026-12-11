#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p outputs
rm -f outputs/h100_bundle_v5.zip
zip -r outputs/h100_bundle_v5.zip \
  src/ \
  scripts/launch_4xh100.sh \
  scripts/launch_2xh200.sh \
  scripts/upload_ckpts_v5.py \
  data/raw/train.csv \
  data/raw/test.csv \
  data/raw/sample_submission.parquet \
  data/processed/folds.parquet \
  data/processed/label_map.csv \
  data/processed/ext_v5_hq.parquet \
  -x "*/__pycache__/*" "*.pyc"

ls -lh outputs/h100_bundle_v5.zip
echo "Ready! Copy outputs/h100_bundle_v5.zip onto your 4xH100 box and run: tmux new -s train 'bash scripts/launch_4xh100.sh'"
