#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p outputs
rm -f outputs/colab_bundle_v4_single.zip
zip -r outputs/colab_bundle_v4_single.zip \
  src/ \
  data/raw/train.csv \
  data/raw/test.csv \
  data/raw/sample_submission.parquet \
  data/processed/folds.parquet \
  data/processed/label_map.csv \
  data/processed/ext_single_v4.parquet \
  -x "*/__pycache__/*" "*.pyc"

ls -lh outputs/colab_bundle_v4_single.zip
echo "Upload outputs/colab_bundle_v4_single.zip -> Google Drive: MyDrive/name-that-llm/colab_bundle_v4_single.zip"
