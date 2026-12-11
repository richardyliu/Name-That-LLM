#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
mkdir -p outputs
rm -f outputs/colab_bundle_v4.zip
zip -r outputs/colab_bundle_v4.zip \
  src/ \
  data/raw/train.csv \
  data/raw/test.csv \
  data/raw/sample_submission.parquet \
  data/processed/folds.parquet \
  data/processed/label_map.csv \
  data/processed/ext_curated_v4.parquet \
  data/processed/ext_spec_glm_fable.parquet \
  data/processed/ext_spec_gemini_flash.parquet \
  -x "*/__pycache__/*" "*.pyc"

ls -lh outputs/colab_bundle_v4.zip
echo "Upload outputs/colab_bundle_v4.zip -> Google Drive: MyDrive/name-that-llm/colab_bundle_v4.zip"
