#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RAW_DIR="$PROJECT_DIR/data/raw"
mkdir -p "$RAW_DIR"

# Auto-import kaggle.json from ~/Downloads if present and ~/.kaggle/kaggle.json missing
if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -f "$HOME/Downloads/kaggle.json" ]; then
  mkdir -p "$HOME/.kaggle"
  cp "$HOME/Downloads/kaggle.json" "$HOME/.kaggle/kaggle.json"
  chmod 600 "$HOME/.kaggle/kaggle.json"
  echo "Copied ~/Downloads/kaggle.json -> ~/.kaggle/kaggle.json"
fi

# If user already manually downloaded name-that-llm.zip to ~/Downloads, move & extract it
if [ -f "$HOME/Downloads/name-that-llm.zip" ] && [ ! -f "$RAW_DIR/name-that-llm.zip" ]; then
  mv "$HOME/Downloads/name-that-llm.zip" "$RAW_DIR/name-that-llm.zip"
  echo "Moved ~/Downloads/name-that-llm.zip -> $RAW_DIR/"
fi

# Otherwise download via Kaggle CLI
if [ ! -f "$RAW_DIR/name-that-llm.zip" ] && [ ! -f "$RAW_DIR/train.csv" ] && [ ! -f "$RAW_DIR/train.parquet" ]; then
  "$PROJECT_DIR/.venv/bin/kaggle" competitions download -c name-that-llm -p "$RAW_DIR"
fi

if [ -f "$RAW_DIR/name-that-llm.zip" ]; then
  unzip -o "$RAW_DIR/name-that-llm.zip" -d "$RAW_DIR"
fi

ls -lh "$RAW_DIR"
