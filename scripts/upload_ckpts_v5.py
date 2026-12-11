"""Read-only Kaggle Dataset uploader for completed v5 pure single-passage checkpoints + OOFs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE = Path("/tmp/kaggle_ckpts_v5")
DATASET_ID = "yongleliu/name-that-llm-ckpts-v5"
RUNS = [
    "qwen3_14b_v5_s2",
    "gemma2_9b_v5_s2",
    "glm4_9b_v5_s2",
    "llama31_8b_v5_s2",
    "qwen3_emb_8b_v5_s2",
]


def main() -> None:
    shutil.rmtree(STAGE, ignore_errors=True)
    (STAGE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (STAGE / "oof").mkdir(parents=True, exist_ok=True)
    (STAGE / "data" / "processed").mkdir(parents=True, exist_ok=True)

    shutil.copytree(ROOT / "src", STAGE / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "data" / "processed" / "label_map.csv", STAGE / "data" / "processed" / "label_map.csv")
    shutil.copy2(ROOT / "data" / "processed" / "folds.parquet", STAGE / "data" / "processed" / "folds.parquet")

    staged = 0
    for r in RUNS:
        cdir = ROOT / "outputs" / "checkpoints" / r
        oof = ROOT / "outputs" / "oof" / f"{r}_logits.npy"
        if not cdir.exists() or not oof.exists():
            print(f"Skipping {r} (missing ckpt or oof)")
            continue
        for f in range(5):
            for rel in ["head.pt", "meta.json", "lora/adapter_model.safetensors", "lora/adapter_config.json"]:
                p = cdir / f"fold{f}" / rel
                assert p.exists(), f"Incomplete fold {f} in {r}: missing {p}"
        shutil.copytree(cdir, STAGE / "checkpoints" / r)
        shutil.copy2(oof, STAGE / "oof" / oof.name)
        print(f"Staged {r}: 5 folds + meta.json + OOF logits")
        staged += 1

    assert staged > 0, "No completed v5 runs found!"
    with open(STAGE / "dataset-metadata.json", "w") as f:
        json.dump(
            {"title": "Name That LLM Checkpoints v5", "id": DATASET_ID, "licenses": [{"name": "CC0-1.0"}]},
            f,
            indent=2,
        )

    # Create or update dataset cleanly
    res = subprocess.run(["kaggle", "datasets", "status", DATASET_ID], capture_output=True, text=True)
    if res.returncode == 0:
        cmd = ["kaggle", "datasets", "version", "-p", str(STAGE), "-m", f"Update {staged} v5 models", "--dir-mode", "zip"]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(STAGE), "--dir-mode", "zip"]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
