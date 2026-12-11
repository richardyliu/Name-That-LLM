# Name That LLM — Multi-Family LLM Authorship Attribution Engine

An end-to-end systems & ML engineering project exploring how accurately a single 40–270 word plain-text paragraph (stripped of markdown and prompt context) can be attributed across **18 frontier LLMs from 6 labs** (`anthropic`, `google`, `moonshot`, `openai`, `qwen`, `zai`) under strict offline **`2× Tesla T4`** memory and runtime constraints.

👉 **Full Technical Retrospective:** [`docs/building_ntl_technical_writeup.md`](docs/building_ntl_technical_writeup.md)

![System Evolution: From Clustered CV Collapse to Orthogonal Multi-Family + Likelihood Stack](docs/figures/fig1_evolution_staircase.png)

---

## Key Results (Strict Prompt-Grouped 5-Fold Nested CV, Zero Test Clustering)

| Stage | Full 5-Fold OOF BAcc | LogLoss | 20× Realistic `1–2/Prompt` Skewed Mean |
| :--- | :---: | :---: | :---: |
| `v1` Lossless TF-IDF + 190-feat Stylometry ([`src/baseline_stylo.py`](src/baseline_stylo.py)) | `0.40079` | — | — |
| `v3` 3-Family Prompt-Centered LoRA (raw heads; clustered blind eval crashed to `0.482`) | `0.56750` | — | — |
| `v4` Single `Qwen3-Embedding-8B` Pure Single-Passage (`0.578` blind eval) | `~0.618` (unbiased) | `0.9816` | `0.62407` |
| `v5` 4-Family Orthogonal (`Qwen3-Emb-8B` + `Gemma-2-9B` + `Qwen3-14B` + `GLM-4-9B`) | **`0.67165`** | `0.8602` | `0.65747` |
| **`v5` + 4-Family Ref-NLL Fast-DetectGPT Curvature + PB115 (`40%` cover) + Mild Sinkhorn** | **`0.72202`** | **`0.7625`** | **`0.71113`** |

- **Lab-Level Accuracy:** **`88.77%`** · **Within-Lab Sibling Accuracy:** **`81.34%`**
- **Verified Orthogonality:** In nested-CV L-BFGS-B stacking, Google's 256k-vocab **`gemma2_9b_v5_s2`** earns the **#1 ensemble weight (`0.2374`)** and our **132-feature 4-family closed-form Fast-DetectGPT curvature table (`Ref-NLL`)** earns **`0.0854`**.

---

## Repository Layout

- **`docs/`** — Full technical writeup ([`building_ntl_technical_writeup.md`](docs/building_ntl_technical_writeup.md)), figure generator ([`generate_charts.py`](docs/generate_charts.py)), and 4 publication figures (`docs/figures/`).
- **`src/`** — Complete modular Python codebase:
  - Data curation & validation: [`validation.py`](src/validation.py), [`features.py`](src/features.py), [`prepare_v5_hq.py`](src/prepare_v5_hq.py)
  - Pure single-passage 8-depth concat LoRA trainer: [`train_single_v4.py`](src/train_single_v4.py)
  - Generative likelihood engines: [`pb115_engine.py`](src/pb115_engine.py), [`extract_ref_nll.py`](src/extract_ref_nll.py)
  - Zero-clustering evaluator & Level-2 nested-CV stacker: [`eval_single_passage.py`](src/eval_single_passage.py), [`train_meta_stacker.py`](src/train_meta_stacker.py)
  - Archived `v1–v3` baselines & forensic controls: [`baseline_stylo.py`](src/baseline_stylo.py), [`train_llm_lora.py`](src/train_llm_lora.py), [`clustering.py`](src/clustering.py), [`set_transformer.py`](src/set_transformer.py)
- **`scripts/`** — Reproducible multi-GPU cloud launchers ([`launch_2xh200.sh`](scripts/launch_2xh200.sh), [`launch_4xh100.sh`](scripts/launch_4xh100.sh), [`launch_phase2_2xh200.sh`](scripts/launch_phase2_2xh200.sh)), bundling scripts, and artifact uploaders.
- **`notebooks/`** — Offline `2×T4` native-FP16 inference notebook ([`kaggle_submit_v4_single.ipynb`](notebooks/kaggle_submit_v4_single.ipynb)) and earlier iteration notebooks.
- **`data/`** — Reference passages (`data/raw/`), frozen 5-fold splits, 77-source fidelity audit ([`open_pool_v20_source_fidelity.csv`](data/processed/open_pool_v20_source_fidelity.csv)), lossless stylometry table, and CC0 PB115 token-aligned features (`data/external/pb115/`).
- **`outputs/`** — All `v1–v5` & PB115 OOF logits/probabilities (`outputs/oof/`), 4-family H200 Ref-NLL curvature tables (`outputs/features/`), serialized Level-2 stacker artifacts (`outputs/meta/`), and EDA diagnostics (`outputs/eda_report.md`).

---

## Quick Reproduction (Local CPU, < 2 Minutes)

All OOF predictions, PB115 features, and 4-family Ref-NLL curvature tables are checked into this repo, so you can reproduce the entire Level-2 nested-CV meta-stacker and every chart immediately on CPU:

```bash
# 1. Install exact pinned environment (using uv or pip)
uv sync
# or: pip install -e .

# 2. Reproduce PB115 5-fold OOF engine + full 0.72202 Level-2 nested-CV ablation
uv run python -m src.pb115_engine
uv run python -m src.train_meta_stacker

# 3. Regenerate all 4 figures in docs/figures/
uv run python docs/generate_charts.py
```

### Reproducing Full Multi-GPU `v5` LoRA Training (`2×H200 NVL` / `4×H100`)
Large external corpora (`ntl_open_pool.parquet` 156 MB, `ext_v5_hq.parquet` 75 MB) and multi-GB LoRA checkpoints are excluded from Git to keep the repo lightweight (~29 MB). To rebuild `ext_v5_hq.parquet` (`157,221` fidelity-gated rows) and retrain from scratch:

```bash
# 1. Download Open Pool v20 to data/external/open_pool/ntl_open_pool.parquet, then audit & curate:
uv run python -m src.prepare_v5_hq

# 2. Pack bundle and launch on 2xH200-NVL (140 GB) or 4xH100 (80 GB):
bash scripts/pack_h100_bundle_v5.sh
# On cloud GPU node:
nohup bash scripts/launch_2xh200.sh > logs/master.log 2>&1 &
```
