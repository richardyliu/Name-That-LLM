# Attributing 18 Frontier LLMs from Plain Text: A Technical Retrospective on Stylometry, Multi-Family LoRA, and Token-Level Likelihoods

*How I built an end-to-end authorship attribution engine to identify which of 18 frontier LLMs (across 6 labs) wrote a single 40–270 word markdown-stripped paragraph—the distribution trap that caused a `0.800 → 0.482` blind-eval collapse, four subtle GPU/PEFT/FUSE systems bugs that broke `2×T4` inference, how source-fidelity data curation, orthogonal `2×H200` training, and closed-form Fast-DetectGPT likelihoods rebuilt the stack, and the honest gaps still separating it from the `0.82+` frontier.*

---

## 1. The Attribution Paradox: Why Dense Multi-Model Benchmarks Lie About the Real World

Can you look at a single 150-word paragraph of plain English—stripped of markdown, headings, bullet lists, and the original prompt—and identify whether it was written by `claude-opus-4-8` vs. `claude-opus-5`, `gpt-5.6-sol` vs. `gpt-5.6-terra`, or `gemini-3.7-flash` vs. `gemini-3.8-flash`?

On paper, attributing text across **18 frontier models from 6 labs** (`anthropic`, `google`, `moonshot`, `openai`, `qwen`, `zai`) under **Balanced Accuracy** looks like a clean multi-class NLP task. In practice, this project taught me a hard lesson about how benchmark geometry can silently deceive you:

1. **The labeled reference set is a dense 18-per-prompt grid (`150 prompts × 18 models = 2,699 passages`).** Every model answers almost every prompt. If you apply in-batch prompt centering (`h_i - mean_prompt(h)`), leave-one-out cluster centering, or per-prompt Sinkhorn/Hungarian matching (`18` distinct models per prompt), you subtract away topic variance and turn 18-way authorship attribution into a clean within-prompt comparative ranking problem. Under prompt-grouped 5-fold cross-validation, this looks extraordinary: single-model OOF leaps from `0.55 → 0.67`, and a 3-model ensemble with transductive cluster post-processing hits **`0.7295–0.800` CV**.
2. **Real-world blind text almost never arrives in 18-per-prompt bundles.** On the blind evaluation set, most prompts appear **only `1–2` times**, and class frequencies are uneven and non-stationary. The moment a prompt-centered model wrapped in embedding clustering meets sparse `1–2`-per-prompt text, cosine clustering merges unrelated topics into artificial groups, centering subtracts the wrong topic mean, and per-cluster Sinkhorn actively pushes correct predictions into wrong classes. My `0.7295–0.800` CV `v3` stack collapsed to **`0.482`** on blind evaluation.

At the same time, deploying multi-backbone LLM attribution on a strict offline **`2× NVIDIA Tesla T4` (`sm_75`, 15 GiB VRAM each, no native BF16 Tensor Cores)** runtime budget surfaced a string of brutal low-level systems traps: PyTorch's silent Turing BF16 software emulation (`15×` slowdown), GCS-FUSE `mmap` deadlocks under `transformers 5.x`, `PeftModel` accelerate-hook VRAM leaks, and a one-character bash escape bug that quietly degraded an 8B embedding backbone.

This writeup documents the full technical arc across five iterations (`v1` → `v5` + `Phase 2`): what broke, how each failure was diagnosed from first principles, and how combining **pure single-passage orthogonal backbones**, **domain-fidelity data curation**, and **token-level generative likelihoods** rebuilt the system from the ground up.

### The 30-Second Summary (TL;DR)

- **The trap:** Early versions (`v1–v3`) scored `0.73–0.80` on dense local CV by exploiting same-prompt comparison, then fell to `0.482` on sparse blind evaluation—while hidden Tesla T4 BF16 emulation caused multi-model inference to time out past 9 hours.
- **The rebuild:** I ripped out every form of test-time clustering, fixed four T4/PEFT/FUSE systems bugs (cutting 3-model 5-fold runtime from `>14h` to `4h 15m`), built a leak-free 77-source domain-fidelity auditor to filter out `23,252` noisy community rows (`8.9%`), trained four genuinely orthogonal backbone families (`Qwen3-14B`, `Qwen3-Embedding-8B`, `Gemma-2-9B`, `GLM-4-9B`) with an 8-depth concatenated LayerNorm head on `2× H200 NVL (140 GB)`, and layered on **PB115 (`GLM-5.3` + `GLM-5.3-Flash`) token-level likelihoods** plus a **4-family closed-form Fast-DetectGPT curvature extractor**.
- **Measured progress:** Unbiased single-model 5-fold OOF climbed from `0.567` (`v3` raw) → `0.618` (`v4`, `0.578` blind eval) → **`0.6487` (`Qwen3-Embedding-8B v5`), `0.6457` (`Gemma-2-9B v5`), `0.6413` (`Qwen3-14B v5`), and `0.6142` (`GLM-4-9B v5`)**; combining all four orthogonal families reaches **`0.6717`** pure single-passage OOF (`LogLoss 0.8602`), and layering **4-family Ref-NLL curvature + 40%-coverage PB115 likelihoods** pushes strict nested-CV OOF to **`0.72202`** (`LogLoss 0.7625`, `Lab Accuracy 0.8877`, `Within-Lab Accuracy 0.8134`, `1–2/prompt` skewed mean **`0.7111`**).

| Technical Milestone | Verified Measured Result | Raw Evidence / Module |
| :--- | :--- | :--- |
| **Controlled proof of the clustering trap** | Reference `0.730` stack vs. adding prompt-group soft rebalance: **`0.730 → 0.714` (`-0.016`)**; clustered `v3`: `0.7295` CV → **`0.482`** blind eval | Controlled blind A/B test; realistic `1–2/prompt` simulator ([`eval_single_passage.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/eval_single_passage.py)) |
| **Tesla T4 inference hardening (`>14h → 4h 15m`)** | Capability-gated native FP16 (`cap[0] >= 8`) + `merge_adapter()` + `disable_mmap` + zero-VRAM hooks: **`7.3×` batch speedup** (`19.8s → 2.72s/batch` on 14B), **`0.01 GiB`** post-model VRAM, `0.00e+00` hook parity | Verified on offline `2×T4` runtime and local parity tests ([`kaggle_submit_v4_single.ipynb`](https://github.com/richardyliu/Name-That-LLM/blob/main/notebooks/kaggle_submit_v4_single.ipynb)) |
| **First pure single-passage breakthrough (`v4`)** | Single 8B model (`qwen3_emb_8b_v4_s2`, zero clustering, `50 min` on `2×T4`): **`0.578`** blind eval — **`+0.096` above 3-model clustered `v3` (`0.482`)** | Colab A100 5-fold (`0.63422` max-ep / `~0.618` unbiased OOF) ([`qwen3_emb_8b_v4_s2_logits.npy`](https://github.com/richardyliu/Name-That-LLM/blob/main/outputs/oof/qwen3_emb_8b_v4_s2_logits.npy)) |
| **77-source domain-fidelity data curation (`v5`)** | Train-only TF-IDF + 190-feat stylometry auditor scored `260,087` clean rows (`66` sources, `560` slices), dropped **`23,252` noisy rows (`8.9%`)** (worst slice `0.224`), built **`157,221` HQ rows** (`4,059–10,000`/class) | [`prepare_v5_hq.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/prepare_v5_hq.py), [`open_pool_v20_source_fidelity.csv`](https://github.com/richardyliu/Name-That-LLM/blob/main/data/processed/open_pool_v20_source_fidelity.csv), `data/processed/ext_v5_hq.parquet` (rebuilt via [`prepare_v5_hq.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/prepare_v5_hq.py)) |
| **Orthogonal `v5` models on `2×H200 NVL`** | Unbiased (`--save-last-epoch`) 5-fold OOF: **`qwen3_emb_8b_v5_s2` = `0.64867`**, **`gemma2_9b_v5_s2` = `0.64571`**, **`qwen3_14b_v5_s2` = `0.64127`**, **`glm4_9b_v5_s2` = `0.61423`**; 4-family pure blend = **`0.67165`** (`LogLoss 0.8602`) | `2×H200 NVL (140 GB)` at `\$7.343/hr`, `98–100%` GPU-Util, `--no-grad-ckpt`, Gemma-2 `eager` parity ([`launch_2xh200.sh`](https://github.com/richardyliu/Name-That-LLM/blob/main/scripts/launch_2xh200.sh)) |
| **Full Level-2 stack (+ 4-Ref-NLL + PB115)** | Strict nested 5-fold OOF: **`0.72202`** (`LogLoss 0.7625`, **`+0.0504`** from PB115 at `40%` cover); `1–2/prompt` skewed mean: **`0.71113`**; `Lab Acc 0.8877` · `Within-Lab 0.8134` | [`pb115_engine.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/pb115_engine.py), [`train_meta_stacker.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_meta_stacker.py), [`meta_stacker_v2.joblib`](https://github.com/richardyliu/Name-That-LLM/blob/main/outputs/meta/meta_stacker_v2.joblib) |
| **4-Family Ref-NLL + Fast-DetectGPT curvature** | Exact closed-form `24`-feature generative tables extracted for all `2,699` reference passages across `Qwen3-14B`, `Gemma-2-9B`, `GLM-4-9B`, `Llama-3.1-8B` in **275 seconds total** on 1×H200 (`55–86s`/model) | [`extract_ref_nll.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/extract_ref_nll.py) → `ref_{qwen14b,gemma2,glm4,llama31}_train.parquet` |

![System Evolution: From Clustered CV Collapse to Orthogonal Multi-Family + Likelihood Stack](figures/fig1_evolution_staircase.png)

*From Section 2 onward, this post walks through the architecture, engineering invariants, real failure autopsies, data-fidelity math, GPU cost economics, token-level likelihood engines, and an honest critique of what remains.*

---

## 2. Architecture at a Glance: Three Orthogonal Attribution Pillars

Every frontier LLM leaves three mathematically distinct signatures on a short plain-text passage:

1. **Pillar 1 — Multi-Depth Discriminative Representation (`src/train_single_v4.py`)**: Shallow transformer blocks (`8–25%` depth) capture punctuation micro-habits, function-word cadence, and tokenizer artifacts; middle blocks (`35–67%`) capture syntactic rhythm and clause transitions; deep blocks (`83–100%`) capture discourse framing and hedging priors. Concatenating `8` independently LayerNorm'd depths across **orthogonal model families** (`Qwen3`, `Gemma-2 256k`, `GLM-4`, `Llama-3.1`) allows a single linear head to weight every feature at every depth directly.
2. **Pillar 2 — Token-Level Generative Likelihood & Analytical Curvature (`src/pb115_engine.py` + `src/extract_ref_nll.py`)**: A discriminative LoRA asks *"does this passage look like model $m$?"*; a generative likelihood engine asks *"how probable is every next token under model $m$, and how tightly does the chosen token hug $m$'s distribution peak?"* Combining exact `GLM-5.3` / `GLM-5.3-Flash` token-aligned features (`PB115`) with closed-form Fast-DetectGPT curvature across four open-weight reference Causal LMs unlocks signal that supervised fine-tuning on `2,699` passages cannot learn on its own.
3. **Pillar 3 — Lossless Stylometry & Prior-Preserving Calibration (`src/features.py` + `src/train_meta_stacker.py`)**: `190` case- and punctuation-preserving stylometric features fused with nested-CV temperature calibration and mild global prior-preserving Sinkhorn (`blend_w=0.25, target_mix=0.35`)—with **zero test-time prompt clustering**.

```mermaid
flowchart LR
    OP["Open External Pool (348k rows, 77 sources)"] --> FA["Train-Only Fidelity Audit (src/prepare_v5_hq.py)"]
    FA -->|"157,221 HQ rows (-8.9% noise)"| S1["Stage 1: 8-Depth Concat LoRA Pre-Finetuning (2xH200 NVL)"]
    TR["Reference Set (2,699 rows, 150 prompts)"] --> S2["Stage 2: 5-Fold Unbiased Calibration (--save-last-epoch)"]
    S1 --> S2
    S2 --> R1["Qwen3-14B / Qwen3-Emb-8B / Gemma-2-9B / GLM-4-9B"]

    TR --> PB["PB115 Engine (GLM-5.3 + Flash, 115 feats, 40% cover)"]
    TR --> RN["4-Family Ref-NLL + Closed-Form FDG Curvature (96+ feats)"]
    TR --> ST["Lossless Stylometry (190 feats + char/word TF-IDF)"]

    R1 --> L2["Level-2 Prompt-Grouped Nested-CV Meta-Stacker"]
    PB --> L2
    RN --> L2
    ST --> L2
    L2 --> SK["Mild Global Prior-Preserving Sinkhorn (Zero Clustering)"]
    SK --> OUT["Offline 2xT4 Native FP16 Inference Pipeline"]
```

### System Module Map

| Module / Script | Responsibility |
| :--- | :--- |
| [`src/validation.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/validation.py) | Frozen 5-fold prompt-grouped splits (`folds.parquet`), `label_map.csv`, per-lab / per-length / confusion diagnostics |
| [`src/features.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/features.py) | `190` lossless stylometry features (whitespace, Unicode quotes/dashes, contractions, lexical bursts, sentence cadence) |
| [`src/baseline_stylo.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/baseline_stylo.py) | Track 1 lossless char/word TF-IDF + stylometry LR/SVC/LGBM baseline (`0.4008` pure single-passage OOF) |
| [`src/prepare_v5_hq.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/prepare_v5_hq.py) | Leak-free train-only 77-source domain-fidelity auditor → `ext_v5_hq.parquet` (`157,221` balanced rows) |
| [`src/train_single_v4.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_single_v4.py) | Pure single-passage `MultiDepthConcatLoRAClassifier` (Stage 1 + unbiased Stage 2, `--keep-layers`, `meta.json`) |
| [`src/pb115_engine.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/pb115_engine.py) | PB115 `115`-feature 18-class + 3-class `[Other/GLM-5.3/Flash]` OOF engine & coverage-gated hybrid calibration |
| [`src/extract_ref_nll.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/extract_ref_nll.py) | Single-pass multi-family Causal-LM token NLL, entropy, top-k hit rate & exact closed-form Fast-DetectGPT curvature |
| [`src/eval_single_passage.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/eval_single_passage.py) | Zero-clustering single-passage evaluator + 20 realistic `1–2/prompt` Dirichlet-skewed test-layout simulations |
| [`src/train_meta_stacker.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_meta_stacker.py) | Strict 5-fold nested-CV Level-2 stacker (Readers + Ref-NLL + PB115 + Sibling Residual + Mild Global Sinkhorn) |
| [`src/train_llm_lora.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_llm_lora.py) / [`clustering.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/clustering.py) / [`set_transformer.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/set_transformer.py) | Archived `v1–v3` prompt-centered / clustered pipeline kept for forensic comparison and raw-head ablations |
| [`scripts/launch_2xh200.sh`](https://github.com/richardyliu/Name-That-LLM/blob/main/scripts/launch_2xh200.sh) / [`launch_4xh100.sh`](https://github.com/richardyliu/Name-That-LLM/blob/main/scripts/launch_4xh100.sh) / [`launch_phase2_2xh200.sh`](https://github.com/richardyliu/Name-That-LLM/blob/main/scripts/launch_phase2_2xh200.sh) | Reproducible multi-GPU cloud training launchers (`HF_HOME` safe, `--no-grad-ckpt`, Gemma-2 `eager` parity) |
| [`notebooks/kaggle_submit_v4_single.ipynb`](https://github.com/richardyliu/Name-That-LLM/blob/main/notebooks/kaggle_submit_v4_single.ipynb) | Offline `2×T4` production inference notebook (native FP16, `merge_adapter()`, zero-VRAM hooks, GCS-FUSE safe) |

### Eight Hard Engineering Invariants

After the `v3` blind-eval collapse exposed how easily dense local CV can lie, I froze **8 non-negotiable invariants** across every experiment going forward:

1. **Strict Prompt-Grouped 5-Fold Splits:** All 18 passages from a given `prompt_id` live in the exact same fold (`folds.parquet`). Zero prompt overlap across train and validation at any layer (Stage 1, Stage 2, PB115, Ref-NLL, or Meta-Stacker).
2. **Zero Test-Time Prompt Clustering:** No BGE clustering, no in-batch or leave-one-out prompt centering, no per-cluster Hungarian/Sinkhorn, and no cluster-based pseudo-labeling anywhere in training or inference.
3. **Zero Stage-2 Epoch-Selection Bias:** Stage 2 saves a fixed final epoch (`--save-last-epoch`) rather than taking `max(val_bacc)` over 4 epochs (which inflated `v4` OOF by `+0.015` on `540`-row validation folds).
4. **Sparse Skewed-Layout Validation:** Every post-processing step must improve **both** full 5-fold single-passage OOF **and** the mean of 20 realistic `1–2 passages/prompt` Dirichlet-skewed simulations (`eval_single_passage.py`).
5. **Self-Describing Checkpoints (`meta.json`):** Every saved fold writes `{model, keep_layers, tap_layers, pool_mode, instruct_prefix, append_eos, max_len}` alongside `lora/` + `head.pt`; inference reads `meta.json` verbatim so train/test preprocessing drift is structurally impossible.
6. **Hardware-Exact Precision & Attention Parity:** Gate BF16 strictly on `torch.cuda.get_device_capability(0)[0] >= 8` (forcing native `float16` Tensor Cores on Turing `sm_75`), and force `--attn-impl eager` on `Gemma-2` so `attn_logit_softcapping=50.0` matches bit-for-bit between H200 training and T4 inference.
7. **Source-Level-Only External Curation:** External data gating scores at the `(source_dataset, model)` slice level using a train-only classifier—never filtering individual rows by predicted confidence (which would throw away genuinely hard examples from clean sources).
8. **Stress-Verified `2×T4` Memory & Runtime Envelopes:** Every inference build runs a real `(batch_size, max_len)` forward stress test, asserts `torch.isfinite`, estimates full 5-fold wall-clock latency, and verifies post-model VRAM drops back to `< 0.05 GiB`.

---

## 3. War Story #1: The `0.800 CV → 0.482` Blind-Eval Collapse (`v1–v3` Autopsy)

The first three iterations (`v1` lossless TF-IDF/stylometry, `v2` frozen multi-layer LLM probes + Set Transformer, `v3` 3-family prompt-centered LoRA) traced a textbook-looking upward curve on local prompt-grouped 5-fold CV:

| Iteration | Architecture / Method | Dense Prompt-Clustered CV | Pure Single-Passage OOF | Blind Sparse Evaluation |
| :--- | :--- | :---: | :---: | :---: |
| `v1` Track 1 | Lossless char/word TF-IDF + 190-feat stylometry | — | `0.40079` | — |
| `v2` Probes | Frozen multi-layer `Qwen3-4B / Gemma2-2B / GLM4-9B / Llama3.2-3B` | `0.59015` (Set L2) | `0.33336` (raw) | — |
| `v3` LoRA (`s2`) | `Qwen3-14B` (`--in-batch-center`) | `0.67093` | `0.54975` (raw head) | — |
| `v3` LoRA (`s2`) | `Gemma-2-9B` (`--in-batch-center`) | `0.66648` | `0.54123` (raw head) | — |
| `v3` LoRA (`s2`) | `GLM-4-9B-0414` (`--in-batch-center`) | `0.64867` | `0.52382` (raw head) | — |
| `v3` Ensemble | 3-Family Convex + 2-Round Transductive Cluster Sinkhorn | **`0.72945` (`~0.800` oracle clusters)** | `0.5675` (raw heads) | **`0.482`** |
| **Control A/B** | Reference `0.730` stack vs. + Prompt-Group Soft Rebalance | — | — | **`0.730 → 0.714` (`-0.016`)** |

When the `v3` ensemble scored **`0.482`** on blind evaluation—a **`-0.318`** cliff from clustered CV—the first hypothesis was a corrupted adapter upload or broken inference hook. A key-by-key audit ruled that out immediately (`480` LoRA tensors + `37` head tensors intact, `0.00e+00` forward parity). The real failure was purely **geometric mismatch**:

1. **Gradient starvation on the raw single-passage head:** `v3`'s `--in-batch-center` loss directed ~75% of gradient updates into `centered_cls_head` (which relied on subtracting an exact 18-model prompt mean). That left the standalone `raw_logits` heads of three 9B–14B models stuck at `0.524–0.550` (`0.5675` blended).
2. **Cluster poisoning on sparse text (`0.5675 → 0.482`):** Because blind passages arrive at only `~1–2` per prompt, BGE cosine clustering merged unrelated prompts into synthetic clusters, subtracted invalid centroids, and let per-cluster Sinkhorn + 2-round transductive pseudo-labeling amplify errors by `-0.085`.
3. **Controlled proof:** Bolting even a mild prompt-group soft rebalance (`lam=0.5, thr=0.90`) onto a strong `0.730` reference baseline immediately degraded blind accuracy from **`0.730 → 0.714`** (`-0.016`). That single controlled experiment ended the prompt-clustering branch permanently.

---

## 4. War Story #2: Four Low-Level Systems Bugs Inside Offline `2×T4` Inference

Getting 5-fold ensembles of 8B–14B causal LMs to run reliably inside an offline `2× Tesla T4` (`15 GiB × 2`, `9h` wall-clock cap) exposed four subtle systems failures that never appear on a local laptop or A100/H200:

### Bug 1 — PyTorch's Silent 15× Tesla T4 BF16 Software Emulation
In PyTorch 2.x, `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True` and returns **`True` on Turing Tesla T4 (`sm_75`)**, even though Turing lacks hardware BF16 Tensor Cores. Running `Qwen3-14B` in emulated `bfloat16` crawled at **`19.8s/batch`**, pushing a 3-model 5-fold run past `14 hours` and causing two consecutive 9-hour timeouts.

**Fix:** Gate precision strictly on CUDA compute capability (`sm_80+` = Ampere/Hopper), forcing native `torch.float16` Tensor Cores on T4, and call `peft_base.merge_adapter()` / `unmerge_adapter()` around each fold (`0.00e+00` numerical diff, `+25–30%` free speedup):

```python
# notebooks/kaggle_submit_v4_single.ipynb
has_native_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
dtype = torch.bfloat16 if has_native_bf16 else torch.float16
```

**Measured speedup:** `Qwen3-14B` batch latency dropped **`7.3×`** (`19.8s → 2.72s/batch`), slashing full 3-model 5-fold wall time from `>14h` to **`4h 15m`**.

### Bug 2 — The 40-Minute GCS-FUSE `mmap` Deadlock
Base weights mounted over GCS-FUSE (`/kaggle/input/datasets/...`, e.g., `glm-4-9b-0414`) deadlocked indefinitely (`40+` minutes at `0%` GPU) under `transformers 5.x`'s multi-threaded async `safetensors` `mmap()` loader.

**Fix:** Set `os.environ['HF_DEACTIVATE_ASYNC_LOAD'] = '1'` and pass `disable_mmap=('datasets' in str(base_path))` into `AutoModel.from_pretrained()`. Model load time dropped from infinite hang to **`196 seconds`**.

### Bug 3 — `PeftModel` CPU Re-Dispatch & `12.64 GiB` Cross-Model VRAM Leak
With `max_memory={0: '13.2GiB', 1: '13.2GiB'}`, `Qwen3-14B` spilled 1–2 layers to CPU, causing `PeftModel.from_pretrained` to strip accelerate hooks and re-dispatch `embed_tokens` onto CPU after `in_dev` was cached. Between models, lingering local references (`decoder_layers`, `live_base`, `emb_mod`) leaked `12.64 GiB` into OOM on Model 2—while calling `remove_hook_from_module(peft_base, recurse=True)` crashed with `AttributeError: 'PeftModel' object has no attribute '_hf_hook'` because `PeftModel.__getattr__` delegates `hasattr` to `base` while `delattr` fails on `PeftModel`.

**Fix:** Dispatch cleanly with `device_map='balanced'` and `{0: '13.7GiB', 1: '13.9GiB'}` (zero CPU offload), resolve `in_dev` *after* wrapping with `PeftModel`, tap intermediate layers directly onto CPU via zero-VRAM forward hooks (`output_hidden_states=False`), and tear down strictly via `remove_hook_from_module(base, recurse=True)` + explicit `del` + `gc.collect()` + `torch.cuda.ipc_collect()`. Post-model VRAM drops cleanly to **`0.01 GiB` per T4**.

### Bug 4 — The Literal `\\n` Bash Escape Bug in `Qwen3-Embedding-8B`
In `v4`, passing `--instruct-prefix "Instruct: ...\nQuery: "` through a shell command serialized a literal two-character `\\n` into `meta.json` instead of a real newline `\n`, silently breaking the instruction boundary that `Qwen3-Embedding-8B` was pretrained on. Decoding `args.instruct_prefix = args.instruct_prefix.replace("\\n", "\n")` in [`src/train_single_v4.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_single_v4.py#L254) (verified by an offline unit test) directly fueled `Qwen3-Embedding-8B`'s **`+0.031` unbiased OOF jump** (`~0.618 → 0.64867`) in `v5`.

---

## 5. Pure Single-Passage Architecture (`v4`): Multi-Depth Concatenation & First Proof

With the clustering trap eliminated and the `2×T4` runtime hardened, [`src/train_single_v4.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_single_v4.py) rebuilt the discriminative backbone from scratch:

1. **8-Depth Concatenated LayerNorm Head (`MultiDepthConcatLoRAClassifier`):** Rather than collapsing shallow and deep transformer layers into a single scalar weighted sum, the head taps `8` fractional depths (`[0.08, 0.17, 0.25, 0.35, 0.50, 0.67, 0.83, 1.00]`), pools each layer in FP32, applies a dedicated `nn.LayerNorm(H)` per depth, concatenates them into `(B, H × 8)` (`28,672–40,960` dims), and classifies via `5×` Multi-Sample Dropout (`0.10..0.30`) with a `0.10`-weighted auxiliary 6-lab loss.
2. **Backbone-Matched Pooling:**
   - `mean_no_bos` for base causal LMs (`Qwen3-14B-Base`, `Gemma-2-9B`, `GLM-4-9B-0414`, `Llama-3.1-8B`), masking token `0` (the causal-LM attention sink) before averaging.
   - `last_token` + `--append-eos` + real-`\n` `--instruct-prefix` with L2 normalization on the final depth for `Qwen3-Embedding-8B`.
3. **Strategic Layer Truncation (`--keep-layers`):** Truncating `Qwen3-14B-Base` from `40 → 28` layers removes `30%` of training compute and `7.5 GiB` of inference VRAM without hurting attribution quality, because stylistic fingerprints concentrate in early-through-upper-middle blocks.
4. **First Pure Single-Passage Proof (`v4`):** Just **one** 8B model (`qwen3_emb_8b_v4_s2`) trained on Colab A100 over `100k` external passages scored **`0.63422` OOF (`~0.618` unbiased)** and **`0.578`** on blind evaluation in `50 minutes`—a **`+0.096` leap** over the entire 3-model clustered `v3` ensemble (`0.482`)!

Decomposing the remaining `-0.040` unbiased OOF→blind gap immediately identified the three highest-leverage upgrades for `v5`:
1. Fix the literal `\\n` prompt escape bug.
2. Eliminate `+0.015` Stage-2 max-of-4-epochs validation selection bias via `--save-last-epoch`.
3. Audit and gate all `77` heterogeneous community sources inside the external training pool!

---

## 6. Data Curation (`v5`): 77-Source Domain-Fidelity Auditing (`ext_v5_hq.parquet`)

Community-collected LLM corpora (`348,023` passages across `77` sources in Open Pool v20) mix high-fidelity API captures with noisy slices generated under mismatched system prompts, disabled reasoning flags (`kimi-k3` `gen_reasoning=off`), altered temperatures, or aggressive post-processing. Training indiscriminately on noisy slices drags down blind generalization.

In [`src/prepare_v5_hq.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/prepare_v5_hq.py), I built a **strictly leak-free, train-only domain-fidelity auditor**:

1. Fit a lossless char `(2,5)` + word `(1,2)` TF-IDF + `190`-feature stylometry `LogisticRegression` exclusively on the `2,699` reference passages (5-fold prompt-grouped OOF BAcc = `0.3249`), recording each model's baseline recall $R_{\text{ref}}[m]$ and mean true-class probability $\bar{p}_{\text{ref}}[m]$.
2. Apply hard hygiene filters (no near-reference prompt overlap `max_cos_train < 0.60`, `36–275` words, zero `\n` or `**` markdown, drop `kimi-k3` `gen_reasoning=off`, deduplicate `(prompt_canon, model)` and exact text) → **`260,087` clean passages across `66` sources (`560` `(source, model)` slices)**.
3. Compute empirical-Bayes shrunk slice fidelity against the train-only oracle:
   $$\text{fidelity}(s, m) = 0.5 \cdot \frac{\text{recog\_rate}(s, m)}{R_{\text{ref}}[m]} + 0.5 \cdot \frac{\bar{p}_{\text{claimed}}(s, m)}{\bar{p}_{\text{ref}}[m]}$$
4. **Gate strictly at the `(source, model)` slice level** (`floor = 0.58`, relaxed to `0.46` for rarer classes `qwen3.8-max`, `gemini-3.7-flash`, `kimi-k3`)—never dropping individual rows by per-row confidence, so genuinely hard passages from clean sources remain intact.

The audit exposed stark quality variance across sources ([`open_pool_v20_source_fidelity.csv`](https://github.com/richardyliu/Name-That-LLM/blob/main/data/processed/open_pool_v20_source_fidelity.csv)):

| Slice Tier | Example External Sources | Rows | Weighted Fidelity | Min Slice Fidelity | Action |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Bottom (Noisy)** | `kilupy/ntl-18-model-corpus` | `3,359` | `0.598` | **`0.224`** | Dropped noisy slices |
| **Bottom (Noisy)** | `prvsiyan/prvsiyans-extended...` | `4,583` | `0.715` | **`0.302`** | Dropped noisy slices |
| **Bottom (Noisy)** | `trnhip/ntl-proxy-gen` | `1,359` | `0.721` | **`0.362`** | Dropped noisy slices |
| **Bottom (Noisy)** | `kilupy/ntl-claude-family...` | `14,148` | `0.597` | **`0.465`** | Dropped noisy slices |
| **Top (Golden)** | `kaanefekeles/ntl-claude-ap...` | `18,649` | **`0.901`** | `0.756` | Kept + upweighted |
| **Top (Golden)** | `elliotthankinson/ntl-exact...` | `7,537` | **`0.904`** | `0.442` | Clean slices kept |
| **Top (Golden)** | `kiffaz210/ntl-glm53-nebius...` | `3,512` | **`0.895`** | `0.839` | Kept + upweighted |
| **Top (Golden)** | `drjcfmd/ntl-generated-v2` | `20,072` | **`0.866`** | `0.491` | Clean slices kept |

**Outcome:** Pruned **`23,252` low-fidelity rows (`8.9%`)** and produced `data/processed/ext_v5_hq.parquet`: **`157,221` fidelity-weighted rows (`79.1 MB`)**, balanced across all 18 classes (`4,059` on rarest `qwen3.8-max`, `5,474–10,000` across the other 17 classes).

![77-Source Open Pool v20 Domain-Fidelity Audit](figures/fig2_source_fidelity_audit.png)

---

## 7. Scaling `v5` on `2× NVIDIA H200 NVL (140 GB)`: Orthogonal Families & Compute Economics

Most community attribution stacks cluster heavily around Qwen checkpoints (5 Qwen variants + 1 Llama-3.1, zero Google Gemma-2, zero Zhipu GLM-4). To maximize true representation diversity, Wave 1 paired four genuinely distinct tokenizer and pretraining families—all deployable in native FP16 on `2×T4`.

### Cloud GPU Selection, Scheduling, and Operational War Stories
- **Marketplace pricing & hardware choice:** Filtering out Vast.ai's `Secure Cloud Only` toggle while retaining `Verified Only` + `Reliability ≥ 99.15%` + `On-Demand` dropped `2× H200 NVL (140 GB)` pricing from **`\$11.717/hr` → `\$7.343/hr`** (`-37.3%`, `4,954 Mbps` download, `344 GB` RAM, `7.6 GB/s` NVMe, `220 GB` disk).
- **Why `140 GB` VRAM mattered in practice:** Disabling gradient checkpointing (`--no-grad-ckpt`) yielded a `~1.45×` wall-clock speedup, but `Gemma-2-9B (42L eager)` consumed **`105.8 GiB` VRAM**—which would have immediately OOM'd an 80 GiB H100. On `140 GB` H200 NVL, both GPUs stayed pinned at **`492–501 W / 500 W`**, **`98–100%` GPU-Util**, and `70–80°C`, pulling full 18–28 GB checkpoints in `21–65 seconds`.
- **Two architecture traps caught *before* spending GPU hours:**
  1. Checking `transformers.models.gemma2.modeling_gemma2` before launch confirmed `sdpa` warns on Gemma-2's `attn_logit_softcapping=50.0`, so `Gemma-2-9B` was pinned to `--attn-impl eager` for bit-exact parity with `2×T4` inference.
  2. Inspecting `Qwen3.5-9B`'s `config.json` before Phase 2 revealed it wraps text layers inside a multimodal `Qwen3_5ForConditionalGeneration` (`text_config` / `language_model`), saving an hour-2 H200 crash by keeping Phase 2 strictly on verified pure-text `AutoModel` backbones (`Qwen3-32B`, `Gemma-2-27B`, `Qwen2.5-14B`).
- **Disk hygiene & staging catch:** Pinning `export HF_HOME="$(pwd)/.hf_cache"` kept `~105 GB` of HuggingFace weights inside the `220 GB` workspace rather than overflowing the root container disk. At the very end of the session, an aborted background download of `Qwen3-32B` (`~65 GB`) triggered `[Errno 28] No space left on device` while staging the 20 LoRA folds into `/tmp`; clearing `.hf_cache` immediately freed `136 GB` while leaving every trained checkpoint untouched in `outputs/`.

### Two-Stage `v5` Training Recipe & Complete Calibration Table

Every `v5` backbone followed the same disciplined two-stage recipe in [`src/train_single_v4.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_single_v4.py):
- **Stage 1 (Shared External Pre-Finetuning):** `157,221` rows from `ext_v5_hq.parquet` × `2` full epochs (`314,442` row-passes, `9,826` optimizer steps at effective batch size `32`), inverse-class-frequency × `source_fidelity × match_weight` sample weighting, differential learning rates (`head_lr = 3 × lora_lr`), TF32 + BF16, and `eval_every = 1/3 epoch` zero-shot tracking on reference Fold 0.
- **Stage 2 (5-Fold Unbiased Reference Calibration):** Loaded directly from `stage1_best/lora` + `head.pt` + `meta.json` (auto-inheriting `keep_layers`, `tap_layers`, `pool_mode`, `instruct_prefix`, `append_eos`, `max_len`), fine-tuned for a fixed `2` epochs on each prompt-grouped fold with `--save-last-epoch` (eliminating validation-epoch cherry-picking).

| Model Family | Config & H200 Telemetry | Stage-1 Zero-Shot Fold0 (Ep 1 → Ep 2) | Stage-2 Unbiased 5-Fold OOF | Calibrated Temp `T` & LogLoss | Pure 4-Model `v5` Weight |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`qwen3_emb_8b_v5_s2`** (`Qwen3-Embedding-8B`) | `36L`, `last_token`, **fixed `\n`**, `max_len=448`, `r=24`, `32.2 rows/s`, `78.1 GiB` | `0.4763 → 0.63595` | **`0.64867`** | `T=0.938` · **`LL 0.9473`** | **`0.3680`** |
| **`gemma2_9b_v5_s2`** (`Gemma-2-9B`) | `42L`, **`eager` softcapping**, `256k` vocab, `max_len=384`, `r=24`, `24.1 rows/s`, `105.8 GiB` | `0.5360 → 0.61762` (`0.6246` 5f zero-shot!) | **`0.64571`** | `T=0.967` · `LL 0.9602` | **`0.2935`** |
| **`qwen3_14b_v5_s2`** (`Qwen3-14B-Base`) | `keep=28/40L`, `mean_no_bos`, `max_len=384`, `r=32`, `29.9 rows/s`, `77.9 GiB` | `0.5712 → 0.62861` (`0.6265` 5f zero-shot!) | **`0.64127`** | `T=0.944` · `LL 0.9719` | **`0.2426`** |
| **`glm4_9b_v5_s2`** (`GLM-4-9B-0414`) | `40L`, `mean_no_bos`, `max_len=384`, `r=24`, `28.9 rows/s`, `80.8 GiB` | **`0.58008`** (Ep 1 peak — highest Ep 1!) | **`0.61423`** | `T=0.873` · `LL 1.0477` | **`0.0960`** |
| **4-Family `v5` Pure Blend** | Native FP16 `2×T4` runtime `~3.8h` total (zero clustering) | — | **`0.67165`** | **`LL 0.8602`** (`-0.087` vs best solo!) | `1.0000` |

![H200 Stage-1 Learning Curves and Level-1 Nested-CV Orthogonal Ensemble Weights](figures/fig3_v5_training_and_weights.png)

### Four Live Engineering Decisions Made During the `v5` Run
1. **Resisting the temptation to cut Stage 1 to 1 epoch:** At minute 15, real `rows/s` telemetry (`29.9` on 14B, `24.1` on Gemma-2) showed that `157k × 2 epochs` took ~`3.1–3.8h` per model rather than the original `100k`-row estimate. Choosing to let Epoch 2 finish proved decisive: cosine LR decay alone lifted zero-shot Fold 0 by **`+0.0574` on `Qwen3-14B`** (`0.5712 → 0.6286`) and **`+0.0816` on `Gemma-2-9B`** (`0.5360 → 0.6176`).
2. **Mid-run Stage-2 learning-rate correction (`2.0e-5 → 1.5e-5`):** Watching `gemma2_9b_v5_s2` peak at Ep 01 (`0.64815 / 0.65000`, loss `1.27`) and dip `-0.006` at Ep 02 (`loss 0.82`) exposed mild Epoch-2 overfitting on `2,160` reference rows. Lowering Stage-2 LR to `1.5e-5` on `glm4_9b_v5_s2` produced a **monotonic `Ep1 → Ep2` gain on all 5 folds** (`0.621→0.638`, `0.598→0.609`, `0.624→0.633`, `0.596→0.604`, `0.580→0.587`) with zero overfitting.
3. **Zero-idle GPU piggybacking:** Because GPU 0 (`qwen3_14b + qwen3_emb_8b`) finished `~3.5 hours` ahead of GPU 1, we shipped a `20 KB` patch onto free GPU 0 the exact minute `qwen3_emb_8b_v5_s2` exited (`0.64867`) and extracted all four 24-feature Ref-NLL tables in `275 seconds` at zero incremental rental cost.
4. **Checkpoint-first budget discipline:** When the cloud instance paused at `6.6h` (`~\$50` spent), all three completed 5-fold models, all four Ref-NLL tables, and `glm4_9b_v5/stage1_best` (`0.58008`) survived on disk. Rather than burning another `\$24+` blindly on `Qwen3-32B` before validating our 4-family stack on blind text, we spent just `10 minutes` (`~\$1.30`) running `GLM-4-9B` Stage 2, verified the upload, and immediately destroyed the instance.

---

## 8. Phase 2: Generative Token Likelihoods (`PB115` + 4-Family Fast-DetectGPT Curvature)

Discriminative 8B–14B classifiers alone hit a structural ceiling around `0.69–0.73` blind accuracy: supervised fine-tuning on `2,699` labeled passages cannot recover the exact next-token probability geometry of open-weight target models. Phase 2 introduces **two orthogonal generative likelihood stages**:

### Pillar 2A — PB115 (`GLM-5.3` + `GLM-5.3-Flash`, [`src/pb115_engine.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/pb115_engine.py))
Using the `115` token-aligned generative features (`54` summary/diff + `61` paired head-32/tail-32/high-entropy/Fast-DetectGPT/rank-diff features computed from quantized `GLM-5.3` and `GLM-5.3-Flash` weights), we fit two strictly prompt-grouped 5-fold classifiers (`LogisticRegression + LightGBM` blend):
- An **18-class generative likelihood head** (`ll_18`, standalone OOF = `0.24378`)
- A **dedicated 3-class `[Other, glm-5.3, glm-5.3-flash]` marginal log-odds head** (`ll_m3`, 5-fold OOF BAcc = **`0.81082`**, ROC-AUC: **`glm-5.3 = 0.95210`**, **`glm-5.3-flash = 0.93071`**)

To stay fast on `2×T4`, we gate PB115 strictly to the **top `40%` of passages ranked by reader `P(glm-5.3) + P(glm-5.3-flash)`** (`max_cover=0.40`, ~35–40 min on `2×T4`). Evaluated strictly via nested 5-fold CV on top of our **full 4-family `v5` + 4-family Ref-NLL + Track 1** stack ([`src/train_meta_stacker.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_meta_stacker.py)):

| Pipeline Stage (Zero Test Clustering, Strict Nested 5-Fold CV) | Full 5-Fold OOF BAcc | LogLoss | 20× Realistic `1–2/Prompt` Skewed Mean | Std |
| :--- | :---: | :---: | :---: | :---: |
| 1. 4-Family Readers + 4-Family Ref-NLL + Track 1 | `0.67165` | `0.8495` | `0.65747` | `0.03374` |
| **2. + PB115 Hybrid (`40%` Coverage)** | **`0.72128` (`+0.04963`)** | **`0.7637`** | **`0.71113` (`+0.05366`)** | `0.03079` |
| 2b. + PB115 Hybrid (`100%` Coverage Upper Bound) | `0.72238` | `0.7682` | `0.70771` | `0.02935` |
| 3. + PB115 (`40%`) + Mild Global Sinkhorn (`0.25 / 0.35`) | `0.72128` | `0.7630` | `0.70830` | **`0.02910`** |
| **4. + PB115 + Mass-Preserving Stylo Sibling Residual + Mild Sinkhorn** | **`0.72202`** | **`0.7625`** | **`0.70992`** | `0.03010` |

Notably, **`40%` coverage matches `100%` coverage on full OOF (`0.7213` vs `0.7224`) and actually beats it on realistic `1–2/prompt` skewed evaluations (`0.7111` vs `0.7077`) and LogLoss (`0.7637` vs `0.7682`)** while cutting test-time compute by `60%`.

### Pillar 2B — Multi-Family Reference Causal-LM NLL & Closed-Form Fast-DetectGPT Curvature ([`src/extract_ref_nll.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/extract_ref_nll.py))
PB115 only measures likelihood under the Zhipu GLM family. To extend generative curvature across **all 6 labs**, [`src/extract_ref_nll.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/extract_ref_nll.py) extracts **24 exact generative statistics per open-weight Causal LM in a single forward pass**—computing analytical Fast-DetectGPT curvature directly from the full vocabulary softmax with zero perturbation sampling:

```python
# src/extract_ref_nll.py — exact closed-form analytical Fast-DetectGPT curvature in 1 forward pass
logp = F.log_softmax(sl, dim=-1)                # (L-1, V)
p = logp.exp()
tok_lp = logp.gather(1, tg.unsqueeze(1)).squeeze(1)
mu = (p * logp).sum(dim=-1)                     # E_p[log p] = -H(p)
var = (p * logp * logp).sum(dim=-1) - mu * mu   # Var_p[log p]
sig = torch.sqrt(var.clamp(min=1e-6))
fdg = (tok_lp.sum() - mu.sum()) / math.sqrt(float(np.square(sig).sum()) + 1e-6)
```

On 1×H200 NVL, scoring all `2,699` reference passages across **4 orthogonal open-weight Causal LMs** finished in **275 seconds total**:
- `ref_qwen14b_train.parquet` (`Qwen/Qwen3-14B-Base`): **`86.3 s`** (`(2699, 25)`)
- `ref_gemma2_train.parquet` (`unsloth/gemma-2-9b`, `eager`): **`65.1 s`** (`(2699, 25)`)
- `ref_glm4_train.parquet` (`zai-org/GLM-4-9B-0414`): **`68.9 s`** (`(2699, 25)`)
- `ref_llama31_train.parquet` (`unsloth/Meta-Llama-3.1-8B`): **`55.1 s`** (`(2699, 25)`)

Paired with cross-family deltas (`xdelta:{p1}-{p2}:{lp_mean, lp_q50, bpc, fdg, ent_mean, top1}`), [`src/train_meta_stacker.py`](https://github.com/richardyliu/Name-That-LLM/blob/main/src/train_meta_stacker.py) builds a `132`-feature generative table (`0.21152` standalone 18-class OOF) and feeds it into strict nested 5-fold L-BFGS-B convex optimization alongside our readers and lossless stylometry:

| Level-1 Component | Solo 5-Fold OOF | Nested-CV Weight | Why It Earns Weight |
| :--- | :---: | :---: | :--- |
| **`gemma2_9b_v5_s2`** | `0.64571` | **`0.2374`** | **#1 ensemble weight!** Google 256k tokenizer & pretraining errors are uniquely orthogonal to Qwen |
| **`qwen3_emb_8b_v5_s2`** | **`0.64867`** | **`0.2281`** | Strongest solo model (`last_token` + fixed `\n` + `max_len=448`) |
| **`qwen3_14b_v5_s2`** | `0.64127` | **`0.1931`** | High-capacity `28L` `r=32` `mean_no_bos` anchor |
| `qwen3_emb_8b_v4_s2` | `0.63422` | `0.1286` | Distinct `100k` data subset & checkpoint diversity |
| `track1_tfidf_stylo` | `0.40079` | `0.1023` | Exact surface punctuation/character n-grams orthogonal to dense BPE embeddings |
| **`ref_nll_multifamily` (132 feats)** | `0.21152` | **`0.0854`** | Pure generative log-prob & analytical Fast-DetectGPT curvature across 4 open-weight labs |
| **`glm4_9b_v5_s2`** | `0.61423` | `0.0252` | Independent Zhipu tokenizer/pretraining (Stage-1 Ep 1 peak) |

Layered on top of this calibrated Level-1 distribution, nested-CV PB115 calibration (`w18 = 0.5089, w3 = 0.1826` at `40%` cover) + stylometry sibling residual + mild global Sinkhorn pushes the full system to **`0.72202` OOF (`LogLoss 0.7625`)**.

---

## 9. Honest Engineering Critique: What Remains Between `~0.74` and the `0.82+` Frontier

The error analysis from the full `0.72202` `v5` + Ref-NLL + PB115 stack (`Lab Accuracy = 0.8877`, `Within-Lab Accuracy = 0.8134`, `<60w = 0.5535` vs. `120–200w = 0.8166` / `>200w = 0.8351`) makes it clear that **lab-level attribution is nearly solved (~89%)**, while **fine-grained within-lab sibling separation** defines the remaining gap between `~0.72–0.75` and `0.82+`:

![Per-Model Recall Across 18 Frontier LLMs and Accuracy by Passage Length](figures/fig4_per_model_recall_and_length.png)

### 1. Four Sibling Confusion Clusters Drive Most Remaining Errors
| Confused Pair | Bidirectional Errors (Full `0.7220` Stack OOF) | Root Cause & Planned Technical Fix |
| :--- | :---: | :--- |
| **`gemini-3.7-flash` ↔ `gemini-3.8-flash`** | **`91`** (`49 + 42`) | Adjacent Google checkpoints; `Gemma-2-27B` + deeper Google Ref-NLL + clean matched Gemini pairs |
| **`gpt-5.6-sol` ↔ `gpt-5.6-terra / luna`** | **`60+`** (`25 + 18 + 17`) | Tight OpenAI 5.6 sibling cluster (`gpt-5.6-terra` has only `5,474` HQ rows); targeted clean data + `32B` + `max_len=768` |
| **`claude-fable-5` ↔ `glm-5.3 / flash`** | **`58`** (`22 + 20 + 16`) | `claude-fable-5` remains the hardest class (`0.4631` recall, up from `0.4027`); needs targeted contrastive pairs |
| **`gpt-5.5` ↔ `kimi-k3`** | **`35`** (`19 + 16`) | Cross-lab stylistic overlap on concise prose (`kimi-k3` has `5,734` HQ rows) |

### 2. Data Ceiling on Public Corpora
Stacking additional LoRA backbones trained on the exact same `ext_v5_hq.parquet` hits diminishing marginal returns around `0.76–0.79`. Pushing past `0.81+` is primarily a **data-quality problem**: generating `10k–20k` ultra-clean, single-paragraph, markdown-free passages specifically for the 6–8 hardest sibling classes (`gemini-3.7/3.8-flash`, `gpt-5.6-sol/terra/luna`, `claude-fable-5`, `qwen3.8-max`, `kimi-k3`) delivers far higher accuracy per dollar than adding a seventh 8B backbone.

### 3. Context Truncation (`384` vs `768`), Larger Backbones (`27B/32B`), and Self-Distillation
Wave 1 trained three of four backbones at `max_len=384` for throughput, clipping closing sentences on longer passages where attribution accuracy exceeds `85%`. The next iteration ([`scripts/launch_phase2_2xh200.sh`](https://github.com/richardyliu/Name-That-LLM/blob/main/scripts/launch_phase2_2xh200.sh)) is already engineered to deploy inside the same `2×T4` native-FP16 memory envelope:
- **`Qwen3-32B` (`keep=22/64L`, `~23.3 GB` FP16 on `2×T4`, `max_len=512`)**
- **`Gemma-2-27B` (`keep=18/46L`, `eager`, `~22.3 GB` FP16 on `2×T4`)**
- **`Qwen3-14B-Base` Long-Context (`keep=28`, `max_len=768`)** + **soft-label self-distillation** from the full ensemble into a compact, highest-ROI runtime lineup (`< 8.5h` total on `2×T4`).

---

## 10. Appendix: Reproducibility & Environment

### Hardware & Measurement Setup
- **Local Workstation (Data Audit, Stylometry, PB115, Meta-Stacking, Unit Tests):** Apple Silicon Mac, Python 3.12 (`.venv`).
- **Cloud Training (`v5` & 4-Family Ref-NLL):** Verified On-Demand `2× NVIDIA H200 NVL (143,771 MiB VRAM each)`, AMD EPYC 7663 (`74.7` vCPU, `344 GB` RAM), `220 GB` NVMe (`\$7.343/hr`).
- **Offline Inference Target:** `2× NVIDIA Tesla T4 (15 GiB VRAM each, sm_75)`, `9-hour` wall-clock cap.

### Exact Reproduction Commands
```bash
git clone https://github.com/richardyliu/Name-That-LLM.git && cd Name-That-LLM

# 1. Audit all 77 external sources (train-only scorer) & build ext_v5_hq.parquet (157,221 rows)
uv run python -m src.prepare_v5_hq

# 2. Pack self-contained 66 MB training bundle & run 2xH200-NVL training (on cloud box)
bash scripts/pack_h100_bundle_v5.sh
# On 2xH200 box: nohup bash scripts/launch_2xh200.sh > logs/master.log 2>&1 &

# 3. Run PB115 5-fold OOF engine + Level-2 Nested-CV Meta-Stacker locally
uv run python -m src.pb115_engine
uv run python -m src.train_meta_stacker

# 4. Regenerate all 4 publication figures (docs/figures/fig1..fig4.png)
uv run python docs/generate_charts.py

# 5. Pack Phase 2 lightweight patch (4-Family Ref-NLL + Qwen3-32B + Gemma-2-27B + Long-Context 768)
bash scripts/pack_phase2_patch.sh
```
