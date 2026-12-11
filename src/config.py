from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "eda_plots"

COMPETITION_NAME = "name-that-llm"
N_FOLDS = 5
SEED = 42

LENGTH_BINS = [0, 60, 120, 200, 10_000]
LENGTH_LABELS = ["<60w", "60-120w", "120-200w", ">200w"]


def infer_lab(model_name: str) -> str:
    """Map a model name string to its developer lab family."""
    m = str(model_name).lower()
    if any(k in m for k in ("gpt", "openai", "o1", "o3", "o4")):
        return "openai"
    if any(k in m for k in ("claude", "anthropic")):
        return "anthropic"
    if any(k in m for k in ("gemini", "google", "gemma")):
        return "google"
    if any(k in m for k in ("glm", "zai", "zhipu")):
        return "zai"
    if any(k in m for k in ("kimi", "moonshot")):
        return "moonshot"
    if any(k in m for k in ("qwen", "alibaba")):
        return "qwen"
    if any(k in m for k in ("deepseek",)):
        return "deepseek"
    if any(k in m for k in ("llama", "meta")):
        return "meta"
    return "other"


def find_data_file(stem: str) -> Path:
    """Locate train/test file in data/raw supporting parquet or csv."""
    for ext in (".parquet", ".csv"):
        p = RAW_DATA_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    matches = sorted(RAW_DATA_DIR.glob(f"*{stem}*"))
    matches = [m for m in matches if m.suffix in (".parquet", ".csv")]
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Could not find '{stem}' (.parquet/.csv) in {RAW_DATA_DIR}. "
        "Run scripts/download_data.sh first."
    )


def detect_columns(df, is_train: bool = True) -> dict[str, str | None]:
    """Auto-detect standard column names for id, prompt_id, text, and target."""
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    def pick(candidates):
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        return None

    id_col = pick(["id", "row_id", "sample_id", "text_id"])
    prompt_col = pick(["prompt_id", "prompt", "question_id", "topic_id", "group_id"])
    text_col = pick(["text", "response", "passage", "content", "generation", "output"])
    target_col = (
        pick(["model", "target", "label", "model_name", "llm", "author", "class"])
        if is_train
        else None
    )

    return {
        "id": id_col,
        "prompt_id": prompt_col,
        "text": text_col,
        "target": target_col,
    }
