"""Dataset loading and label normalization."""
from pathlib import Path
import pandas as pd

URL_CANDIDATES = ["url", "URL", "domain", "Domain", "website", "Website"]
LABEL_CANDIDATES = ["label", "Label", "status", "Status", "class", "Class", "Result", "result"]

def _find_column(columns, candidates):
    lower_map = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None

def normalize_label(value):
    """Return 1 for phishing and 0 for legitimate; supports common text/numeric labels."""
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        # PhiUSIIL convention: 0=phishing, 1=legitimate.
        if value == 0:
            return 1
        if value == 1:
            return 0
        return None
    s = str(value).strip().lower()
    if s in {"phishing", "phish", "malicious", "bad", "1", "true", "yes"}:
        return 1
    if s in {"legitimate", "benign", "safe", "good", "0", "false", "no"}:
        return 0
    return None

def load_training_data(csv_path):
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put the downloaded CSV inside the dataset folder."
        )
    df = pd.read_csv(path, low_memory=False)
    url_col = _find_column(df.columns, URL_CANDIDATES)
    label_col = _find_column(df.columns, LABEL_CANDIDATES)
    if url_col is None or label_col is None:
        raise ValueError(
            "Could not identify URL and label columns. Expected columns like 'URL' and 'label'. "
            f"Found: {list(df.columns)}"
        )
    clean = df[[url_col, label_col]].copy()
    clean.columns = ["url", "raw_label"]
    clean["url"] = clean["url"].astype(str).str.strip()
    clean["label"] = clean["raw_label"].apply(normalize_label)
    clean = clean.dropna(subset=["label"])
    clean = clean[clean["url"].str.len() > 3]
    clean["label"] = clean["label"].astype(int)
    clean = clean.drop_duplicates(subset=["url"])
    if clean["label"].nunique() != 2:
        raise ValueError("The dataset must contain both phishing and legitimate examples.")
    return clean[["url", "label"]]
