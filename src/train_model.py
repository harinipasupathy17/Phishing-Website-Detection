"""Train and compare SVM, Random Forest, and XGBoost using URL-only features."""
from pathlib import Path
import json
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import load_training_data
from src.feature_extraction import features_for_urls, FEATURE_NAMES

DATASET = ROOT / "dataset" / "PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)
    print("Loading dataset...")
    data = load_training_data(DATASET)
    print(f"Loaded {len(data):,} unique URLs.")
    print("Extracting URL features (no websites are opened)...")
    X = features_for_urls(data["url"])
    y = data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    models = {
        "SVM": Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", random_state=42),
        cv=3
    ))
]),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=42, n_jobs=-1
        ),
    }
    rows = []
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1_score": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        rows.append(metrics)
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(
            {"model": model, "feature_names": FEATURE_NAMES, "model_name": name},
            MODEL_DIR / f"{safe_name}.joblib"
        )
        print(classification_report(y_test, pred, target_names=["Legitimate", "Phishing"], zero_division=0))
        print("Metrics:", metrics)

    results = pd.DataFrame(rows).sort_values("f1_score", ascending=False)
    results.to_csv(RESULT_DIR / "model_comparison.csv", index=False)
    with open(RESULT_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump({"dataset_rows": len(data), "feature_count": len(FEATURE_NAMES),
                   "positive_class": "Phishing", "metrics": rows}, f, indent=2)
    ax = results.set_index("model")[["accuracy", "precision", "recall", "f1_score"]].plot(kind="bar", ylim=(0, 1), figsize=(10, 5))
    ax.set_title("Phishing Detection Model Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "model_comparison.png", dpi=160)
    print("\nTraining complete. Models saved in models/ and metrics in results/.")

if __name__ == "__main__":
    main()
