# PhishGuard — Explainable Phishing Website Detection

A local mini-project that compares **SVM, Random Forest, and XGBoost** using URL-derived lexical features. It includes a Streamlit interface, risk estimate, simple signal explanations, and SQLite detection history.

## Important scope and safety
- The model analyzes the URL string only. It does **not** open, crawl, or contact the submitted website.
- HTTPS does not guarantee that a site is legitimate.
- Model confidence is not the same as real-world safety.
- This is an educational screening project, not a security product. Do not rely on it as the only decision before visiting a site.

## 1. Requirements
- Python 3.10 or newer
- VS Code (or another editor)

## 2. Setup on Windows PowerShell

Open this project folder in VS Code. Activate the virtual environment if it is not already active:

```powershell
.\venv\Scripts\Activate.ps1
```

If you have not created it yet:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## 3. Add the dataset

Download the **PhiUSIIL Phishing URL Dataset** from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset

Extract the archive and place the CSV in this location, using this exact filename:

```text
dataset/PhiUSIIL_Phishing_URL_Dataset.csv
```

The training script uses the URL and label columns and derives a consistent set of lexical features from the URL. It intentionally does not use webpage-content fields because the live prediction stage does not fetch webpage content.

**Label convention:** this project interprets the PhiUSIIL numeric labels as `0 = phishing` and `1 = legitimate`, then internally converts them to `1 = phishing` and `0 = legitimate`. If using a different dataset, verify its label meanings before training.

## 4. Train the models

From the project root:

```powershell
python -m src.train_model
```

This trains SVM, Random Forest, and XGBoost, then saves:
- `models/svm.joblib`
- `models/random_forest.joblib`
- `models/xgboost.joblib`
- `results/model_comparison.csv`
- `results/model_comparison.png`
- `results/training_summary.json`

The first training run may take a few minutes depending on your computer.

## 5. Run the web app

```powershell
streamlit run app.py
```

Streamlit will print a local address, usually `http://localhost:8501`. Open it in your browser.

## Project structure

```text
Phishing-Website-Detection/
├── app.py
├── requirements.txt
├── dataset/
├── history/
├── models/
├── results/
└── src/
    ├── __init__.py
    ├── feature_extraction.py
    ├── preprocessing.py
    ├── train_model.py
    └── predict.py
```

## Evaluation
The training script reports accuracy, precision, recall, F1-score, and ROC-AUC on a stratified held-out test split. Compare models using the same split. For a stronger academic evaluation, consider repeated cross-validation and testing on a separate, newer dataset.

## Troubleshooting
- **Dataset not found:** check the exact CSV filename and folder.
- **Could not identify URL and label columns:** open the CSV and verify that it has columns named `URL` and `label` (case-insensitive matching is supported for common alternatives).
- **XGBoost import error:** activate `venv`, then run `python -m pip install xgboost`.
- **No trained model files:** train first using `python -m src.train_model`.
