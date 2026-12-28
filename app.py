import sys
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.predict import available_models, predict_url

DB_PATH = ROOT / "history" / "detections.db"
DB_PATH.parent.mkdir(exist_ok=True)

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                checked_at TEXT NOT NULL,
                url TEXT NOT NULL,
                model TEXT NOT NULL,
                prediction TEXT NOT NULL,
                phishing_probability REAL NOT NULL,
                risk TEXT NOT NULL
            )
        """)

def save_detection(url, model, result):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO detections (checked_at,url,model,prediction,phishing_probability,risk) VALUES (?,?,?,?,?,?)",
            (datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
             url, model, result["prediction"], result["phishing_probability"], result["risk"])
        )

def read_history():
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query("SELECT checked_at AS 'Checked at', url AS URL, model AS Model, prediction AS Prediction, phishing_probability AS 'Phishing probability', risk AS 'Risk' FROM detections ORDER BY id DESC LIMIT 200", con)

st.set_page_config(page_title="PhishGuard | URL Risk Analyzer", page_icon="🛡️", layout="wide")
st.title("🛡️ PhishGuard")
st.caption("Explainable phishing URL detection using machine learning")
st.warning("Educational screening tool only. It analyzes URL text and does not visit the website. A prediction is not a guarantee that a site is safe or malicious.")

init_db()
models = available_models()
if not models:
    st.error("No trained model files found.")
    st.markdown("**To get started:** download the dataset CSV into `dataset/` as `PhiUSIIL_Phishing_URL_Dataset.csv`, then run `python -m src.train_model` in the VS Code terminal.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox("Choose model", models)
    st.info("The three models are trained on URL-derived lexical features for a fair comparison.")

url = st.text_input("Enter a website URL", placeholder="https://example.com")
if st.button("Analyze URL", type="primary", use_container_width=True):
    if not url.strip():
        st.error("Please enter a URL.")
    elif " " in url.strip():
        st.error("Please enter a valid URL without spaces.")
    else:
        try:
            result = predict_url(url.strip(), selected_model)
            save_detection(url.strip(), selected_model, result)
            st.subheader("Analysis result")
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", result["prediction"])
            c2.metric("Risk level", result["risk"])
            c3.metric("Model confidence", f"{result['confidence']:.1%}")
            st.progress(result["phishing_probability"], text=f"Estimated phishing probability: {result['phishing_probability']:.1%}")
            st.markdown("**Why these URL signals matter**")
            for reason in result["reasons"]:
                st.write("• " + reason)
            st.caption("The reasons describe visible URL characteristics; they are not a full explanation of every model decision.")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

st.divider()
st.subheader("Detection history")
history = read_history()
if history.empty:
    st.info("No URLs analyzed yet.")
else:
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button("Download history CSV", history.to_csv(index=False).encode("utf-8"), "detection_history.csv", "text/csv")

st.divider()
st.caption("Important: Do not enter private, internal, or sensitive URLs. Do not rely on this tool alone before opening a website.")
