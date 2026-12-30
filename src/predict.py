"""Prediction helpers shared by the Streamlit app."""
from pathlib import Path
import joblib
from src.feature_extraction import features_for_urls, extract_url_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = {
    "SVM": ROOT / "models" / "svm.joblib",
    "Random Forest": ROOT / "models" / "random_forest.joblib",
    "XGBoost": ROOT / "models" / "xgboost.joblib",
}

def available_models():
    return [name for name, path in MODEL_FILES.items() if path.exists()]

def load_model(name):
    path = MODEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError("Trained model not found. Run: python -m src.train_model")
    return joblib.load(path)

def explain_features(url):
    f = extract_url_features(url)
    reasons = []
    if f["has_ip_address"]:
        reasons.append("The hostname is an IP address instead of a regular domain name.")
    if f["count_at"] > 0:
        reasons.append("The URL contains an @ symbol, which can obscure the apparent destination.")
    if f["has_punycode"]:
        reasons.append("The hostname contains punycode, which can represent internationalized characters.")
    if f["has_shortener"]:
        reasons.append("The URL uses a known URL-shortening domain.")
    if f["has_suspicious_word"]:
        reasons.append("The URL contains words commonly used in account or payment lures.")
    if f["count_subdomains"] >= 3:
        reasons.append("The hostname contains several subdomain levels.")
    if f["hostname_has_hyphen"]:
        reasons.append("The hostname contains a hyphen.")
    if not f["is_https"]:
        reasons.append("The URL does not use HTTPS. HTTPS alone does not prove a site is safe.")
    if f["count_encoded_chars"] >= 3:
        reasons.append("The URL contains multiple percent-encoded characters.")
    if not reasons:
        reasons.append("No obvious lexical warning signs were detected; this does not guarantee the site is safe.")
    return reasons


def predict_url(url, model_name=None):
    X = features_for_urls([url])

    predictions = {}
    probabilities = {}

    for name in MODEL_FILES:
        bundle = load_model(name)
        model = bundle["model"]

        probability = float(model.predict_proba(X)[0][1])
        probabilities[name] = probability
        predictions[name] = int(probability >= 0.5)

    # Majority Voting
    phishing_votes = sum(predictions.values())

    final_prediction = (
        "Phishing" if phishing_votes >= 2 else "Legitimate"
    )

    # Average phishing probability
    phishing_probability = sum(probabilities.values()) / len(probabilities)

    risk = (
        "High" if phishing_probability >= 0.75
        else "Medium" if phishing_probability >= 0.40
        else "Low"
    )

    return {
        "prediction": final_prediction,
        "phishing_probability": phishing_probability,
        "confidence": max(phishing_probability, 1 - phishing_probability),
        "risk": risk,
        "reasons": explain_features(url),
        "individual_predictions": {
            name: "Phishing" if predictions[name] else "Legitimate"
            for name in predictions
        }
    }

