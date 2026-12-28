"""Lexical URL feature extraction. This module never visits or opens a submitted URL."""
import re
import ipaddress
from urllib.parse import urlparse

SUSPICIOUS_WORDS = {
    "login", "signin", "verify", "account", "update", "secure",
    "bank", "password", "confirm", "wallet", "support", "recover",
    "bonus", "free", "gift", "payment", "invoice"
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd",
    "buff.ly", "ow.ly", "tiny.cc", "cutt.ly", "rb.gy"
}

FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "query_length",
    "count_dots", "count_hyphens", "count_at", "count_question",
    "count_equal", "count_ampersand", "count_percent", "count_slash",
    "count_digits", "digit_ratio", "count_letters", "letter_ratio",
    "count_subdomains", "is_https", "has_ip_address", "has_port",
    "has_punycode", "has_double_slash_path", "has_shortener",
    "suspicious_word_count", "has_suspicious_word", "has_fragment",
    "hostname_has_hyphen", "path_has_file_extension",
    "count_encoded_chars", "hostname_is_numeric"
]

def extract_url_features(url: str) -> dict:
    raw = str(url).strip()
    candidate = raw if "://" in raw else "http://" + raw
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    lower = raw.lower()
    total = max(len(raw), 1)
    digits = sum(c.isdigit() for c in raw)
    letters = sum(c.isalpha() for c in raw)
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0
    labels = [x for x in host.split(".") if x]
    words_found = [w for w in SUSPICIOUS_WORDS if re.search(rf"(?i)(^|[^a-z]){re.escape(w)}([^a-z]|$)", raw)]
    try:
        has_port = int(parsed.port is not None)
    except ValueError:
        has_port = 0
    try:
        numeric_host = int(bool(host) and all(ch.isdigit() or ch == "." for ch in host))
    except Exception:
        numeric_host = 0

    return {
        "url_length": len(raw),
        "hostname_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "count_dots": raw.count("."),
        "count_hyphens": raw.count("-"),
        "count_at": raw.count("@"),
        "count_question": raw.count("?"),
        "count_equal": raw.count("="),
        "count_ampersand": raw.count("&"),
        "count_percent": raw.count("%"),
        "count_slash": raw.count("/"),
        "count_digits": digits,
        "digit_ratio": digits / total,
        "count_letters": letters,
        "letter_ratio": letters / total,
        "count_subdomains": max(len(labels) - 2, 0),
        "is_https": int(parsed.scheme.lower() == "https"),
        "has_ip_address": is_ip,
        "has_port": has_port,
        "has_punycode": int("xn--" in host),
        "has_double_slash_path": int("//" in path),
        "has_shortener": int(host in SHORTENERS),
        "suspicious_word_count": len(words_found),
        "has_suspicious_word": int(bool(words_found)),
        "has_fragment": int(bool(parsed.fragment)),
        "hostname_has_hyphen": int("-" in host),
        "path_has_file_extension": int(bool(re.search(r"\.[a-zA-Z0-9]{1,8}$", path))),
        "count_encoded_chars": len(re.findall(r"%[0-9a-fA-F]{2}", raw)),
        "hostname_is_numeric": numeric_host,
    }

def features_for_urls(urls):
    import pandas as pd
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
