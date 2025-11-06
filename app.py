# app.py
from fastapi import FastAPI, Query
from pydantic import BaseModel
import joblib
import pandas as pd
import traceback
from feature_extraction import extract_features
from urllib.parse import urlparse

# === Load model + metadata ===
MODEL_DIR = "model/"
model = joblib.load(MODEL_DIR + "phish_model.pkl")
label_encoder = joblib.load(MODEL_DIR + "label_encoder.pkl")
feature_columns = joblib.load(MODEL_DIR + "feature_columns.pkl")  # list

# safe conversion if feature_columns was saved as list
if isinstance(feature_columns, (set, tuple)):
    feature_columns = list(feature_columns)

app = FastAPI(title="Phish Detector API")

# whitelist - root domains
WHITELIST = {
    "google.com", "youtube.com", "linkedin.com", "paypal.com",
    "amazon.com", "microsoft.com", "apple.com", "github.com",
    "bbc.com", "netflix.com", "wikipedia.org"
}

def is_whitelisted(url):
    try:
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        domain = urlparse(url).netloc.lower().replace("www.", "")
        parts = domain.split(".")
        root = ".".join(parts[-2:]) if len(parts) >= 2 else domain
        return root in WHITELIST
    except:
        return False

class URLItem(BaseModel):
    url: str

def predict_with_model(url: str):
    feats = extract_features(url)
    x = pd.DataFrame([feats])

    # ensure columns match training
    x = x.reindex(columns=feature_columns, fill_value=0)

    probs = model.predict(x)[0]
    pred_idx = int(probs.argmax())
    label = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(round(probs[pred_idx], 4))

    # return top feature values (non-zero) for quick explainability
    top_features = {k: v for k, v in feats.items() if isinstance(v, (int, float)) and v != 0}

    return {
        "url": url,
        "prediction": label,
        "confidence": confidence,
        "top_feature_values": top_features
    }

@app.get("/")
def root():
    return {"message": "Phish Detector running"}

@app.get("/features")
def get_feature_columns():
    """Return the feature columns expected by the model (for debugging)."""
    return {"num_features": len(feature_columns), "features": feature_columns}

@app.post("/predict")
def predict(item: URLItem):
    url = item.url
    try:
        if is_whitelisted(url):
            return {
                "url": url,
                "prediction": "Benign (whitelisted)",
                "confidence": 1.0,
                "top_feature_values": {}
            }
        return predict_with_model(url)
    except Exception as e:
        tb = traceback.format_exc()
        return {"error": str(e), "trace": tb}

@app.get("/predict_url/")
def predict_query(url: str = Query(..., description="URL to analyze")):
    return predict(URLItem(url=url))
