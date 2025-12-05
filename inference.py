# ---------------------- spam_flask_api.py ----------------------
from flask import Flask, request, jsonify
import pickle
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from textblob import TextBlob

# ---------------------- Load Model ----------------------
model_path = "models/logistic_model.pkl"
scaler_path = "models/scaler.pkl"
tfidf_path = "models/tfidf.pkl"
calib_path = "models/calibration.pkl"

with open(model_path, "rb") as f:
    w, b = pickle.load(f)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

with open(tfidf_path, "rb") as f:
    tfidf_model = pickle.load(f)
vocab = tfidf_model["vocab"]
idf = tfidf_model["idf"]
# After loading vocab and idf
vocab_index = {term: i for i, term in enumerate(vocab)}

# Load calibration parameters
try:
    with open(calib_path, "rb") as f:
        calib = pickle.load(f)
        A_calib = calib["A"]
        B_calib = calib["B"]
    print("[✓] Loaded calibration model.")
except FileNotFoundError:
    A_calib = B_calib = None
    print("[!] Calibration model not found. Using raw probabilities.")

# ---------------------- NLTK Setup ----------------------
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

# ---------------------- Flask ----------------------
app = Flask(__name__)


# ---------------------- Text Processing ----------------------
def tokenize(text):
    tokens = re.findall(r"\b\w+\b", text.lower())
    return [stemmer.stem(t) for t in tokens if t not in stop_words and len(t) > 1]


def compute_tfidf_single(tokens):
    vec = np.zeros(len(vocab), dtype=np.float32)
    counts = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    total_terms = len(tokens)
    for term, count in counts.items():
        if term in vocab_index:  # ✅ use dict lookup
            idx = vocab_index[term]
            vec[idx] = (count / total_terms) * idf[idx]
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


# ---------------------- Manual Features ----------------------
def length_based_features(text):
    words = text.split()
    num_chars = len(text)
    num_words = len(words)
    avg_word_len = num_chars / num_words if num_words > 0 else 0
    unique_words = len(set(words))
    return [num_chars, num_words, avg_word_len, unique_words]


def punctuation_based_features(text):
    num_exclamations = text.count("!")
    num_question_marks = text.count("?")
    num_special_chars = sum(1 for char in text if not char.isalnum() and char != " ")
    num_caps = sum(1 for char in text if char.isupper())
    return [num_exclamations, num_question_marks, num_special_chars, num_caps]


def keyword_features(text):
    spam_keywords = [
        "free",
        "win",
        "prize",
        "call",
        "urgent",
        "winner",
        "cash",
        "offer",
    ]
    return [sum(1 for word in text.lower().split() if word in spam_keywords)]


def sentiment_features(text):
    blob = TextBlob(text)
    return [blob.sentiment.polarity, blob.sentiment.subjectivity]


def url_and_phone_features(text):
    contains_url = 1 if "http://" in text or "www." in text else 0
    contains_phone = 1 if any(char.isdigit() for char in text) else 0
    return [contains_url, contains_phone]


def statistical_features(text):
    words = text.split()
    word_lengths = [len(word) for word in words]
    mean_word_len = np.mean(word_lengths) if words else 0
    std_word_len = np.std(word_lengths) if words else 0
    return [mean_word_len, std_word_len]


def extract_features(text):
    return (
        length_based_features(text)
        + punctuation_based_features(text)
        + keyword_features(text)
        + sentiment_features(text)
        + url_and_phone_features(text)
        + statistical_features(text)
    )


# ---------------------- Model Functions ----------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def apply_calibration(y_prob, A, B):
    """Apply Platt scaling calibration."""
    return 1 / (1 + np.exp(-(A * y_prob + B)))


# ---------------------- Prediction Endpoint ----------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"error": "Empty text input"}), 400

    # Extract features
    tokens = tokenize(text)
    tfidf_vec = compute_tfidf_single(tokens)
    manual_feat = np.array(extract_features(text))
    combined = np.hstack([tfidf_vec, manual_feat]).reshape(1, -1)
    combined_scaled = scaler.transform(combined)

    # Raw model probability
    raw_prob = sigmoid(np.dot(combined_scaled, w) + b)[0]

    # Apply calibration if available
    if A_calib is not None and B_calib is not None:
        prob = apply_calibration(raw_prob, A_calib, B_calib)
    else:
        prob = raw_prob

    # Predict label
    label = "SPAM" if prob >= 0.2 else "HAM"

    return jsonify(
        {
            "text": text,
            "predicted_label": label,
            "raw_probability": float(raw_prob),
            "calibrated_probability": float(prob),
            "calibration_applied": A_calib is not None,
        }
    )


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.get_json()
    texts = data.get("texts", [])

    if not texts:
        return jsonify({"error": "No texts provided"}), 400

    tfidf_vecs = []
    manual_feats = []

    # Preprocess and extract features for each text
    for text in texts:
        tokens = tokenize(text)
        tfidf_vecs.append(compute_tfidf_single(tokens))
        manual_feats.append(extract_features(text))

    # Combine TF-IDF + manual features
    combined = np.hstack([np.array(tfidf_vecs), np.array(manual_feats)])
    combined_scaled = scaler.transform(combined)

    # Compute raw probabilities
    raw_probs = sigmoid(np.dot(combined_scaled, w) + b).flatten()

    # Apply calibration if available
    if A_calib is not None and B_calib is not None:
        calibrated_probs = apply_calibration(raw_probs, A_calib, B_calib)
    else:
        calibrated_probs = raw_probs

    # Build response list
    results = []
    for text, raw_p, cal_p in zip(texts, raw_probs, calibrated_probs):
        label = "SPAM" if cal_p >= 0.26 else "HAM"
        results.append(
            {
                "text": text,
                "predicted_label": label,
                "raw_probability": float(raw_p),
                "calibrated_probability": float(cal_p),
                "calibration_applied": A_calib is not None,
            }
        )

    return jsonify({"predictions": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
