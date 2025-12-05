import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils import resample
import pickle
from tqdm import trange, tqdm
from TFIDF import tokenize, build_vocab, compute_idf, compute_tfidf_parallel


# ---------------------- Data & Features ----------------------
def data_making(path):
    data = pd.read_csv(path, encoding="latin1")
    data = data.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])
    data = data.rename(columns={"v1": "label", "v2": "message"})
    data["label"] = data["label"].map({"ham": 0, "spam": 1})
    return data


def oversample_data(data):
    spam = data[data["label"] == 1]
    ham = data[data["label"] == 0]
    spam_upsampled = resample(spam, replace=True, n_samples=len(ham), random_state=42)
    return (
        pd.concat([ham, spam_upsampled])
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )


# ---------------------- TF-IDF Utilities ----------------------


def converting_txt_to_num(data, vocab=None, idf=None, save_tfidf_path=None):
    corpus = data["message"].tolist()
    tokenized_corpus = [tokenize(text) for text in corpus]

    if vocab is None or idf is None:
        vocab = build_vocab(tokenized_corpus)
        idf = compute_idf(tokenized_corpus, vocab)
        if save_tfidf_path:
            os.makedirs(os.path.dirname(save_tfidf_path), exist_ok=True)
            with open(save_tfidf_path, "wb") as f:
                pickle.dump({"vocab": vocab, "idf": idf}, f)
            print(f"[✓] TF-IDF model saved at {save_tfidf_path}")

    tfidf_vectors = compute_tfidf_parallel(tokenized_corpus, vocab, idf)
    return np.array(tfidf_vectors), vocab, idf


# ---------------------- Manual Features ----------------------
def length_based_features(text):
    words = text.split()
    num_chars = len(text)
    num_words = len(words)
    avg_word_len = num_chars / num_words if num_words > 0 else 0
    unique_words = len(set(words))
    return num_chars, num_words, avg_word_len, unique_words


def punctuation_based_features(text):
    num_exclamations = text.count("!")
    num_question_marks = text.count("?")
    num_special_chars = sum(1 for char in text if not char.isalnum() and char != " ")
    num_caps = sum(1 for char in text if char.isupper())
    return num_exclamations, num_question_marks, num_special_chars, num_caps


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
    return sum(1 for word in text.lower().split() if word in spam_keywords)


def sentiment_features(text):
    blob = TextBlob(text)
    return blob.sentiment.polarity, blob.sentiment.subjectivity


def url_and_phone_features(text):
    contains_url = 1 if "http://" in text or "www." in text else 0
    contains_phone = 1 if any(char.isdigit() for char in text) else 0
    return contains_url, contains_phone


def statistical_features(text):
    words = text.split()
    word_lengths = [len(word) for word in words]
    mean_word_len = np.mean(word_lengths) if words else 0
    std_word_len = np.std(word_lengths) if words else 0
    return mean_word_len, std_word_len


def extract_features(data):
    features = []
    print("\n[+] Extracting manual features...")
    for text in tqdm(data["message"], desc="Feature extraction", ncols=100):
        features.append(
            [
                *length_based_features(text),
                *punctuation_based_features(text),
                keyword_features(text),
                *sentiment_features(text),
                *url_and_phone_features(text),
                *statistical_features(text),
            ]
        )
    feature_names = [
        "num_chars",
        "num_words",
        "avg_word_len",
        "unique_words",
        "num_exclamations",
        "num_question_marks",
        "num_special_chars",
        "num_caps",
        "num_keywords",
        "polarity",
        "subjectivity",
        "contains_url",
        "contains_phone",
        "mean_word_len",
        "std_word_len",
    ]
    print("[✓] Feature extraction completed.")
    return pd.DataFrame(features, columns=feature_names)


# ---------------------- Logistic Regression ----------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train_logistic_regression(X_train, y_train, epochs=2000, lr=0.05, l2_lambda=0.01):
    m, n = X_train.shape
    w = np.zeros(n)
    b = 0
    num_ham = np.sum(y_train == 0)
    num_spam = np.sum(y_train == 1)
    w_ham = 1
    w_spam = num_ham / (num_spam + 1e-8)
    progress_bar = trange(epochs, desc="Training", ncols=100)

    for epoch in progress_bar:
        z = np.dot(X_train, w) + b
        y_hat = sigmoid(z)
        loss = -np.mean(
            w_spam * y_train * np.log(y_hat + 1e-8)
            + w_ham * (1 - y_train) * np.log(1 - y_hat + 1e-8)
        )
        loss += (l2_lambda / (2 * m)) * np.sum(w**2)
        dw = (
            np.dot(
                X_train.T,
                w_spam * y_train * (y_hat - 1) + w_ham * (1 - y_train) * y_hat,
            )
            / m
        )
        db = np.mean(w_spam * y_train * (y_hat - 1) + w_ham * (1 - y_train) * y_hat)
        dw += (l2_lambda / m) * w
        w -= lr * dw
        b -= lr * db
        progress_bar.set_postfix(loss=loss)
    return w, b


def predict(X, w, b, threshold=0.5):
    y_prob = sigmoid(np.dot(X, w) + b)
    return (y_prob >= threshold).astype(int), y_prob


# ---------------------- Probability Calibration ----------------------
def train_calibration(y_prob, y_true, lr=0.01, epochs=2000):
    A, B = 0.0, 0.0
    m = len(y_true)
    for epoch in range(epochs):
        p_cal = 1 / (1 + np.exp(-(A * y_prob + B)))
        dA = np.sum((p_cal - y_true) * y_prob) / m
        dB = np.sum(p_cal - y_true) / m
        A -= lr * dA
        B -= lr * dB
        if epoch % 200 == 0:
            loss = -np.mean(
                y_true * np.log(p_cal + 1e-8) + (1 - y_true) * np.log(1 - p_cal + 1e-8)
            )
            print(f"[Calib] Epoch {epoch}, Loss: {loss:.4f}")
    return A, B


def apply_calibration(y_prob, A, B):
    return 1 / (1 + np.exp(-(A * y_prob + B)))


# ---------------------- Custom Cross-Validation ----------------------
def custom_cross_validation(
    data, vocab, idf, k=5, epochs=2000, lr=0.05, l2_lambda=0.01
):
    n = len(data)
    indices = np.arange(n)
    np.random.shuffle(indices)
    fold_size = n // k
    fold_results = []

    for fold in range(k):
        print(f"\n=== Fold {fold+1}/{k} ===")
        val_idx = indices[fold * fold_size : (fold + 1) * fold_size]
        train_idx = np.setdiff1d(indices, val_idx)
        train_data = data.iloc[train_idx].reset_index(drop=True)
        val_data = data.iloc[val_idx].reset_index(drop=True)
        train_data = oversample_data(train_data)

        X_train_manual = extract_features(train_data).to_numpy()
        X_val_manual = extract_features(val_data).to_numpy()

        X_train_tfidf, _, _ = converting_txt_to_num(train_data, vocab=vocab, idf=idf)
        X_val_tfidf, _, _ = converting_txt_to_num(val_data, vocab=vocab, idf=idf)

        X_train = np.hstack([X_train_tfidf, X_train_manual])
        X_val = np.hstack([X_val_tfidf, X_val_manual])
        y_train = train_data["label"].to_numpy()
        y_val = val_data["label"].to_numpy()

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        w, b = train_logistic_regression(
            X_train, y_train, epochs=epochs, lr=lr, l2_lambda=l2_lambda
        )

        split_idx = int(0.8 * len(y_train))
        X_calib = X_train[split_idx:]
        y_calib = y_train[split_idx:]
        y_prob_calib = sigmoid(np.dot(X_calib, w) + b)
        A_calib, B_calib = train_calibration(y_prob_calib, y_calib)

        y_prob_val_raw = sigmoid(np.dot(X_val, w) + b)
        y_prob_val_cal = apply_calibration(y_prob_val_raw, A_calib, B_calib)
        y_pred_val_cal = (y_prob_val_cal >= 0.5).astype(int)

        acc = accuracy_score(y_val, y_pred_val_cal)
        f1 = f1_score(y_val, y_pred_val_cal)
        print(f"Fold Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
        fold_results.append({"accuracy": acc, "f1": f1})

    avg_acc = np.mean([f["accuracy"] for f in fold_results])
    avg_f1 = np.mean([f["f1"] for f in fold_results])
    print(f"\n=== Average Results ===\nAccuracy: {avg_acc:.4f}, F1-score: {avg_f1:.4f}")
    return fold_results, {"avg_accuracy": avg_acc, "avg_f1": avg_f1}


# ---------------------- Main ----------------------
if __name__ == "__main__":
    path = "Data/spam.csv"
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    save_tfidf_path = os.path.join(model_dir, "tfidf.pkl")
    model_path = os.path.join(model_dir, "logistic_model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    calib_path = os.path.join(model_dir, "calibration.pkl")

    print("[1/5] Load and preprocess data...")
    data = data_making(path)
    data = oversample_data(data)

    print("[2/5] Compute TF-IDF...")
    tfidf_vectors, vocab, idf = converting_txt_to_num(data, save_tfidf_path)
    tfidf_vectors = np.array(tfidf_vectors)

    print("[3/5] Extract manual features...")
    manual_features = extract_features(data).to_numpy()

    print("[INFO] Combining features...")
    X = np.hstack([tfidf_vectors, manual_features])
    y = data["label"].to_numpy()
    print(f"[INFO] Combined feature shape: {X.shape}")

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print("[3b/5] Perform 5-fold cross-validation...")
    # fold_results, avg_results = custom_cross_validation(data, vocab, idf, k=5, epochs=2000)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("[4/5] Train Logistic Regression on full train set...")
    w, b = train_logistic_regression(X_train, y_train)
    with open(model_path, "wb") as f:
        pickle.dump((w, b), f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print("[4b/5] Train Calibration Model...")
    split_idx = int(0.8 * len(y_train))
    X_calib = X_train[split_idx:]
    y_calib = y_train[split_idx:]
    y_prob_calib = sigmoid(np.dot(X_calib, w) + b)
    A_calib, B_calib = train_calibration(y_prob_calib, y_calib)
    with open(calib_path, "wb") as f:
        pickle.dump({"A": A_calib, "B": B_calib}, f)

    print("[5/5] Evaluate on test set...")
    y_prob_test = sigmoid(np.dot(X_test, w) + b)
    y_prob_test_cal = apply_calibration(y_prob_test, A_calib, B_calib)
    y_pred_test_cal = (y_prob_test_cal >= 0.5).astype(int)

    print(classification_report(y_test, y_pred_test_cal, digits=4))
