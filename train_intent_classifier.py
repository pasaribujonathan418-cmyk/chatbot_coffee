import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


DATA_PATH = "intents_dataset.csv"
MODEL_PATH = "intent_model.pkl"
VECTORIZER_PATH = "intent_vectorizer.pkl"
RANDOM_STATE = 42


def load_dataset(path):
    """Memuat dataset dari CSV."""
    df = pd.read_csv(path)
    print(f"Dataset dimuat: {len(df)} baris, {df['intent'].nunique()} intent")
    print(f"Distribusi intent:\n{df['intent'].value_counts()}\n")
    return df["text"].values, df["intent"].values


def train(X_text, y):
    """Melatih pipeline TF-IDF + Logistic Regression."""
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=5000,
        min_df=1,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print(f"Fitur TF-IDF: {X_train_vec.shape[1]}")

    # Classifier
    model = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train_vec, y_train)

    # Evaluasi
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAkurasi test: {acc:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return model, vectorizer


def save(model, vectorizer):
    """Menyimpan model dan vectorizer ke file."""
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nModel disimpan: {MODEL_PATH}")
    print(f"Vectorizer disimpan: {VECTORIZER_PATH}")
    print(f"Ukuran model: {os.path.getsize(MODEL_PATH) / 1024:.1f} KB")


def main():
    print("=" * 55)
    print("  Intent Classifier Training — Kopiku Cafe")
    print("=" * 55)

    X_text, y = load_dataset(DATA_PATH)
    model, vectorizer = train(X_text, y)
    save(model, vectorizer)

    print("\nSiap digunakan oleh chatbot_core.py!")


if __name__ == "__main__":
    main()
