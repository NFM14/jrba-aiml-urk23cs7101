"""Task 3 - Sort WhatsApp support tickets with TF-IDF + Naive Bayes.

Usage:  python tickets.py "<ticket text>"
"""
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "data/tickets.csv"
CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]
USAGE = 'Usage: python tickets.py "<ticket text>"'


def clean_text(text):
    """lowercase, keep only a-z / 0-9 / space, squeeze spaces, strip the ends."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r" +", " ", text)
    return text.strip()


def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


def train_and_evaluate(df):
    """75/25 stratified split, fit on training rows, return (model, metrics, X_test, y_test)."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25,
        stratify=df["category"], random_state=42)
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (Claude), checked by me
def top_words(model, category, n=5):
    """The n words / word pairs with the highest feature_log_prob_ for `category`,
    highest first; equal values sorted A-Z."""
    nb = model.named_steps["nb"]
    words = model.named_steps["tfidf"].get_feature_names_out()
    row = list(nb.classes_).index(category)
    scores = nb.feature_log_prob_[row]
    ranked = sorted(zip(words, scores), key=lambda pair: (-pair[1], pair[0]))
    return [str(word) for word, _ in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    """(category, probability) - category is 'needs_human' when the model is unsure."""
    proba = model.predict_proba([text])[0]
    best = proba.argmax()
    p = round(float(proba[best]), 2)
    category = str(model.classes_[best])
    if proba[best] < min_confidence:
        category = "needs_human"
    return category, p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    text = " ".join(argv).strip()
    if not text:
        print(USAGE, file=sys.stderr)
        return 1

    df = pd.read_csv(DATA_PATH)
    model = build_text_model().fit(df["text"], df["category"])  # train on ALL tickets
    category, p = predict_ticket(model, text)
    if category == "needs_human":
        print(f"needs_human ({p:.2f}) - send to a support agent")
    else:
        print(f"{category} ({p:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
