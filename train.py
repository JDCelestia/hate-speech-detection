"""Train a 3-class text classifier (hateful / offensive / neutral).

Dataset: Davidson et al. "Hate Speech and Offensive Language" (labeled_data.csv)
Columns used: class (0 = hate speech, 1 = offensive language, 2 = neither), tweet
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils import resample

from preprocess import clean

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "labeled_data.csv"
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
LABELS = {0: "hateful", 1: "offensive", 2: "neutral"}


def oversample(X, y):
    """Balance the TRAINING set only, so the neural net sees enough hateful examples."""
    df = pd.DataFrame({"text": X, "label": y})
    biggest = df["label"].value_counts().max()
    parts = [
        resample(g, replace=True, n_samples=biggest, random_state=42)
        for _, g in df.groupby("label")
    ]
    out = pd.concat(parts).sample(frac=1, random_state=42)
    return out["text"], out["label"]


def main():
    df = pd.read_csv(CSV_PATH)
    df = df[["class", "tweet"]].dropna()
    df["label"] = df["class"].map(LABELS)
    df["text"] = df["tweet"].apply(clean)
    df = df[df["text"].str.len() > 0]

    print("Class counts:\n", df["label"].value_counts(), "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
    )

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                          sublinear_tf=True)
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    # Model 1: Logistic Regression (class_weight handles the imbalance)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(Xtr, y_train)

    # Model 2: simple neural network (one hidden layer), trained on balanced data
    X_bal, y_bal = oversample(X_train, y_train)
    nn = MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True,
                       max_iter=30, random_state=42)
    nn.fit(vec.transform(X_bal), y_bal)

    results = {}
    for name, model in [("Logistic Regression", lr), ("Neural Network", nn)]:
        pred = model.predict(Xte)
        score = f1_score(y_test, pred, average="macro")
        results[name] = (score, model)
        print("=" * 60)
        print(name, "| macro-F1 =", round(score, 3))
        print(classification_report(y_test, pred, digits=3))
        print("Confusion matrix (rows = true, cols = predicted):")
        print(model.classes_)
        print(confusion_matrix(y_test, pred, labels=model.classes_), "\n")

    best_name = max(results, key=lambda k: results[k][0])
    print("Best model on macro-F1:", best_name)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "model": results[best_name][1]}, MODEL_PATH)
    print("Saved", MODEL_PATH)


if __name__ == "__main__":
    main()
