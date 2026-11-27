import argparse
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def train_letters_model(data_path="data/dataset.csv", model_path="model.pkl", verbose=True):
    """Train RandomForestClassifier on static landmark CSV (letters, numbers, controls)."""
    df = pd.read_csv(data_path)
    X, y = df.drop(columns="label").values, df["label"].values
    counts = df["label"].value_counts().to_dict()

    if verbose:
        print("Samples per class:\n", df["label"].value_counts(), "\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    acc = float((pred == y_te).mean() * 100.0)
    report = classification_report(y_te, pred, zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=model.classes_)

    if verbose:
        print("Test accuracy:", round(acc, 2), "%\n")
        print(report)
        print("Confusion matrix:\n", cm)

    joblib.dump(model, model_path)
    if verbose:
        print(f"\nSaved {model_path}")

    return {
        "accuracy": acc,
        "classes": list(model.classes_),
        "counts": counts,
        "train_samples": len(X_tr),
        "test_samples": len(X_te),
        "report": report,
        "model_path": model_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train static sign classifier (A-Z, 0-9, SPACE, DEL).")
    parser.add_argument("--data", default="data/dataset.csv")
    parser.add_argument("--out", default="model.pkl")
    args = parser.parse_args()
    train_letters_model(data_path=args.data, model_path=args.out, verbose=True)
