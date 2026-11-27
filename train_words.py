import argparse
import glob
import os

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from words_common import augment_sequence, sequence_to_vector


def load_word_dataset(data_dir="data/words"):
    """Load recorded word sequences and labels from data/words/<LABEL>/*.npy."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Word data directory not found: {data_dir}")

    seqs, labels, counts = [], [], {}
    expected_dim = None
    for label in sorted(os.listdir(data_dir)):
        folder = os.path.join(data_dir, label)
        if not os.path.isdir(folder):
            continue
        files = sorted(glob.glob(os.path.join(folder, "*.npy")))
        loaded = 0
        for path in files:
            seq = np.load(path)
            if seq.ndim != 2:
                continue
            if expected_dim is None:
                expected_dim = seq.shape[1]
            elif seq.shape[1] != expected_dim:
                print(f"Skipping {path}: feature dim {seq.shape[1]} != {expected_dim}")
                continue
            seqs.append(seq)
            labels.append(label)
            loaded += 1
        if loaded > 0:
            counts[label] = loaded

    if len(counts) < 2:
        raise ValueError("Need at least 2 word folders with recorded clips to train.")
    return seqs, np.array(labels), counts


def train_words_model(
    data_dir="data/words",
    model_path="words_model.pkl",
    augment=True,
    mirror=False,
    verbose=True,
):
    """Train the ExtraTrees word classifier with optional training-split augmentation."""
    seqs, y, counts = load_word_dataset(data_dir)
    if verbose:
        print("Clips per class:")
        for label, count in counts.items():
            print(f"  {label}: {count}")
        print()

    indices = np.arange(len(seqs))
    min_count = min(counts.values())
    if min_count < 2:
        raise ValueError("Each word class needs at least 2 clips to split train/test.")

    test_size = 0.2 if len(seqs) >= len(counts) * 5 else max(len(counts), int(0.2 * len(seqs)))
    idx_tr, idx_te, y_tr, y_te = train_test_split(
        indices, y, test_size=test_size, stratify=y, random_state=42
    )

    rng = np.random.default_rng(42)
    X_tr_vecs, y_tr_aug = [], []
    for idx, label in zip(idx_tr, y_tr):
        seq = seqs[idx]
        X_tr_vecs.append(sequence_to_vector(seq))
        y_tr_aug.append(label)
        if augment:
            for aug_seq in augment_sequence(seq, rng, mirror=mirror):
                X_tr_vecs.append(sequence_to_vector(aug_seq))
                y_tr_aug.append(label)

    X_tr = np.array(X_tr_vecs, dtype=np.float32)
    y_tr_final = np.array(y_tr_aug)
    X_te = np.array([sequence_to_vector(seqs[i]) for i in idx_te], dtype=np.float32)

    model = ExtraTreesClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr_final)

    pred = model.predict(X_te)
    acc = float((pred == y_te).mean() * 100.0)
    report = classification_report(y_te, pred, zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=model.classes_)

    if verbose:
        print(f"Train samples: {len(X_tr)} (augment={augment}, mirror={mirror}) | Test samples: {len(X_te)}")
        print(f"Test accuracy: {acc:.2f}%\n")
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
    parser = argparse.ArgumentParser(description="Train dynamic sign word/phrase model.")
    parser.add_argument("--data", default="data/words")
    parser.add_argument("--out", default="words_model.pkl")
    parser.add_argument("--no-augment", action="store_true", help="Disable speed/noise augmentation.")
    parser.add_argument("--mirror", action="store_true", help="Include horizontally mirrored training clips.")
    args = parser.parse_args()
    train_words_model(
        data_dir=args.data,
        model_path=args.out,
        augment=not args.no_augment,
        mirror=args.mirror,
        verbose=True,
    )
