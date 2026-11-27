import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tabulate import tabulate

from train_words import load_word_dataset
from words_common import augment_sequence, sequence_to_vector


def _make_classifiers(is_sequence=False):
    hidden = (256, 128) if is_sequence else (128, 64)
    return {
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=250, class_weight="balanced", random_state=42, n_jobs=-1),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=5.0, random_state=42)),
        ]),
        "MLP Neural Net": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=hidden, max_iter=300, early_stopping=True, random_state=42)),
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ]),
    }


def _evaluate_suite(X_tr, y_tr, X_te, y_te, classifiers):
    rows = []
    for name, clf in classifiers.items():
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        pred = clf.predict(X_te)
        infer_ms = (time.perf_counter() - t1) / max(len(X_te), 1) * 1000.0

        acc = accuracy_score(y_te, pred) * 100.0
        f1 = f1_score(y_te, pred, average="macro", zero_division=0) * 100.0
        rows.append({
            "Model": name,
            "Accuracy (%)": round(acc, 2),
            "Macro F1 (%)": round(f1, 2),
            "Train Time (s)": round(train_s, 3),
            "Latency (ms/sample)": round(infer_ms, 4),
        })
    rows.sort(key=lambda r: (r["Accuracy (%)"], r["Macro F1 (%)"]), reverse=True)
    return rows


def run_benchmarks(csv_path="data/dataset.csv", words_dir="data/words", chart_path="benchmark_results.png"):
    results = {}

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        X = df.drop(columns="label").values
        y = df["label"].values
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        print(f"\n=== Static Signs Benchmark ({len(df)} samples, {df['label'].nunique()} classes) ===")
        static_rows = _evaluate_suite(X_tr, y_tr, X_te, y_te, _make_classifiers(is_sequence=False))
        print(tabulate(static_rows, headers="keys", tablefmt="github"))
        results["Static Signs"] = static_rows

    if os.path.isdir(words_dir):
        seqs, y_w, counts = load_word_dataset(words_dir)
        indices = np.arange(len(seqs))
        idx_tr, idx_te, y_tr, y_te = train_test_split(indices, y_w, test_size=0.2, stratify=y_w, random_state=42)
        rng = np.random.default_rng(42)
        X_tr_vecs, y_tr_aug = [], []
        for idx, label in zip(idx_tr, y_tr):
            X_tr_vecs.append(sequence_to_vector(seqs[idx]))
            y_tr_aug.append(label)
            for aug in augment_sequence(seqs[idx], rng):
                X_tr_vecs.append(sequence_to_vector(aug))
                y_tr_aug.append(label)
        X_tr_w = np.array(X_tr_vecs, dtype=np.float32)
        y_tr_w = np.array(y_tr_aug)
        X_te_w = np.array([sequence_to_vector(seqs[i]) for i in idx_te], dtype=np.float32)

        print(f"\n=== Dynamic Word Sequences Benchmark ({len(seqs)} clips, {len(counts)} classes) ===")
        word_rows = _evaluate_suite(X_tr_w, y_tr_w, X_te_w, y_te, _make_classifiers(is_sequence=True))
        print(tabulate(word_rows, headers="keys", tablefmt="github"))
        results["Dynamic Words"] = word_rows

    if results and chart_path:
        _plot_chart(results, chart_path)
        print(f"\nSaved comparison chart to {chart_path}")

    return results


def _plot_chart(results, chart_path):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 4.5), squeeze=False)
    for col, (title, rows) in enumerate(results.items()):
        ax = axes[0, col]
        names = [r["Model"] for r in rows]
        accs = [r["Accuracy (%)"] for r in rows]
        bars = ax.barh(names[::-1], accs[::-1], color="#5C4E4E")
        ax.set_xlim(0, 108)
        ax.set_xlabel("Test Accuracy (%)")
        ax.set_title(title)
        for bar, val in zip(bars, accs[::-1]):
            ax.text(val + 1, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark classifiers on SignTalk static and dynamic datasets.")
    parser.add_argument("--csv", default="data/dataset.csv")
    parser.add_argument("--words", default="data/words")
    parser.add_argument("--chart", default="benchmark_results.png")
    args = parser.parse_args()
    run_benchmarks(csv_path=args.csv, words_dir=args.words, chart_path=args.chart)
