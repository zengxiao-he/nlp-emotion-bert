# src/baseline.py
import argparse, json, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from datasets import load_dataset
import numpy as np

def load_text_label(split="train"):
    ds = load_dataset("go_emotions")[split]
    texts = ds["text"]
    # 多标签数据：取第一个标签作为简化 baseline（演示用途）
    labels = []
    for row in ds:
        if "labels" in row and row["labels"]:
            labels.append(row["labels"][0])
        else:
            labels.append(row.get("label", 0))
    return texts, np.array(labels)

def main(args):
    os.makedirs("results", exist_ok=True)
    X_train, y_train = load_text_label("train")
    X_val,   y_val   = load_text_label("validation")

    vec = TfidfVectorizer(max_features=30000, ngram_range=(1,2))
    Xtr = vec.fit_transform(X_train)
    Xva = vec.transform(X_val)

    clf = LogisticRegression(max_iter=200, n_jobs=-1) if hasattr(LogisticRegression, "n_jobs") else LogisticRegression(max_iter=200)
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xva)

    acc = accuracy_score(y_val, pred)
    f1  = f1_score(y_val, pred, average="macro")

    print(f"Baseline Acc={acc:.4f} Macro-F1={f1:.4f}")
    with open("results/baseline_metrics.json", "w") as f:
        json.dump({"acc": acc, "macro_f1": f1}, f, indent=2)
    with open("results/baseline_report.txt", "w") as f:
        f.write(classification_report(y_val, pred))
    cm = confusion_matrix(y_val, pred)
    np.savetxt("results/baseline_confusion_matrix.csv", cm, fmt="%d", delimiter=",")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    main(args)
