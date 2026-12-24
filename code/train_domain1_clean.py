import argparse
import csv
import hashlib
import os
import re
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROC_ROOT = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed"
IGNORED_LABELS = {"", "unknown", "all_features", "train_features", "val_features", "test_features"}


def normalize_label(lbl: str, dataset: str) -> str:
    s = (lbl or "").strip().lower()
    if s in IGNORED_LABELS or s.endswith("_features"):
        return ""
    if dataset == "hf_office_csi":
        if s == "sit":
            return "sitting"
        if s == "walk":
            return "walking"
        return s
    if dataset == "buet_esp32s3":
        if "sit" in s:
            return "sit"
        if "stand" in s:
            return "stand"
        if "walk" in s:
            return "walk"
        if s.startswith("empty"):
            return "empty"
        return re.sub(r"_rx[12]$", "", s)
    return s


def assign_split(row: dict, val_ratio: float = 0.15, test_ratio: float = 0.15) -> str:
    sp = (row.get("split") or "").strip().lower()
    if sp in ("train", "val", "test"):
        return sp
    group_key = f"{row.get('dataset', '')}::{row.get('source_file', row.get('window_id', ''))}"
    digest = hashlib.md5(group_key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def featurize_batch(batch_200x90: np.ndarray) -> np.ndarray:
    arr = np.asarray(batch_200x90, dtype=np.float32)
    mean_s = arr.mean(axis=1)
    std_s = arr.std(axis=1)
    diff_energy = np.mean(np.abs(np.diff(arr, axis=1)), axis=1)
    p90_p10 = np.percentile(arr, 90, axis=1) - np.percentile(arr, 10, axis=1)
    chunks = np.stack([arr[:, i * 50:(i + 1) * 50, :].mean(axis=1) for i in range(4)], axis=1).reshape(len(arr), -1)
    feats = np.concatenate([mean_s, std_s, diff_energy, p90_p10, chunks], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="buet_esp32s3", choices=["hf_office_csi", "buet_esp32s3"])
    parser.add_argument("--max-iter", type=int, default=80)
    args = parser.parse_args()

    d_dir = os.path.join(PROC_ROOT, "domain1_activity")
    m_path = os.path.join(d_dir, "manifest.csv")
    arr = np.load(os.path.join(d_dir, f"{args.dataset}_X.npy"), mmap_mode="r")

    with open(m_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    idx_counter = 0
    items = []
    counts = {}

    for r in rows:
        ds = (r.get("dataset") or "").strip().lower()
        if ds != args.dataset:
            continue
        idx = idx_counter
        idx_counter += 1
        if idx >= len(arr):
            continue
        norm_lbl = normalize_label(r.get("label", ""), ds)
        if not norm_lbl:
            continue
        counts[norm_lbl] = counts.get(norm_lbl, 0) + 1
        items.append((idx, norm_lbl, assign_split(r)))

    l2i = {lbl: i for i, lbl in enumerate(sorted(counts))}
    print(f"Dataset: {args.dataset} | Normalized classes ({len(l2i)}): {counts}")

    grouped = {sp: [] for sp in ("train", "val", "test")}
    all_valid = []
    for idx, lbl, sp in items:
        if lbl in l2i:
            all_valid.append((idx, l2i[lbl]))
            if sp in grouped:
                grouped[sp].append((idx, l2i[lbl]))

    if all(len(grouped[sp]) > 0 for sp in ("train", "val", "test")):
        splits = {}
        for sp, pairs in grouped.items():
            idxs = [p[0] for p in pairs]
            ys = np.array([p[1] for p in pairs], dtype=np.int64)
            splits[sp] = (featurize_batch(arr[idxs]), ys)
    else:
        idxs = [p[0] for p in all_valid]
        y_all = np.array([p[1] for p in all_valid], dtype=np.int64)
        X_all = featurize_batch(arr[idxs])
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_all, y_all, test_size=0.30, random_state=42, stratify=y_all)
        X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)
        splits = {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te)}
        print("  [note] Used stratified split because file-hash grouping left a split empty.")

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=args.max_iter, random_state=42, early_stopping=True)
    )
    clf.fit(splits["train"][0], splits["train"][1])

    for sp in ("train", "val", "test"):
        Xs, ys = splits[sp]
        preds = clf.predict(Xs)
        print(f"  [{sp:5s}] n={len(ys):4d} | acc={accuracy_score(ys, preds):.4f} | macro_f1={f1_score(ys, preds, average='macro', zero_division=0):.4f}")


if __name__ == "__main__":
    main()


