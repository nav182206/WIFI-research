import argparse
import csv
import hashlib
import os
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROC_ROOT = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed"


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
    """Convert (N, 200, 90) float32 windows into compact (N, 360) statistical + motion features."""
    arr = np.asarray(batch_200x90, dtype=np.float32)
    mean_s = arr.mean(axis=1)                        # (N, 90)
    std_s = arr.std(axis=1)                          # (N, 90)
    diff_energy = np.mean(np.abs(np.diff(arr, axis=1)), axis=1)  # (N, 90)
    p90_p10 = np.percentile(arr, 90, axis=1) - np.percentile(arr, 10, axis=1)  # (N, 90)
    feats = np.concatenate([mean_s, std_s, diff_energy, p90_p10], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_domain_split(domain: str, split: str, label_to_idx: dict = None):
    d_dir = os.path.join(PROC_ROOT, domain)
    m_path = os.path.join(d_dir, "manifest.csv")

    arrays = {}
    for fn in os.listdir(d_dir):
        if fn.endswith("_X.npy"):
            arrays[fn[:-6]] = np.load(os.path.join(d_dir, fn), mmap_mode="r")

    with open(m_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    source_indices = {}
    selected = []
    for r in rows:
        ds = r.get("dataset", "")
        sp = (r.get("split") or "").strip()
        key = f"{ds}_{sp}" if ds == "ut_har" and sp in ("train", "val", "test") else ds
        idx_in_arr = source_indices.get(key, 0)
        source_indices[key] = idx_in_arr + 1

        if key in arrays and idx_in_arr < len(arrays[key]):
            if assign_split(r) == split:
                selected.append((key, idx_in_arr, r.get("label", "unknown")))

    if label_to_idx is None:
        uniq = sorted({lbl for _, _, lbl in selected})
        label_to_idx = {lbl: i for i, lbl in enumerate(uniq)}

    x_chunks, y_list = [], []
    by_key = {}
    for k, idx, lbl in selected:
        if lbl in label_to_idx:
            by_key.setdefault(k, []).append((idx, label_to_idx[lbl]))

    for k, pairs in by_key.items():
        idxs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        raw_slice = arrays[k][idxs]
        x_chunks.append(featurize_batch(raw_slice))
        y_list.extend(ys)

    X = np.vstack(x_chunks) if x_chunks else np.empty((0, 360), dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y, label_to_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="domain1_activity",
                        choices=["domain1_activity", "domain2_physiological", "domain3_spatial"])
    parser.add_argument("--max-iter", type=int, default=40)
    args = parser.parse_args()

    X_tr, y_tr, l2i = load_domain_split(args.domain, "train")
    X_va, y_va, _ = load_domain_split(args.domain, "val", label_to_idx=l2i)
    X_te, y_te, _ = load_domain_split(args.domain, "test", label_to_idx=l2i)

    print(f"Domain: {args.domain} | Classes: {len(l2i)} | Train: {len(y_tr)} | Val: {len(y_va)} | Test: {len(y_te)}")
    if len(y_tr) == 0 or len(l2i) < 2:
        print("Insufficient classes or samples for classification baseline.")
        return

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=args.max_iter, random_state=42, early_stopping=True)
    )
    clf.fit(X_tr, y_tr)

    for split_name, Xs, ys in [("train", X_tr, y_tr), ("val", X_va, y_va), ("test", X_te, y_te)]:
        if len(ys) > 0:
            preds = clf.predict(Xs)
            acc = accuracy_score(ys, preds)
            f1 = f1_score(ys, preds, average="macro", zero_division=0)
            print(f"  [{split_name:5s}] acc={acc:.4f} | macro_f1={f1:.4f}")


if __name__ == "__main__":
    main()

