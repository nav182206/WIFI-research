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


def clean_d2_label(row: dict) -> str:
    ds = (row.get("dataset") or "").strip().lower()
    src = (row.get("source_file") or "").replace("\\", "/")
    lbl = (row.get("label") or "").strip()

    if ds == "nist_breathesmart":
        m = re.search(r"/(BreathingPattern[^/]+)/", src, flags=re.IGNORECASE)
        if m:
            return m.group(1)
        parts = [p for p in src.split("/") if p]
        if len(parts) >= 2 and parts[-1].lower().startswith("config"):
            return parts[-2]
    return lbl if lbl and lbl.lower() != "config0001" else "unknown"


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
    d2_dir = os.path.join(PROC_ROOT, "domain2_physiological")
    m_in = os.path.join(d2_dir, "manifest.csv")
    m_out = os.path.join(d2_dir, "manifest_clean.csv")

    arrays = {}
    for fn in os.listdir(d2_dir):
        if fn.endswith("_X.npy"):
            arrays[fn[:-6].lower()] = np.load(os.path.join(d2_dir, fn), mmap_mode="r")

    with open(m_in, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if "clean_label" not in fieldnames:
        fieldnames.append("clean_label")

    cursors = {}
    items = []
    counts = {}

    for r in rows:
        ds = (r.get("dataset") or "").strip().lower()
        clbl = clean_d2_label(r)
        r["clean_label"] = clbl
        if ds in arrays:
            idx = cursors.get(ds, 0)
            cursors[ds] = idx + 1
            if idx < len(arrays[ds]) and clbl != "unknown":
                counts[clbl] = counts.get(clbl, 0) + 1
                items.append((ds, idx, clbl, assign_split(r)))

    with open(m_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    valid_labels = sorted([k for k, v in counts.items() if v >= 10])
    l2i = {k: i for i, k in enumerate(valid_labels)}
    print(f"Domain 2 cleaned labels (min 10 samples): {len(l2i)} classes -> {valid_labels}")

    grouped = {sp: {} for sp in ("train", "val", "test")}
    all_valid = []
    for ds, idx, clbl, sp in items:
        if clbl in l2i:
            all_valid.append((ds, idx, l2i[clbl]))
            if sp in grouped:
                grouped[sp].setdefault(ds, []).append((idx, l2i[clbl]))

    if all(len(grouped[sp]) > 0 for sp in ("train", "val", "test")):
        splits = {}
        for sp, by_ds in grouped.items():
            xs, ys = [], []
            for ds, pairs in by_ds.items():
                idxs = [p[0] for p in pairs]
                xs.append(featurize_batch(arrays[ds][idxs]))
                ys.extend(p[1] for p in pairs)
            splits[sp] = (np.vstack(xs), np.array(ys, dtype=np.int64))
    else:
        by_ds = {}
        for ds, idx, y_val in all_valid:
            by_ds.setdefault(ds, []).append((idx, y_val))
        xs, y_all = [], []
        for ds, pairs in by_ds.items():
            idxs = [p[0] for p in pairs]
            xs.append(featurize_batch(arrays[ds][idxs]))
            y_all.extend(p[1] for p in pairs)
        X_all = np.vstack(xs)
        y_arr = np.array(y_all, dtype=np.int64)
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_all, y_arr, test_size=0.30, random_state=42, stratify=y_arr)
        X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)
        splits = {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te)}
        print("  [note] Used stratified split because file-hash grouping left a split empty.")

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=80, random_state=42, early_stopping=True)
    )
    clf.fit(splits["train"][0], splits["train"][1])

    for sp in ("train", "val", "test"):
        Xs, ys = splits[sp]
        preds = clf.predict(Xs)
        print(f"  [{sp:5s}] n={len(ys):4d} | acc={accuracy_score(ys, preds):.4f} | macro_f1={f1_score(ys, preds, average='macro', zero_division=0):.4f}")


if __name__ == "__main__":
    main()

