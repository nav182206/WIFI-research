import argparse
import csv
import hashlib
import os
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROC_ROOT = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed"
IGNORED_LABELS = {"", "unknown", "all_features"}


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


def load_ut_har_direct(d_dir: str, min_samples: int):
    splits = {}
    all_labels = []
    for sp in ("train", "val", "test"):
        xp = os.path.join(d_dir, f"ut_har_X_{sp}.npy")
        yp = os.path.join(d_dir, f"ut_har_y_{sp}.npy")
        X_raw = np.load(xp, mmap_mode="r")
        y_raw = np.load(yp, allow_pickle=True)
        y_str = [str(v).strip() for v in y_raw]
        all_labels.extend(y_str)
        splits[sp] = (X_raw, y_str)

    counts = {}
    for lbl in all_labels:
        if lbl.lower() not in IGNORED_LABELS:
            counts[lbl] = counts.get(lbl, 0) + 1
    valid_labels = sorted([lbl for lbl, cnt in counts.items() if cnt >= min_samples])
    l2i = {lbl: i for i, lbl in enumerate(valid_labels)}

    out = {}
    for sp in ("train", "val", "test"):
        X_raw, y_str = splits[sp]
        keep_idx = [i for i, lbl in enumerate(y_str) if lbl in l2i]
        ys = np.array([l2i[y_str[i]] for i in keep_idx], dtype=np.int64)
        xs_chunks = []
        for start in range(0, len(keep_idx), 512):
            xs_chunks.append(featurize_batch(X_raw[keep_idx[start:start + 512]]))
        Xs = np.vstack(xs_chunks) if xs_chunks else np.empty((0, 720), dtype=np.float32)
        out[sp] = (Xs, ys)
    return out, l2i


def resolve_ds_key(ds: str, arrays: dict) -> str:
    for cand in (ds, f"{ds}_x"):
        if cand in arrays:
            return cand
    return ""


def load_other_dataset(domain: str, dataset_filter: str, min_samples: int):
    d_dir = os.path.join(PROC_ROOT, domain)
    m_path = os.path.join(d_dir, "manifest.csv")
    arrays = {
        fn[:-4].lower(): np.load(os.path.join(d_dir, fn), mmap_mode="r")
        for fn in os.listdir(d_dir)
        if fn.endswith(".npy") and "_y" not in fn.lower()
    }

    with open(m_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    cursors = {}
    items = []
    counts = {}
    flt = (dataset_filter or "").strip().lower()

    for r in rows:
        ds = (r.get("dataset") or "").strip().lower()
        arr_key = resolve_ds_key(ds, arrays)
        if not arr_key:
            continue
        idx = cursors.get(arr_key, 0)
        cursors[arr_key] = idx + 1
        if flt and flt != "all" and ds != flt:
            continue
        lbl = str(r.get("label", "")).strip()
        if lbl.lower() in IGNORED_LABELS or idx >= len(arrays[arr_key]):
            continue
        counts[lbl] = counts.get(lbl, 0) + 1
        items.append((arr_key, idx, lbl, assign_split(r)))

    valid_labels = sorted([lbl for lbl, cnt in counts.items() if cnt >= min_samples])
    l2i = {lbl: i for i, lbl in enumerate(valid_labels)}

    grouped = {sp: {} for sp in ("train", "val", "test")}
    all_valid = []
    for arr_key, idx, lbl, sp in items:
        if lbl in l2i:
            all_valid.append((arr_key, idx, l2i[lbl]))
            if sp in grouped:
                grouped[sp].setdefault(arr_key, []).append((idx, l2i[lbl]))

    missing_split = any(len(grouped[sp]) == 0 for sp in ("train", "val", "test"))
    if not missing_split:
        out = {}
        for sp in ("train", "val", "test"):
            xs, ys = [], []
            for arr_key, pairs in grouped[sp].items():
                idxs = [p[0] for p in pairs]
                xs.append(featurize_batch(arrays[arr_key][idxs]))
                ys.extend(p[1] for p in pairs)
            X = np.vstack(xs) if xs else np.empty((0, 720), dtype=np.float32)
            y = np.array(ys, dtype=np.int64)
            out[sp] = (X, y)
        return out, l2i

    if all_valid:
        xs_chunks, y_all = [], []
        by_key = {}
        for arr_key, idx, y_val in all_valid:
            by_key.setdefault(arr_key, []).append((idx, y_val))
        for arr_key, pairs in by_key.items():
            idxs = [p[0] for p in pairs]
            xs_chunks.append(featurize_batch(arrays[arr_key][idxs]))
            y_all.extend(p[1] for p in pairs)
        X_all = np.vstack(xs_chunks)
        y_arr = np.array(y_all, dtype=np.int64)
        min_c = np.bincount(y_arr).min() if len(y_arr) > 0 else 0
        strat = y_arr if len(np.unique(y_arr)) > 1 and min_c >= 3 else None
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_all, y_arr, test_size=0.30, random_state=42, stratify=strat)
        min_tmp = np.bincount(y_tmp).min() if len(y_tmp) > 0 else 0
        strat_tmp = y_tmp if strat is not None and len(np.unique(y_tmp)) > 1 and min_tmp >= 2 else None
        X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=strat_tmp)
        print("  [note] Used stratified split because file-hash grouping left a split empty.")
        return {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te)}, l2i

    empty = {sp: (np.empty((0, 720), dtype=np.float32), np.empty((0,), dtype=np.int64)) for sp in ("train", "val", "test")}
    return empty, l2i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="domain1_activity")
    parser.add_argument("--dataset", default="hf_office_csi")
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=60)
    args = parser.parse_args()

    d_dir = os.path.join(PROC_ROOT, args.domain)
    if args.dataset.lower() == "ut_har" and os.path.exists(os.path.join(d_dir, "ut_har_X_train.npy")):
        splits, l2i = load_ut_har_direct(d_dir, args.min_samples)
    else:
        splits, l2i = load_other_dataset(args.domain, args.dataset, args.min_samples)

    print(f"Domain: {args.domain} | Dataset: {args.dataset} | Classes ({len(l2i)}): {list(l2i.keys())}")
    for sp in ("train", "val", "test"):
        print(f"  {sp} count: {len(splits[sp][1])}")

    X_tr, y_tr = splits["train"]
    if len(y_tr) == 0 or len(l2i) < 2:
        print("Not enough filtered samples/classes to train.")
        return

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=args.max_iter, random_state=42, early_stopping=True)
    )
    clf.fit(X_tr, y_tr)

    for sp in ("train", "val", "test"):
        Xs, ys = splits[sp]
        if len(ys) > 0:
            preds = clf.predict(Xs)
            acc = accuracy_score(ys, preds)
            f1 = f1_score(ys, preds, average="macro", zero_division=0)
            print(f"  [{sp:5s}] acc={acc:.4f} | macro_f1={f1:.4f}")


if __name__ == "__main__":
    main()

