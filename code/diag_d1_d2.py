import os
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
PROC_ROOT = os.path.join(BASE_DIR, "data_processed")
D1_DIR = os.path.join(PROC_ROOT, "domain1_activity")
SKIP_D1 = {"all_features", "train_features", "test_features", "val_features"}
CLASSES = ["empty", "standing", "sitting", "walking"]


def canonical_d1(label: str):
    s = label.strip().lower()
    if s in SKIP_D1:
        return None
    if s.startswith("empty"):
        return "empty"
    if "walk" in s:
        return "walking"
    if "sit" in s:
        return "sitting"
    if "stand" in s:
        return "standing"
    return None


def extract_features(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, None, :]
    mean_t = x.mean(axis=1)
    std_t = x.std(axis=1) + 1e-6
    p10 = np.percentile(x, 10, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p90 = np.percentile(x, 90, axis=1)
    iqr = (np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)) + 1e-6
    dt = np.diff(x, axis=1)
    dt_rms = np.sqrt((dt ** 2).mean(axis=1) + 1e-12) if dt.shape[1] > 1 else np.zeros_like(mean_t)
    norm = (x - mean_t[:, None, :]) / std_t[:, None, :]
    n_bins = min(16, max(1, norm.shape[1] // 2 + 1))
    fft_low = np.abs(np.fft.rfft(norm, axis=1))[:, :n_bins, :].mean(axis=1)
    feats = np.concatenate([
        mean_t, std_t, p10, p50, p90, iqr,
        np.log(dt_rms + 1e-6), np.log1p(fft_low),
    ], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def check_d1_contiguous_diag():
    Xs, ys, raws = [], [], []
    for fname in sorted(os.listdir(D1_DIR)):
        if not fname.endswith("_X.npy"):
            continue
        yp = os.path.join(D1_DIR, fname[:-6] + "_y.npy")
        if not os.path.exists(yp):
            continue
        X = np.load(os.path.join(D1_DIR, fname), mmap_mode="r")
        y = np.load(yp, mmap_mode="r")
        n = min(len(X), len(y))
        raw_s = [str(v.item() if hasattr(v, "item") else v) for v in y[:n]]
        mapped = [canonical_d1(s) for s in raw_s]
        keep = [i for i, m in enumerate(mapped) if m is not None]
        if keep:
            Xs.append(extract_features(X[:n][keep]))
            ys.extend(mapped[i] for i in keep)
            raws.extend(raw_s[i] for i in keep)

    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    X = np.concatenate(Xs, axis=0)
    y = np.array([cls_to_id[c] for c in ys], dtype=np.int64)

    tr, te = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        cut = int(round(0.85 * len(idx)))
        tr.extend(idx[:cut])
        te.extend(idx[cut:])
    tr, te = np.array(tr), np.array(te)

    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42)
    clf.fit(X[tr], y[tr])
    pred = clf.predict(X[te])
    print(f"[D1 Contiguous 85/15] acc={accuracy_score(y[te], pred):.3f} | macro_f1={f1_score(y[te], pred, average='macro'):.3f}")
    print("  Test raw label dist (top 6):", Counter(raws[i] for i in te).most_common(6))


def check_d2():
    cands = [d for d in sorted(os.listdir(PROC_ROOT)) if "2" in d or "phys" in d.lower() or "resp" in d.lower()]
    print("\nD2 candidate folders:", cands)
    for d in cands:
        ddir = os.path.join(PROC_ROOT, d)
        files = sorted(os.listdir(ddir))
        print(f"  [{d}]: {files}")
        Xs, ys = [], []
        for fn in files:
            if fn.endswith("_X.npy"):
                X = np.load(os.path.join(ddir, fn), mmap_mode="r")
                yp = os.path.join(ddir, fn[:-6] + "_y.npy")
                print(f"    {fn}: shape={X.shape}, dtype={X.dtype}")
                if os.path.exists(yp):
                    y = np.load(yp, mmap_mode="r")
                    n = min(len(X), len(y))
                    vals = [str(v.item() if hasattr(v, "item") else v) for v in y[:n]]
                    print(f"    {fn[:-6] + '_y.npy'}: shape={y.shape}, counts={dict(Counter(vals))}")
                    Xs.append(extract_features(X[:n]))
                    ys.extend(vals)
        if Xs and len(set(ys)) >= 2:
            X_all = np.concatenate(Xs, axis=0)
            uniq = sorted(set(ys))
            y_all = np.array([uniq.index(v) for v in ys], dtype=np.int64)
            rng = np.random.default_rng(42)
            idx = np.arange(len(y_all))
            rng.shuffle(idx)
            cut = max(1, int(0.2 * len(idx)))
            te, tr = idx[:cut], idx[cut:]
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=6, random_state=42)
            clf.fit(X_all[tr], y_all[tr])
            pred = clf.predict(X_all[te])
            print(f"    -> D2 HGB holdout acc={accuracy_score(y_all[te], pred):.3f} | macro_f1={f1_score(y_all[te], pred, average='macro'):.3f}")


if __name__ == "__main__":
    check_d1_contiguous_diag()
    check_d2()
