import os
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import f1_score

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D1_DIR = os.path.join(BASE_DIR, "data_processed", "domain1_activity")
D3_DIR = os.path.join(BASE_DIR, "data_processed", "domain3_spatial")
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


def extract_rf_features(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)  # (N, 200, 90)
    mean_t = x.mean(axis=1)
    std_t = x.std(axis=1) + 1e-6
    p10 = np.percentile(x, 10, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p90 = np.percentile(x, 90, axis=1)
    iqr = (np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)) + 1e-6

    dt = np.diff(x, axis=1)
    dt_rms = np.sqrt((dt ** 2).mean(axis=1) + 1e-12)

    norm = (x - mean_t[:, None, :]) / std_t[:, None, :]
    fft_low = np.abs(np.fft.rfft(norm, axis=1))[:, 1:13, :].mean(axis=1)

    feats = np.concatenate([
        mean_t, std_t, p10, p50, p90, iqr,
        np.log(dt_rms + 1e-6), np.log1p(fft_low),
    ], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def contiguous_class_split(y: np.ndarray, val_frac: float = 0.15, test_frac: float = 0.15):
    tr, va, te = [], [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]  # preserves contiguous recording order
        n = len(idx)
        n_te = max(1, int(round(n * test_frac)))
        n_va = max(1, int(round(n * val_frac)))
        n_tr = n - n_va - n_te
        tr.extend(idx[:n_tr])
        va.extend(idx[n_tr:n_tr + n_va])
        te.extend(idx[n_tr + n_va:])
    return np.array(tr, dtype=np.int64), np.array(va, dtype=np.int64), np.array(te, dtype=np.int64)


def run_d1_contiguous():
    Xs, ys = [], []
    for fname in sorted(os.listdir(D1_DIR)):
        if not fname.endswith("_X.npy"):
            continue
        yp = os.path.join(D1_DIR, fname[:-6] + "_y.npy")
        if not os.path.exists(yp):
            continue
        X = np.load(os.path.join(D1_DIR, fname), mmap_mode="r")
        y = np.load(yp, mmap_mode="r")
        n = min(len(X), len(y))
        mapped = [canonical_d1(str(v.item() if hasattr(v, "item") else v)) for v in y[:n]]
        keep = [i for i, m in enumerate(mapped) if m is not None]
        if keep:
            Xs.append(extract_rf_features(X[:n][keep]))
            ys.extend(mapped[i] for i in keep)

    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    X = np.concatenate(Xs, axis=0)
    y = np.array([cls_to_id[c] for c in ys], dtype=np.int64)
    tr, va, te = contiguous_class_split(y)

    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42)
    clf.fit(np.concatenate([X[tr], X[va]]), np.concatenate([y[tr], y[va]]))
    pred = clf.predict(X[te])
    acc = (pred == y[te]).mean()
    mf1 = f1_score(y[te], pred, average="macro")
    print(f"[D1 Contiguous Block Split] acc={acc:.3f} | macro_f1={mf1:.3f} (test={len(te)})")


def run_d3_spatial():
    Xs, Ys = [], []
    for fname in sorted(os.listdir(D3_DIR)):
        if not fname.endswith("_X.npy"):
            continue
        yp = os.path.join(D3_DIR, fname[:-6] + "_y.npy")
        if not os.path.exists(yp):
            continue
        X = np.load(os.path.join(D3_DIR, fname), mmap_mode="r")
        y = np.load(yp, mmap_mode="r")
        n = min(len(X), len(y))
        Xs.append(extract_rf_features(X[:n]))
        Ys.append(np.asarray(y[:n], dtype=np.float32))

    X = np.concatenate(Xs, axis=0)
    Y = np.concatenate(Ys, axis=0)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_te = int(round(0.15 * len(X)))
    te, tr = perm[:n_te], perm[n_te:]

    rx = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42).fit(X[tr], Y[tr, 0])
    ry = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42).fit(X[tr], Y[tr, 1])
    pred_hgb = np.stack([rx.predict(X[te]), ry.predict(X[te])], axis=1)
    err_hgb = np.linalg.norm(pred_hgb - Y[te], axis=1)

    rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42).fit(X[tr], Y[tr])
    pred_rf = rf.predict(X[te])
    err_rf = np.linalg.norm(pred_rf - Y[te], axis=1)

    err_blend = np.linalg.norm(0.5 * (pred_hgb + pred_rf) - Y[te], axis=1)
    print(f"[D3 Spatial HGB]           mean_err={err_hgb.mean():.3f} m | median_err={np.median(err_hgb):.3f} m")
    print(f"[D3 Spatial RandomForest]  mean_err={err_rf.mean():.3f} m | median_err={np.median(err_rf):.3f} m")
    print(f"[D3 Spatial HGB+RF Blend]  mean_err={err_blend.mean():.3f} m | median_err={np.median(err_blend):.3f} m")


if __name__ == "__main__":
    run_d1_contiguous()
    run_d3_spatial()
