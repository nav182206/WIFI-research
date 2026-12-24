import os
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D1_DIR = os.path.join(BASE_DIR, "data_processed", "domain1_activity")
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
    mean_t = x.mean(axis=1)
    std_t = x.std(axis=1) + 1e-6
    p50 = np.percentile(x, 50, axis=1)
    iqr = (np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)) + 1e-6
    dt = np.diff(x, axis=1)
    dt_rms = np.sqrt((dt ** 2).mean(axis=1) + 1e-12)
    feats = np.concatenate([mean_t, std_t, p50, iqr, np.log(dt_rms + 1e-6)], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def stratified_split(y: np.ndarray, seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_te = max(1, int(round(n * test_frac))) if n >= 5 else 0
        n_va = max(1, int(round(n * val_frac))) if n - n_te >= 4 else 0
        te.extend(idx[:n_te])
        va.extend(idx[n_te:n_te + n_va])
        tr.extend(idx[n_te + n_va:])
    return np.array(tr, dtype=np.int64), np.array(va, dtype=np.int64), np.array(te, dtype=np.int64)


def main():
    if not os.path.isdir(D1_DIR):
        print(f"Missing directory: {D1_DIR}")
        return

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
            Xs.append(extract_features(X[:n][keep]))
            ys.extend(mapped[i] for i in keep)

    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    X = np.concatenate(Xs, axis=0)
    y = np.array([cls_to_id[c] for c in ys], dtype=np.int64)
    tr, va, te = stratified_split(y)

    X_trva = np.concatenate([X[tr], X[va]], axis=0)
    y_trva = np.concatenate([y[tr], y[va]], axis=0)

    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=8, random_state=42)
    hgb.fit(X_trva, y_trva)
    acc_hgb = (hgb.predict(X[te]) == y[te]).mean()

    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=300, early_stopping=True, random_state=42),
    )
    mlp.fit(X_trva, y_trva)
    acc_mlp = (mlp.predict(X[te]) == y[te]).mean()

    blend = (0.5 * hgb.predict_proba(X[te]) + 0.5 * mlp.predict_proba(X[te])).argmax(axis=1)
    acc_blend = (blend == y[te]).mean()

    print(f"D1 Samples: total={len(y)}, test={len(te)}")
    print(f"HistGradientBoosting test_acc = {acc_hgb:.3f}")
    print(f"Scaled MLP           test_acc = {acc_mlp:.3f}")
    print(f"50/50 Blend          test_acc = {acc_blend:.3f}")


if __name__ == "__main__":
    main()
