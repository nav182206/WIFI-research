import os
from collections import defaultdict
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
PROC_DIR = os.path.join(BASE_DIR, "data_processed", "domain1_activity")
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


def extract_tabular_features(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)  # (N, 200, 90)
    mean_t = x.mean(axis=1)               # (N, 90)
    std_t = x.std(axis=1) + 1e-6          # (N, 90)
    p10 = np.percentile(x, 10, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p90 = np.percentile(x, 90, axis=1)
    iqr = (np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)) + 1e-6

    # Temporal first-diff energy per subcarrier
    dt = np.diff(x, axis=1)
    dt_rms = np.sqrt((dt ** 2).mean(axis=1) + 1e-12)

    # First-half vs second-half energy ratio
    h1 = np.sqrt((x[:, :100, :] ** 2).mean(axis=1) + 1e-12)
    h2 = np.sqrt((x[:, 100:, :] ** 2).mean(axis=1) + 1e-12)
    half_ratio = np.log((h2 + 1e-6) / (h1 + 1e-6))

    # Dominant low-frequency FFT energy (bins 1..12)
    norm = (x - mean_t[:, None, :]) / std_t[:, None, :]
    fft_low = np.abs(np.fft.rfft(norm, axis=1))[:, 1:13, :].mean(axis=1)

    # Cross-subcarrier summary stats across the 90 subcarriers per window
    cross_std_t = x.std(axis=2)
    cross_summary = np.stack([
        cross_std_t.mean(axis=1),
        cross_std_t.std(axis=1),
        np.percentile(cross_std_t, 90, axis=1) - np.percentile(cross_std_t, 10, axis=1),
        dt_rms.mean(axis=1),
        dt_rms.max(axis=1),
    ], axis=1)

    feats = np.concatenate([
        mean_t, std_t, p50, p90 - p10, iqr,
        np.log(dt_rms + 1e-6), half_ratio, np.log1p(fft_low),
        cross_summary,
    ], axis=1).astype(np.float32)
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


def load_d1():
    Xs, ys, srcs = [], [], []
    for fname in sorted(os.listdir(PROC_DIR)):
        if not fname.endswith("_X.npy"):
            continue
        y_path = os.path.join(PROC_DIR, fname[:-6] + "_y.npy")
        if not os.path.exists(y_path):
            continue
        X = np.load(os.path.join(PROC_DIR, fname), mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        n = min(len(X), len(y))
        mapped = [canonical_d1(str(v.item() if hasattr(v, "item") else v)) for v in y[:n]]
        keep = [i for i, m in enumerate(mapped) if m is not None]
        if keep:
            Xs.append(extract_tabular_features(X[:n][keep]))
            ys.extend(mapped[i] for i in keep)
            srcs.extend([fname] * len(keep))
    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    return np.concatenate(Xs, axis=0), np.array([cls_to_id[c] for c in ys], dtype=np.int64), np.array(srcs)


def main():
    X, y, srcs = load_d1()
    tr, va, te = stratified_split(y)
    X_trva = np.concatenate([X[tr], X[va]], axis=0)
    y_trva = np.concatenate([y[tr], y[va]], axis=0)

    hgb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=8, random_state=42)
    hgb.fit(X_trva, y_trva)
    p_hgb = hgb.predict(X[te])
    print(f"[D1 HistGradientBoosting] heldout_test_acc={(p_hgb == y[te]).mean():.3f} ({(p_hgb == y[te]).sum()}/{len(y[te])})")

    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=300, early_stopping=True, random_state=42),
    )
    mlp.fit(X_trva, y_trva)
    p_mlp = mlp.predict(X[te])
    print(f"[D1 Scaled MLP]           heldout_test_acc={(p_mlp == y[te]).mean():.3f} ({(p_mlp == y[te]).sum()}/{len(y[te])})")

    # Soft probability blend of HGB + MLP
    prob_blend = 0.5 * hgb.predict_proba(X[te]) + 0.5 * mlp.predict_proba(X[te])
    p_blend = prob_blend.argmax(axis=1)
    yt = y[te]
    te_srcs = srcs[te]
    print(f"[D1 HGB+MLP Blend]        heldout_test_acc={(p_blend == yt).mean():.3f} ({(p_blend == yt).sum()}/{len(yt)})\n")

    for i, c in enumerate(CLASSES):
        mask = yt == i
        print(f"  {c:<10s}: {(p_blend[mask] == i).mean():.3f} ({(p_blend[mask] == i).sum()}/{mask.sum()})")

    src_ok, src_tot = defaultdict(int), defaultdict(int)
    for s, t, p in zip(te_srcs, yt, p_blend):
        src_tot[s] += 1
        if t == p:
            src_ok[s] += 1
    print("\nBy source file (Blend):")
    for s in sorted(src_tot):
        print(f"  {s:<25s}: {src_ok[s]/src_tot[s]:.3f} ({src_ok[s]}/{src_tot[s]})")


if __name__ == "__main__":
    main()
