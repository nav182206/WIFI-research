import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

root = Path(r"C:\Users\suria\wifi_csi_sensing\research_csi")
d1_proc = root / "data_processed" / "domain1_activity"

def canonicalize_hf_labels(y: np.ndarray) -> np.ndarray:
    mapping = {
        "sit": "sitting",
        "sitting": "sitting",
        "walk": "walking",
        "walking": "walking",
        "standing": "standing",
        "empty": "empty",
    }
    return np.array([mapping.get(str(v).strip().lower(), str(v).strip().lower()) for v in y])

def rich_norm_features(arr: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # Per-window, per-subcarrier standardization removes session/amplitude offset
    mu = np.mean(x, axis=1, keepdims=True)
    sd = np.std(x, axis=1, keepdims=True) + 1e-6
    xn = (x - mu) / sd

    # Temporal summary stats across time axis (T=200)
    mean_n = np.mean(xn, axis=1)
    std_n = np.std(xn, axis=1)
    p25 = np.percentile(xn, 25, axis=1)
    p50 = np.percentile(xn, 50, axis=1)
    p75 = np.percentile(xn, 75, axis=1)
    iqr = p75 - p25

    # First & second temporal differences capture motion dynamics
    d1 = np.diff(xn, axis=1)
    d2 = np.diff(xn, n=2, axis=1)
    d1_rms = np.log1p(np.sqrt(np.mean(d1 ** 2, axis=1) + 1e-12))
    d2_rms = np.log1p(np.sqrt(np.mean(d2 ** 2, axis=1) + 1e-12))

    # Spectral bands across subcarriers/time
    fft_mag = np.abs(np.fft.rfft(xn, axis=1))
    low_fft = np.log1p(np.mean(fft_mag[:, 1:12, :], axis=1))
    mid_fft = np.log1p(np.mean(fft_mag[:, 12:36, :], axis=1))

    # Cross-subcarrier summary stats (captures spatial/frequency dispersion)
    sub_std = np.std(xn, axis=2)
    sub_std_mean = np.mean(sub_std, axis=1, keepdims=True)
    sub_std_max = np.max(sub_std, axis=1, keepdims=True)

    feats = np.concatenate(
        [mean_n, std_n, p25, p50, p75, iqr, d1_rms, d2_rms, low_fft, mid_fft, sub_std_mean, sub_std_max],
        axis=1,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

def smooth_contiguous_preds(preds: np.ndarray, win: int = 5) -> np.ndarray:
    if win <= 1 or len(preds) < win:
        return preds
    out = preds.copy()
    half = win // 2
    for i in range(len(preds)):
        lo = max(0, i - half)
        hi = min(len(preds), i + half + 1)
        vals, counts = np.unique(preds[lo:hi], return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out

hf_x = np.load(d1_proc / "hf_office_csi_X.npy", allow_pickle=True)
hf_y_raw = np.load(d1_proc / "hf_office_csi_y.npy", allow_pickle=True)
hf_y_canon = canonicalize_hf_labels(hf_y_raw)

s_idx = int(len(hf_x) * 0.8)
results = {}

for label_mode, y_vec in [("raw_labels", hf_y_raw), ("canonical_labels", hf_y_canon)]:
    F = rich_norm_features(hf_x)
    clf = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=15, random_state=42
    )
    clf.fit(F[:s_idx], y_vec[:s_idx])
    raw_pred = clf.predict(F[s_idx:])
    sm_pred = smooth_contiguous_preds(raw_pred, win=5)

    acc_raw = float(accuracy_score(y_vec[s_idx:], raw_pred))
    f1_raw = float(f1_score(y_vec[s_idx:], raw_pred, average="macro", zero_division=0))
    acc_sm = float(accuracy_score(y_vec[s_idx:], sm_pred))
    f1_sm = float(f1_score(y_vec[s_idx:], sm_pred, average="macro", zero_division=0))

    results[label_mode] = {
        "unsmoothed": {"acc": round(acc_raw, 4), "macro_f1": round(f1_raw, 4)},
        "smoothed_w5": {"acc": round(acc_sm, 4), "macro_f1": round(f1_sm, 4)},
    }
    print(f"[{label_mode}] unsmoothed -> acc={acc_raw:.4f}, macro_f1={f1_raw:.4f} | smoothed(w=5) -> acc={acc_sm:.4f}, macro_f1={f1_sm:.4f}")

out_path = root / "results_d1_contiguous_improved.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"Saved -> {out_path}")
