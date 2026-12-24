import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

root = Path(r"C:\Users\suria\wifi_csi_sensing\research_csi")
d1_proc = root / "data_processed" / "domain1_activity"

# Inspect available D1 processed files
for p in sorted(d1_proc.glob("*.npy")):
    arr = np.load(p, allow_pickle=True)
    print(f"{p.name:24s} shape={arr.shape} dtype={arr.dtype}")

def extract_stats(arr: np.ndarray, normalize_window: bool = False) -> np.ndarray:
    x = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim == 4:
        x = x.reshape(x.shape[0], x.shape[1], -1)
    if x.ndim == 2:
        # Reshape (N, 18000) -> (N, 200, 90) if divisible by 90
        if x.shape[1] % 90 == 0:
            x = x.reshape(x.shape[0], -1, 90)
        else:
            if normalize_window:
                mu = np.mean(x, axis=1, keepdims=True)
                sd = np.std(x, axis=1, keepdims=True) + 1e-6
                return (x - mu) / sd
            return x

    if normalize_window:
        # Remove per-window, per-subcarrier baseline/scale offset (helps session/amplitude shift)
        mu = np.mean(x, axis=1, keepdims=True)
        sd = np.std(x, axis=1, keepdims=True) + 1e-6
        x = (x - mu) / sd

    mean = np.mean(x, axis=1)
    std = np.std(x, axis=1)
    p25 = np.percentile(x, 25, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p75 = np.percentile(x, 75, axis=1)
    iqr = p75 - p25

    dt = np.diff(x, axis=1)
    dt_rms = np.log1p(np.sqrt(np.mean(dt ** 2, axis=1) + 1e-12))

    fft_mag = np.abs(np.fft.rfft(x, axis=1))
    low_fft = np.log1p(np.mean(fft_mag[:, 1:min(16, fft_mag.shape[1]), :], axis=1))

    feats = np.concatenate([mean, std, p25, p50, p75, iqr, dt_rms, low_fft], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

# Evaluate on BUET ESP32-S3 and HF Office CSI contiguous block splits if compatible
summary = {}
for tag, x_file, y_file in [
    ("buet_esp32s3", d1_proc / "buet_esp32s3_X.npy", d1_proc / "buet_esp32s3_y.npy"),
    ("hf_office_csi", d1_proc / "hf_office_csi_X.npy", d1_proc / "hf_office_csi_y.npy"),
]:
    if not (x_file.exists() and y_file.exists()):
        continue
    X_sub = np.load(x_file, allow_pickle=True)
    y_sub = np.load(y_file, allow_pickle=True)
    if y_sub.ndim > 1:
        y_sub = y_sub.argmax(axis=1)
    n = len(X_sub)
    split_idx = int(n * 0.8)
    tr, te = np.arange(0, split_idx), np.arange(split_idx, n)
    print(f"\n--- {tag} (n={n}, unique_y={np.unique(y_sub)}) ---")
    summary[tag] = {}
    for mode_name, norm_flag in [("raw_hgb", False), ("window_norm_hgb", True)]:
        F = extract_stats(X_sub, normalize_window=norm_flag)
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)
        clf.fit(F[tr], y_sub[tr])
        preds = clf.predict(F[te])
        acc = float(accuracy_score(y_sub[te], preds))
        mf1 = float(f1_score(y_sub[te], preds, average="macro", zero_division=0))
        summary[tag][mode_name] = {"acc": round(acc, 4), "macro_f1": round(mf1, 4)}
        print(f"  {mode_name:16s}: acc={acc:.4f}, macro_f1={mf1:.4f}")

out_json = root / "results_d1_contiguous_ablation.json"
out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\nSaved -> {out_json}")
