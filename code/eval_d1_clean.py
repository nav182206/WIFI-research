import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

root = Path(r"C:\Users\suria\wifi_csi_sensing\research_csi")
d1_proc = root / "data_processed" / "domain1_activity"

# 1. Inspect hf_office_csi labels
hf_x = np.load(d1_proc / "hf_office_csi_X.npy", allow_pickle=True)
hf_y = np.load(d1_proc / "hf_office_csi_y.npy", allow_pickle=True)
print("hf_office_csi unique y:", np.unique(hf_y, return_counts=True))

# 2. Inspect ut_har labels
for split in ["train", "val", "test"]:
    uy = np.load(d1_proc / f"ut_har_y_{split}.npy", allow_pickle=True)
    print(f"ut_har_{split} unique y:", np.unique(uy, return_counts=True))

# 3. Clean buet_esp32s3 by excluding split/feature tag rows
bx = np.load(d1_proc / "buet_esp32s3_X.npy", allow_pickle=True)
by = np.load(d1_proc / "buet_esp32s3_y.npy", allow_pickle=True)
ignore_tags = {"all_features", "train_features", "val_features", "test_features"}
mask = np.array([str(lbl) not in ignore_tags for lbl in by])
bx_clean, by_clean = bx[mask], by[mask]
print(f"buet_esp32s3 clean count: {len(by_clean)} / {len(by)}")

def make_feats(arr: np.ndarray, norm_win: bool = False) -> np.ndarray:
    x = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if norm_win:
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
    low_fft = np.log1p(np.mean(fft_mag[:, 1:16, :], axis=1))
    return np.nan_to_num(np.concatenate([mean, std, p25, p50, p75, iqr, dt_rms, low_fft], axis=1), nan=0.0)

# Contiguous last-20% holdout on hf_office_csi
s_idx = int(len(hf_x) * 0.8)
out = {}
for mode, nf in [("raw_hgb", False), ("win_norm_hgb", True)]:
    F = make_feats(hf_x, nf)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)
    clf.fit(F[:s_idx], hf_y[:s_idx])
    pred = clf.predict(F[s_idx:])
    acc = float(accuracy_score(hf_y[s_idx:], pred))
    mf1 = float(f1_score(hf_y[s_idx:], pred, average="macro", zero_division=0))
    out[mode] = {"hf_contiguous_acc": round(acc, 4), "hf_contiguous_macro_f1": round(mf1, 4)}
    print(f"hf_office_csi contiguous [{mode:12s}] -> acc={acc:.4f}, macro_f1={mf1:.4f}")

(root / "results_d1_clean_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
