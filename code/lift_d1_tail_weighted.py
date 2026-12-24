import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

root = Path(r"C:\Users\suria\wifi_csi_sensing\research_csi")
d1_proc = root / "data_processed" / "domain1_activity"

def map_canonical_activity(val: str) -> str | None:
    s = str(val).strip().lower()
    if s in {"all_features", "train_features", "val_features", "test_features", ""}:
        return None
    if "empty" in s:
        return "empty"
    if "sit" in s:
        return "sitting"
    if "stand" in s:
        return "standing"
    if "walk" in s:
        return "walking"
    return s

def extract_features(arr: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.mean(x, axis=1, keepdims=True)
    sd = np.std(x, axis=1, keepdims=True) + 1e-6
    xn = (x - mu) / sd

    mean_n = np.mean(xn, axis=1)
    std_n = np.std(xn, axis=1)
    p25 = np.percentile(xn, 25, axis=1)
    p50 = np.percentile(xn, 50, axis=1)
    p75 = np.percentile(xn, 75, axis=1)
    iqr = p75 - p25

    d1 = np.diff(xn, axis=1)
    d2 = np.diff(xn, n=2, axis=1)
    d1_rms = np.log1p(np.sqrt(np.mean(d1 ** 2, axis=1) + 1e-12))
    d2_rms = np.log1p(np.sqrt(np.mean(d2 ** 2, axis=1) + 1e-12))

    fft_mag = np.abs(np.fft.rfft(xn, axis=1))
    low_fft = np.log1p(np.mean(fft_mag[:, 1:12, :], axis=1))
    mid_fft = np.log1p(np.mean(fft_mag[:, 12:36, :], axis=1))

    return np.nan_to_num(
        np.concatenate([mean_n, std_n, p25, p50, p75, iqr, d1_rms, d2_rms, low_fft, mid_fft], axis=1),
        nan=0.0, posinf=0.0, neginf=0.0
    )

def smooth_probs(probs: np.ndarray, win: int = 7) -> np.ndarray:
    if win <= 1 or len(probs) < win:
        return probs
    out = np.zeros_like(probs)
    half = win // 2
    for i in range(len(probs)):
        lo = max(0, i - half)
        hi = min(len(probs), i + half + 1)
        out[i] = np.mean(probs[lo:hi], axis=0)
    return out

bx = np.load(d1_proc / "buet_esp32s3_X.npy", allow_pickle=True)
by = np.array([map_canonical_activity(v) for v in np.load(d1_proc / "buet_esp32s3_y.npy", allow_pickle=True)], dtype=object)

hx = np.load(d1_proc / "hf_office_csi_X.npy", allow_pickle=True)
hy = np.array([map_canonical_activity(v) for v in np.load(d1_proc / "hf_office_csi_y.npy", allow_pickle=True)], dtype=object)

b_mask = np.array([v is not None for v in by])
h_mask = np.array([v is not None for v in hy])

X_pool = np.concatenate([bx[b_mask], hx[h_mask]], axis=0)
y_pool = np.concatenate([by[b_mask].astype(str), hy[h_mask].astype(str)], axis=0)

F = extract_features(X_pool)
cut = int(len(X_pool) * 0.8)
y_tr, y_te = y_pool[:cut], y_pool[cut:]

# Inverse-frequency sample weights on training block to improve minority classes in contiguous tail
classes, counts = np.unique(y_tr, return_counts=True)
weight_map = {c: (len(y_tr) / (len(classes) * cnt)) for c, cnt in zip(classes, counts)}
sw = np.array([weight_map[v] for v in y_tr], dtype=np.float32)

clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=12, random_state=42)
clf.fit(F[:cut], y_tr, sample_weight=sw)
probs = clf.predict_proba(F[cut:])

out = {}
for w in [1, 5, 9]:
    sp = smooth_probs(probs, win=w)
    preds = clf.classes_[np.argmax(sp, axis=1)]
    acc = float(accuracy_score(y_te, preds))
    mf1 = float(f1_score(y_te, preds, average="macro", zero_division=0))
    out[f"tail_weighted_win_{w}"] = {"acc": round(acc, 4), "macro_f1": round(mf1, 4)}
    print(f"[Weighted Tail Contiguous win={w:2d}] acc={acc:.4f}, macro_f1={mf1:.4f}")

out_path = root / "results_d1_tail_weighted.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Saved ->", out_path)
