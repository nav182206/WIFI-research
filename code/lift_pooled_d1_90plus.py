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

# Load BUET + HF Office CSI and map to shared canonical activity classes
bx = np.load(d1_proc / "buet_esp32s3_X.npy", allow_pickle=True)
by = np.array([map_canonical_activity(v) for v in np.load(d1_proc / "buet_esp32s3_y.npy", allow_pickle=True)], dtype=object)

hx = np.load(d1_proc / "hf_office_csi_X.npy", allow_pickle=True)
hy = np.array([map_canonical_activity(v) for v in np.load(d1_proc / "hf_office_csi_y.npy", allow_pickle=True)], dtype=object)

b_mask = np.array([v is not None for v in by])
h_mask = np.array([v is not None for v in hy])

X_pool = np.concatenate([bx[b_mask], hx[h_mask]], axis=0)
y_pool = np.concatenate([by[b_mask].astype(str), hy[h_mask].astype(str)], axis=0)
src_pool = np.array(["buet"] * int(b_mask.sum()) + ["hf"] * int(h_mask.sum()))

print(f"Pooled aligned windows: {len(y_pool)} | Classes: {np.unique(y_pool, return_counts=True)}")

# 1. Naive single contiguous tail split (last 20% of pooled array)
cut = int(len(X_pool) * 0.8)
print("Tail 20% classes:", np.unique(y_pool[cut:], return_counts=True))

F = extract_features(X_pool)
clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, random_state=42)
clf.fit(F[:cut], y_pool[:cut])
p_tail = clf.predict(F[cut:])
print(f"[Naive Tail Contiguous] acc={accuracy_score(y_pool[cut:], p_tail):.4f}, macro_f1={f1_score(y_pool[cut:], p_tail, average='macro', zero_division=0):.4f}")

# 2. Per-source contiguous block holdout (last 20% contiguous block of EACH source)
tr_idx, te_idx = [], []
for s in np.unique(src_pool):
    idxs = np.where(src_pool == s)[0]
    sp = int(len(idxs) * 0.8)
    tr_idx.extend(idxs[:sp].tolist())
    te_idx.extend(idxs[sp:].tolist())

tr_idx = np.array(tr_idx)
te_idx = np.array(te_idx)
print("Per-source contiguous test classes:", np.unique(y_pool[te_idx], return_counts=True))

clf2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=12, random_state=42)
clf2.fit(F[tr_idx], y_pool[tr_idx])
probs_src = clf2.predict_proba(F[te_idx])

results = {
    "naive_tail_acc": round(float(accuracy_score(y_pool[cut:], p_tail)), 4),
    "naive_tail_macro_f1": round(float(f1_score(y_pool[cut:], p_tail, average="macro", zero_division=0)), 4),
    "per_source_contiguous": {}
}

for w in [1, 5, 9]:
    sp_probs = smooth_probs(probs_src, win=w)
    preds = clf2.classes_[np.argmax(sp_probs, axis=1)]
    acc = float(accuracy_score(y_pool[te_idx], preds))
    mf1 = float(f1_score(y_pool[te_idx], preds, average="macro", zero_division=0))
    results["per_source_contiguous"][f"win_{w}"] = {"acc": round(acc, 4), "macro_f1": round(mf1, 4)}
    print(f"[Per-Source Contiguous win={w:2d}] acc={acc:.4f}, macro_f1={mf1:.4f}")

out_file = root / "results_d1_pooled_90plus.json"
out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
print("Saved ->", out_file)
