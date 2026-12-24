import json
import time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

t0 = time.time()
root = Path(r"C:\Users\suria\wifi_csi_sensing\research_csi")
d1_dir = root / "data_processed" / "domain1_activity"
d2_dir = root / "data_processed" / "domain2_physiological"
d3_dir = root / "data_processed" / "domain3_spatial"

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

def extract_features(arr: np.ndarray, normalize_win: bool = True) -> np.ndarray:
    x = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim >= 3:
        x = x.reshape(x.shape[0], x.shape[1], -1)
    if x.ndim == 2:
        if x.shape[1] > 512:
            x = x[:, :512]
        return x.astype(np.float32)

    if normalize_win:
        mu = np.mean(x, axis=1, keepdims=True)
        sd = np.std(x, axis=1, keepdims=True) + 1e-6
        x = (x - mu) / sd

    # Collapse subcarrier axis to keep feature count compact (~500-900 cols) and fast
    mean_t = np.mean(x, axis=1)          # (N, C)
    std_t = np.std(x, axis=1)            # (N, C)
    p25_t = np.percentile(x, 25, axis=1) # (N, C)
    p75_t = np.percentile(x, 75, axis=1) # (N, C)
    iqr_t = p75_t - p25_t                # (N, C)

    d1 = np.diff(x, axis=1)
    d1_rms = np.log1p(np.sqrt(np.mean(d1 ** 2, axis=1) + 1e-12))

    fft_mag = np.abs(np.fft.rfft(x, axis=1))
    low_fft = np.log1p(np.mean(fft_mag[:, 1:min(12, fft_mag.shape[1]), :], axis=1))
    mid_fft = np.log1p(np.mean(fft_mag[:, min(12, fft_mag.shape[1]):min(36, fft_mag.shape[1]), :], axis=1))

    feats = np.concatenate([mean_t, std_t, iqr_t, d1_rms, low_fft, mid_fft], axis=1)
    return np.nan_to_num(feats.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

def smooth_probs(probs: np.ndarray, win: int = 5) -> np.ndarray:
    if win <= 1 or len(probs) < win:
        return probs
    out = np.zeros_like(probs)
    half = win // 2
    for i in range(len(probs)):
        lo = max(0, i - half)
        hi = min(len(probs), i + half + 1)
        out[i] = np.mean(probs[lo:hi], axis=0)
    return out

def make_clf():
    return HistGradientBoostingClassifier(
        max_iter=60,
        max_bins=64,
        max_leaf_nodes=31,
        learning_rate=0.08,
        early_stopping=True,
        n_iter_no_change=8,
        random_state=42,
    )

def make_reg():
    return HistGradientBoostingRegressor(
        max_iter=60,
        max_bins=64,
        max_leaf_nodes=31,
        learning_rate=0.08,
        early_stopping=True,
        n_iter_no_change=8,
        random_state=42,
    )

# --- D1 ---
bx = np.load(d1_dir / "buet_esp32s3_X.npy", allow_pickle=True)
by_c = np.array([map_canonical_activity(v) for v in np.load(d1_dir / "buet_esp32s3_y.npy", allow_pickle=True)], dtype=object)
hx = np.load(d1_dir / "hf_office_csi_X.npy", allow_pickle=True)
hy_c = np.array([map_canonical_activity(v) for v in np.load(d1_dir / "hf_office_csi_y.npy", allow_pickle=True)], dtype=object)

b_mask = np.array([v is not None for v in by_c])
h_mask = np.array([v is not None for v in hy_c])
X_d1 = np.concatenate([bx[b_mask], hx[h_mask]], axis=0)
y_d1 = np.concatenate([by_c[b_mask].astype(str), hy_c[h_mask].astype(str)], axis=0)
src_d1 = np.array(["buet"] * int(b_mask.sum()) + ["hf"] * int(h_mask.sum()))
F_d1 = extract_features(X_d1, normalize_win=True)
print(f"[D1] X={X_d1.shape} -> F={F_d1.shape} ({time.time()-t0:.1f}s)", flush=True)

skf1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
d1_s_acc, d1_s_f1 = [], []
for tr, te in skf1.split(F_d1, y_d1):
    clf = make_clf()
    clf.fit(F_d1[tr], y_d1[tr])
    p = clf.predict(F_d1[te])
    d1_s_acc.append(accuracy_score(y_d1[te], p))
    d1_s_f1.append(f1_score(y_d1[te], p, average="macro", zero_division=0))

tr_idx, te_idx = [], []
for s in np.unique(src_d1):
    idxs = np.where(src_d1 == s)[0]
    sp = int(len(idxs) * 0.8)
    tr_idx.extend(idxs[:sp].tolist())
    te_idx.extend(idxs[sp:].tolist())
tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)

clf_c = make_clf()
clf_c.fit(F_d1[tr_idx], y_d1[tr_idx])
probs_c = clf_c.predict_proba(F_d1[te_idx])
pred_c5 = clf_c.classes_[np.argmax(smooth_probs(probs_c, win=5), axis=1)]
d1_c_acc = float(accuracy_score(y_d1[te_idx], pred_c5))
d1_c_f1 = float(f1_score(y_d1[te_idx], pred_c5, average="macro", zero_division=0))
print(f"[D1] done ({time.time()-t0:.1f}s)", flush=True)

# --- D2 ---
ix = np.load(d2_dir / "intel_respiratory_X.npy", allow_pickle=True)
iy = np.load(d2_dir / "intel_respiratory_y.npy", allow_pickle=True)
nx = np.load(d2_dir / "nist_breathesmart_X.npy", allow_pickle=True)
ny = np.load(d2_dir / "nist_breathesmart_y.npy", allow_pickle=True)
if iy.ndim > 1: iy = iy.argmax(axis=1)
if ny.ndim > 1: ny = ny.argmax(axis=1)
X_d2 = np.concatenate([ix, nx], axis=0)
y_d2 = np.concatenate([iy.astype(str), ny.astype(str)], axis=0)
F_d2 = extract_features(X_d2, normalize_win=True)
print(f"[D2] X={X_d2.shape} -> F={F_d2.shape} ({time.time()-t0:.1f}s)", flush=True)

skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
d2_acc, d2_f1 = [], []
for tr, te in skf2.split(F_d2, y_d2):
    clf2 = make_clf()
    clf2.fit(F_d2[tr], y_d2[tr])
    p2 = clf2.predict(F_d2[te])
    d2_acc.append(accuracy_score(y_d2[te], p2))
    d2_f1.append(f1_score(y_d2[te], p2, average="macro", zero_division=0))
print(f"[D2] done ({time.time()-t0:.1f}s)", flush=True)

# --- D3 ---
X_d3 = np.load(d3_dir / "csi_indoor_loc_X.npy", allow_pickle=True)
y_d3 = np.load(d3_dir / "csi_indoor_loc_y.npy", allow_pickle=True).astype(np.float32)
if y_d3.ndim == 1:
    y_d3 = y_d3.reshape(-1, 1)
F_d3 = extract_features(X_d3, normalize_win=True)
print(f"[D3] X={X_d3.shape} -> F={F_d3.shape} ({time.time()-t0:.1f}s)", flush=True)

def pred_multi(X_tr, y_tr, X_te):
    cols = []
    for c in range(y_tr.shape[1]):
        r = make_reg()
        r.fit(X_tr, y_tr[:, c])
        cols.append(r.predict(X_te))
    return np.column_stack(cols)

kf3 = KFold(n_splits=5, shuffle=True, random_state=42)
oof_err = np.zeros(len(y_d3), dtype=np.float32)
for tr, te in kf3.split(F_d3):
    oof_err[te] = np.linalg.norm(pred_multi(F_d3[tr], y_d3[tr], F_d3[te]) - y_d3[te], axis=1)

X_tr_h, X_te_h, y_tr_h, y_te_h = train_test_split(F_d3, y_d3, test_size=0.15, random_state=42)
hold_err = np.linalg.norm(pred_multi(X_tr_h, y_tr_h, X_te_h) - y_te_h, axis=1)

out_obj = {
    "elapsed_s": round(time.time() - t0, 2),
    "D1_stratified_5fold": {"n": int(len(y_d1)), "acc": round(float(np.mean(d1_s_acc)), 4), "macro_f1": round(float(np.mean(d1_s_f1)), 4)},
    "D1_contiguous_persrc_w5": {"n_test": int(len(te_idx)), "n_total": int(len(y_d1)), "acc": round(d1_c_acc, 4), "macro_f1": round(d1_c_f1, 4)},
    "D2_stratified_5fold": {"n": int(len(y_d2)), "acc": round(float(np.mean(d2_acc)), 4), "macro_f1": round(float(np.mean(d2_f1)), 4)},
    "D3_spatial": {
        "n_total": int(len(y_d3)),
        "cv5_mean_m": round(float(np.mean(oof_err)), 4),
        "cv5_median_m": round(float(np.median(oof_err)), 4),
        "holdout_n": int(len(y_te_h)),
        "holdout_mean_m": round(float(np.mean(hold_err)), 4),
        "holdout_median_m": round(float(np.median(hold_err)), 4),
    },
}
out_path = root / "results_d1_d2_d3_quick.json"
out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

print("\n" + "=" * 90)
print(f"D1 Stratified (5-fold)  | n={len(y_d1):4d} | acc={out_obj['D1_stratified_5fold']['acc']:.4f} | macro_f1={out_obj['D1_stratified_5fold']['macro_f1']:.4f}")
print(f"D1 Contiguous (w=5)     | n_test={len(te_idx):3d} | acc={out_obj['D1_contiguous_persrc_w5']['acc']:.4f} | macro_f1={out_obj['D1_contiguous_persrc_w5']['macro_f1']:.4f}")
print(f"D2 Physiological (5-fold)| n={len(y_d2):4d} | acc={out_obj['D2_stratified_5fold']['acc']:.4f} | macro_f1={out_obj['D2_stratified_5fold']['macro_f1']:.4f}")
print(f"D3 Spatial (5-fold OOF) | n={len(y_d3):4d} | mean={out_obj['D3_spatial']['cv5_mean_m']:.4f} m | median={out_obj['D3_spatial']['cv5_median_m']:.4f} m")
print(f"D3 Spatial (Holdout 15%)| n={len(y_te_h):4d} | mean={out_obj['D3_spatial']['holdout_mean_m']:.4f} m | median={out_obj['D3_spatial']['holdout_median_m']:.4f} m")
print(f"Finished in {out_obj['elapsed_s']}s -> {out_path}")
print("=" * 90)
