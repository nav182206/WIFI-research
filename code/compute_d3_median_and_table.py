import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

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
    if x.ndim == 4:
        x = x.reshape(x.shape[0], x.shape[1], -1)
    if x.ndim == 2 and x.shape[1] % 90 == 0:
        x = x.reshape(x.shape[0], -1, 90)
    if x.ndim == 2:
        return x

    if normalize_win:
        mu = np.mean(x, axis=1, keepdims=True)
        sd = np.std(x, axis=1, keepdims=True) + 1e-6
        x = (x - mu) / sd

    mean = np.mean(x, axis=1)
    std = np.std(x, axis=1)
    p25 = np.percentile(x, 25, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p75 = np.percentile(x, 75, axis=1)
    iqr = p75 - p25

    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    d1_rms = np.log1p(np.sqrt(np.mean(d1 ** 2, axis=1) + 1e-12))
    d2_rms = np.log1p(np.sqrt(np.mean(d2 ** 2, axis=1) + 1e-12))

    fft_mag = np.abs(np.fft.rfft(x, axis=1))
    low_fft = np.log1p(np.mean(fft_mag[:, 1:min(12, fft_mag.shape[1]), :], axis=1))
    mid_fft = np.log1p(np.mean(fft_mag[:, min(12, fft_mag.shape[1]):min(36, fft_mag.shape[1]), :], axis=1))

    return np.nan_to_num(
        np.concatenate([mean, std, p25, p50, p75, iqr, d1_rms, d2_rms, low_fft, mid_fft], axis=1),
        nan=0.0, posinf=0.0, neginf=0.0
    )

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

def fit_pred_multi_hgb(X_tr, y_tr, X_te):
    preds = []
    for c in range(y_tr.shape[1]):
        reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=42)
        reg.fit(X_tr, y_tr[:, c])
        preds.append(reg.predict(X_te))
    return np.column_stack(preds)

# --- D3 Spatial: Mean + Median Error (5-Fold CV & Holdout) ---
X_d3 = np.load(d3_dir / "csi_indoor_loc_X.npy", allow_pickle=True)
y_d3 = np.load(d3_dir / "csi_indoor_loc_y.npy", allow_pickle=True).astype(np.float32)
if y_d3.ndim == 1:
    y_d3 = y_d3.reshape(-1, 1)
F_d3 = extract_features(X_d3, normalize_win=True)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_errs = np.zeros(len(y_d3), dtype=np.float32)
for tr, te in kf.split(F_d3):
    pred_te = fit_pred_multi_hgb(F_d3[tr], y_d3[tr], F_d3[te])
    oof_errs[te] = np.linalg.norm(pred_te - y_d3[te], axis=1)

X_tr_h, X_te_h, y_tr_h, y_te_h = train_test_split(F_d3, y_d3, test_size=0.15, random_state=42)
pred_h = fit_pred_multi_hgb(X_tr_h, y_tr_h, X_te_h)
hold_errs = np.linalg.norm(pred_h - y_te_h, axis=1)

d3_stats = {
    "n_total": int(len(y_d3)),
    "cv5_mean_m": round(float(np.mean(oof_errs)), 4),
    "cv5_median_m": round(float(np.median(oof_errs)), 4),
    "holdout_n": int(len(y_te_h)),
    "holdout_mean_m": round(float(np.mean(hold_errs)), 4),
    "holdout_median_m": round(float(np.median(hold_errs)), 4),
}

# --- D1 & D2 Consistent (n, acc, macro_f1) ---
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

skf1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
d1_s_acc, d1_s_f1 = [], []
for tr, te in skf1.split(F_d1, y_d1):
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)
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

clf_c = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=12, random_state=42)
clf_c.fit(F_d1[tr_idx], y_d1[tr_idx])
probs_c = clf_c.predict_proba(F_d1[te_idx])
pred_c5 = clf_c.classes_[np.argmax(smooth_probs(probs_c, win=5), axis=1)]

ix = np.load(d2_dir / "intel_respiratory_X.npy", allow_pickle=True)
iy = np.load(d2_dir / "intel_respiratory_y.npy", allow_pickle=True)
nx = np.load(d2_dir / "nist_breathesmart_X.npy", allow_pickle=True)
ny = np.load(d2_dir / "nist_breathesmart_y.npy", allow_pickle=True)
if iy.ndim > 1: iy = iy.argmax(axis=1)
if ny.ndim > 1: ny = ny.argmax(axis=1)
X_d2 = np.concatenate([ix, nx], axis=0)
y_d2 = np.concatenate([iy.astype(str), ny.astype(str)], axis=0)
F_d2 = extract_features(X_d2, normalize_win=True)

skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
d2_acc, d2_f1 = [], []
for tr, te in skf2.split(F_d2, y_d2):
    clf2 = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=42)
    clf2.fit(F_d2[tr], y_d2[tr])
    p2 = clf2.predict(F_d2[te])
    d2_acc.append(accuracy_score(y_d2[te], p2))
    d2_f1.append(f1_score(y_d2[te], p2, average="macro", zero_division=0))

summary = {
    "D1_stratified_5fold": {"n": int(len(y_d1)), "acc": round(float(np.mean(d1_s_acc)), 4), "macro_f1": round(float(np.mean(d1_s_f1)), 4)},
    "D1_contiguous_persrc_w5": {"n_test": int(len(te_idx)), "n_total": int(len(y_d1)), "acc": round(float(accuracy_score(y_d1[te_idx], pred_c5)), 4), "macro_f1": round(float(f1_score(y_d1[te_idx], pred_c5, average="macro", zero_division=0)), 4)},
    "D2_physiological_5fold": {"n": int(len(y_d2)), "acc": round(float(np.mean(d2_acc)), 4), "macro_f1": round(float(np.mean(d2_f1)), 4)},
    "D3_spatial": d3_stats,
}
out = root / "results_d1_d2_d3_median_paired.json"
out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\n" + "=" * 92)
print(f"D1 Stratified (5-fold)  | n={len(y_d1):4d} | acc={summary['D1_stratified_5fold']['acc']:.4f} | macro_f1={summary['D1_stratified_5fold']['macro_f1']:.4f}")
print(f"D1 Contiguous (w=5)     | n_test={len(te_idx):3d} (tot={len(y_d1)}) | acc={summary['D1_contiguous_persrc_w5']['acc']:.4f} | macro_f1={summary['D1_contiguous_persrc_w5']['macro_f1']:.4f}")
print(f"D2 Physiological (5-fold)| n={len(y_d2):4d} | acc={summary['D2_physiological_5fold']['acc']:.4f} | macro_f1={summary['D2_physiological_5fold']['macro_f1']:.4f}")
print(f"D3 Spatial (OOF 5-fold)   | n={len(y_d3):4d} | mean={d3_stats['cv5_mean_m']:.4f} m | median={d3_stats['cv5_median_m']:.4f} m")
print(f"D3 Spatial (Holdout 15%)  | n={len(y_te_h):4d} | mean={d3_stats['holdout_mean_m']:.4f} m | median={d3_stats['holdout_median_m']:.4f} m")
print("=" * 92)
print("Saved ->", out)
