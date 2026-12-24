import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold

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

all_results = {"D1_activity": {}, "D2_physiological": {}, "D3_spatial": {}}

# --- D1: Activity Recognition ---
bx = np.load(d1_dir / "buet_esp32s3_X.npy", allow_pickle=True)
by_raw = np.load(d1_dir / "buet_esp32s3_y.npy", allow_pickle=True)
hx = np.load(d1_dir / "hf_office_csi_X.npy", allow_pickle=True)
hy_raw = np.load(d1_dir / "hf_office_csi_y.npy", allow_pickle=True)

by_c = np.array([map_canonical_activity(v) for v in by_raw], dtype=object)
hy_c = np.array([map_canonical_activity(v) for v in hy_raw], dtype=object)
b_mask = np.array([v is not None for v in by_c])
h_mask = np.array([v is not None for v in hy_c])

X_d1 = np.concatenate([bx[b_mask], hx[h_mask]], axis=0)
y_d1 = np.concatenate([by_c[b_mask].astype(str), hy_c[h_mask].astype(str)], axis=0)
src_d1 = np.array(["buet"] * int(b_mask.sum()) + ["hf"] * int(h_mask.sum()))
F_d1 = extract_features(X_d1, normalize_win=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
strat_accs, strat_f1s = [], []
for tr, te in skf.split(F_d1, y_d1):
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, random_state=42)
    clf.fit(F_d1[tr], y_d1[tr])
    pred = clf.predict(F_d1[te])
    strat_accs.append(accuracy_score(y_d1[te], pred))
    strat_f1s.append(f1_score(y_d1[te], pred, average="macro", zero_division=0))

all_results["D1_activity"]["stratified_5fold"] = {
    "n_windows": int(len(y_d1)),
    "acc_mean": round(float(np.mean(strat_accs)), 4),
    "acc_std": round(float(np.std(strat_accs)), 4),
    "macro_f1_mean": round(float(np.mean(strat_f1s)), 4),
}

tr_idx, te_idx = [], []
for s in np.unique(src_d1):
    idxs = np.where(src_d1 == s)[0]
    sp = int(len(idxs) * 0.8)
    tr_idx.extend(idxs[:sp].tolist())
    te_idx.extend(idxs[sp:].tolist())
tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)

clf_c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=12, random_state=42)
clf_c.fit(F_d1[tr_idx], y_d1[tr_idx])
probs_c = clf_c.predict_proba(F_d1[te_idx])
for w in [1, 5, 9]:
    pred_w = clf_c.classes_[np.argmax(smooth_probs(probs_c, win=w), axis=1)]
    all_results["D1_activity"][f"contiguous_per_source_w{w}"] = {
        "n_test": int(len(te_idx)),
        "acc": round(float(accuracy_score(y_d1[te_idx], pred_w)), 4),
        "macro_f1": round(float(f1_score(y_d1[te_idx], pred_w, average="macro", zero_division=0)), 4),
    }

# --- D2: Physiological / Respiratory ---
ix = np.load(d2_dir / "intel_respiratory_X.npy", allow_pickle=True)
iy = np.load(d2_dir / "intel_respiratory_y.npy", allow_pickle=True)
nx = np.load(d2_dir / "nist_breathesmart_X.npy", allow_pickle=True)
ny = np.load(d2_dir / "nist_breathesmart_y.npy", allow_pickle=True)
if iy.ndim > 1:
    iy = iy.argmax(axis=1)
if ny.ndim > 1:
    ny = ny.argmax(axis=1)

X_d2 = np.concatenate([ix, nx], axis=0)
y_d2 = np.concatenate([iy.astype(str), ny.astype(str)], axis=0)
F_d2 = extract_features(X_d2, normalize_win=True)

skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
d2_accs, d2_f1s = [], []
for tr, te in skf2.split(F_d2, y_d2):
    clf2 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)
    clf2.fit(F_d2[tr], y_d2[tr])
    pred2 = clf2.predict(F_d2[te])
    d2_accs.append(accuracy_score(y_d2[te], pred2))
    d2_f1s.append(f1_score(y_d2[te], pred2, average="macro", zero_division=0))

all_results["D2_physiological"]["stratified_5fold"] = {
    "n_windows": int(len(y_d2)),
    "acc_mean": round(float(np.mean(d2_accs)), 4),
    "acc_std": round(float(np.std(d2_accs)), 4),
    "macro_f1_mean": round(float(np.mean(d2_f1s)), 4),
}

# --- D3: Spatial Localization ---
X_d3 = np.load(d3_dir / "csi_indoor_loc_X.npy", allow_pickle=True)
y_d3 = np.load(d3_dir / "csi_indoor_loc_y.npy", allow_pickle=True).astype(np.float32)
if y_d3.ndim == 1:
    y_d3 = y_d3.reshape(-1, 1)
F_d3 = extract_features(X_d3, normalize_win=True)

kf3 = KFold(n_splits=5, shuffle=True, random_state=42)
euclid_errs, mae_errs, rmse_errs = [], [], []
for tr, te in kf3.split(F_d3):
    reg = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    reg.fit(F_d3[tr], y_d3[tr])
    pred3 = reg.predict(F_d3[te])
    if pred3.ndim == 1:
        pred3 = pred3.reshape(-1, 1)
    err_vec = np.linalg.norm(pred3 - y_d3[te], axis=1)
    euclid_errs.append(float(np.mean(err_vec)))
    mae_errs.append(float(mean_absolute_error(y_d3[te], pred3)))
    rmse_errs.append(float(np.sqrt(mean_squared_error(y_d3[te], pred3))))

all_results["D3_spatial"]["cv_5fold"] = {
    "n_windows": int(len(y_d3)),
    "target_shape": list(y_d3.shape),
    "mean_err_m": round(float(np.mean(euclid_errs)), 4),
    "std_err_m": round(float(np.std(euclid_errs)), 4),
    "mae": round(float(np.mean(mae_errs)), 4),
    "rmse": round(float(np.mean(rmse_errs)), 4),
}

out_path = root / "results_all_d1_d2_d3.json"
out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

print("\n" + "=" * 84)
print("ALL RESULTS SUMMARY — D1, D2, D3 (EXCLUDING D4)")
print("=" * 84)
print(f"D1 Stratified (5-fold, n={len(y_d1)}):  acc={all_results['D1_activity']['stratified_5fold']['acc_mean']:.4f} (+/-{all_results['D1_activity']['stratified_5fold']['acc_std']:.4f}), macro_f1={all_results['D1_activity']['stratified_5fold']['macro_f1_mean']:.4f}")
for w in [1, 5, 9]:
    d = all_results["D1_activity"][f"contiguous_per_source_w{w}"]
    print(f"D1 Contiguous (per-src w={w:2d}):       acc={d['acc']:.4f}, macro_f1={d['macro_f1']:.4f}")
print(f"D2 Physiological (5-fold, n={len(y_d2)}): acc={all_results['D2_physiological']['stratified_5fold']['acc_mean']:.4f} (+/-{all_results['D2_physiological']['stratified_5fold']['acc_std']:.4f}), macro_f1={all_results['D2_physiological']['stratified_5fold']['macro_f1_mean']:.4f}")
print(f"D3 Spatial Loc (5-fold, n={len(y_d3)}):   mean_err={all_results['D3_spatial']['cv_5fold']['mean_err_m']:.4f} m (+/-{all_results['D3_spatial']['cv_5fold']['std_err_m']:.4f} m), mae={all_results['D3_spatial']['cv_5fold']['mae']:.4f}, rmse={all_results['D3_spatial']['cv_5fold']['rmse']:.4f}")
print("=" * 84)
print("Saved ->", out_path)
