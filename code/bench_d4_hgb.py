import os
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D4_DIR = os.path.join(BASE_DIR, "data_processed", "domain4_emotion")


def extract_d4_spectral_features(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)  # (N, T, S)
    if x.ndim == 2:
        x = x[:, None, :]
    mean_t = x.mean(axis=1)
    std_t = x.std(axis=1) + 1e-6
    p10 = np.percentile(x, 10, axis=1)
    p25 = np.percentile(x, 25, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p75 = np.percentile(x, 75, axis=1)
    p90 = np.percentile(x, 90, axis=1)
    iqr = (p75 - p25) + 1e-6

    dt1 = np.diff(x, axis=1) if x.shape[1] > 1 else np.zeros_like(x[:, :1, :])
    dt2 = np.diff(x, n=2, axis=1) if x.shape[1] > 2 else np.zeros_like(x[:, :1, :])
    dt1_rms = np.sqrt((dt1 ** 2).mean(axis=1) + 1e-12)
    dt2_rms = np.sqrt((dt2 ** 2).mean(axis=1) + 1e-12)

    norm = (x - mean_t[:, None, :]) / std_t[:, None, :]
    mag = np.abs(np.fft.rfft(norm, axis=1))
    n_bins = mag.shape[1]
    low_band = mag[:, 1:min(8, n_bins), :].mean(axis=1) if n_bins > 1 else np.zeros_like(mean_t)
    mid_band = mag[:, min(8, n_bins):min(24, n_bins), :].mean(axis=1) if n_bins > 8 else np.zeros_like(mean_t)

    feats = np.concatenate([
        mean_t, std_t, p10, p50, p90, iqr,
        np.log(dt1_rms + 1e-6), np.log(dt2_rms + 1e-6),
        np.log1p(low_band), np.log1p(mid_band),
    ], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    print("Files in D4_DIR:", sorted(os.listdir(D4_DIR)))
    sp_path = os.path.join(D4_DIR, "splits_contiguous.npz")
    x_files = [f for f in sorted(os.listdir(D4_DIR)) if f.endswith("_X.npy")]

    Xs, ys = [], []
    for xf in x_files:
        yf = xf[:-6] + "_y.npy"
        yp = os.path.join(D4_DIR, yf)
        if os.path.exists(yp):
            X = np.load(os.path.join(D4_DIR, xf), mmap_mode="r")
            y = np.load(yp, mmap_mode="r")
            n = min(len(X), len(y))
            print(f"  {xf}: X={X.shape}, y={y.shape}, n={n}")
            Xs.append(extract_d4_spectral_features(X[:n]))
            ys.extend([str(v.item() if hasattr(v, "item") else v) for v in y[:n]])

    if not Xs:
        print("No paired *_X.npy / *_y.npy files found in D4_DIR.")
        return

    X_all = np.concatenate(Xs, axis=0)
    uniq = sorted(set(ys))
    y_all = np.array([uniq.index(v) for v in ys], dtype=np.int64)
    print("Classes:", {i: c for i, c in enumerate(uniq)})
    print("Class counts:", {c: int((y_all == i).sum()) for i, c in enumerate(uniq)})

    if os.path.exists(sp_path):
        sp = np.load(sp_path)
        print("Split keys:", list(sp.keys()))
        tr, te = sp["train_idx"], sp["test_idx"]
    else:
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(X_all))
        n_te = max(1, int(round(0.2 * len(X_all))))
        te, tr = perm[:n_te], perm[n_te:]

    hgb = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_depth=6, min_samples_leaf=10, random_state=42
    ).fit(X_all[tr], y_all[tr])
    pred_hgb = hgb.predict(X_all[te])
    print(f"[D4 HGB] acc={accuracy_score(y_all[te], pred_hgb):.3f} | macro_f1={f1_score(y_all[te], pred_hgb, average='macro'):.3f}")

    et = ExtraTreesClassifier(
        n_estimators=250, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42
    ).fit(X_all[tr], y_all[tr])
    pred_et = et.predict(X_all[te])
    print(f"[D4 ET]  acc={accuracy_score(y_all[te], pred_et):.3f} | macro_f1={f1_score(y_all[te], pred_et, average='macro'):.3f}")
    print(classification_report(y_all[te], pred_hgb, target_names=uniq, zero_division=0))


if __name__ == "__main__":
    main()
