import os
import re
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D3_DIR = os.path.join(BASE_DIR, "data_processed", "domain3_spatial")


def extract_d3_compact_features(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    mean_t = x.mean(axis=1)
    std_t = x.std(axis=1) + 1e-6
    p10 = np.percentile(x, 10, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p90 = np.percentile(x, 90, axis=1)
    iqr = (np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)) + 1e-6

    dt = np.diff(x, axis=1)
    dt_rms = np.sqrt((dt ** 2).mean(axis=1) + 1e-12)

    norm = (x - mean_t[:, None, :]) / std_t[:, None, :]
    fft_low = np.abs(np.fft.rfft(norm, axis=1))[:, 1:13, :].mean(axis=1)

    feats = np.concatenate([
        mean_t, std_t, p10, p50, p90, iqr,
        np.log(dt_rms + 1e-6), np.log1p(fft_low),
    ], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def parse_d3_label(s: str):
    txt = str(s).strip()
    parts = [p.strip() for p in txt.split("|")]
    room = parts[0] if parts else "unknown"
    mx = re.search(r"x\s*=\s*([-+]?\d*\.?\d+)", txt, flags=re.I)
    my = re.search(r"y\s*=\s*([-+]?\d*\.?\d+)", txt, flags=re.I)
    if mx and my:
        return room, float(mx.group(1)), float(my.group(1))
    return room, 0.0, 0.0


def main():
    t0 = time.time()
    Xs, coords, rooms = [], [], []
    for fname in sorted(os.listdir(D3_DIR)):
        if not fname.endswith("_X.npy"):
            continue
        yp = os.path.join(D3_DIR, fname[:-6] + "_y.npy")
        if not os.path.exists(yp):
            continue
        X = np.load(os.path.join(D3_DIR, fname), mmap_mode="r")
        y = np.load(yp, mmap_mode="r")
        n = min(len(X), len(y))
        feats = extract_d3_compact_features(X[:n])
        for i in range(n):
            val = y[i].item() if hasattr(y[i], "item") else y[i]
            r, px, py = parse_d3_label(val)
            Xs.append(feats[i])
            coords.append([px, py])
            rooms.append(r)

    X = np.asarray(Xs, dtype=np.float32)
    Y = np.asarray(coords, dtype=np.float32)
    uniq_rooms = sorted(set(rooms))
    R = np.asarray([uniq_rooms.index(r) for r in rooms], dtype=np.int64)
    print(f"Loaded {len(X)} samples in {time.time() - t0:.1f}s")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    room_accs, rf_means, rf_meds, hgb_means, hgb_meds = [], [], [], [], []

    for fold, (tr, va) in enumerate(kf.split(X), 1):
        f_t0 = time.time()
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=8, random_state=42).fit(X[tr], R[tr])
        r_acc = accuracy_score(R[va], clf.predict(X[va]))
        room_accs.append(r_acc)

        rf = RandomForestRegressor(n_estimators=100, max_depth=16, n_jobs=-1, random_state=42).fit(X[tr], Y[tr])
        err_rf = np.linalg.norm(rf.predict(X[va]) - Y[va], axis=1)
        rf_means.append(err_rf.mean())
        rf_meds.append(np.median(err_rf))

        rx = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=8, random_state=42).fit(X[tr], Y[tr, 0])
        ry = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=8, random_state=42).fit(X[tr], Y[tr, 1])
        pred_hgb = np.stack([rx.predict(X[va]), ry.predict(X[va])], axis=1)
        err_hgb = np.linalg.norm(pred_hgb - Y[va], axis=1)
        hgb_means.append(err_hgb.mean())
        hgb_meds.append(np.median(err_hgb))

        print(f"Fold {fold}/5 ({time.time() - f_t0:.1f}s) -> room_acc={r_acc:.3f} | RF={err_rf.mean():.3f}m | HGB={err_hgb.mean():.3f}m")

    print(f"\n5-Fold Room Acc: {np.mean(room_accs):.3f} +/- {np.std(room_accs):.3f}")
    print(f"5-Fold RF XY:   mean={np.mean(rf_means):.3f} +/- {np.std(rf_means):.3f} m | median={np.median(rf_meds):.3f} m")
    print(f"5-Fold HGB XY:  mean={np.mean(hgb_means):.3f} +/- {np.std(hgb_means):.3f} m | median={np.median(hgb_meds):.3f} m")


if __name__ == "__main__":
    main()
