import json
import os
import re
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D3_DIR = os.path.join(BASE_DIR, "data_processed", "domain3_spatial")
OUT_JSON = os.path.join(BASE_DIR, "results_d3_spatial.json")


def extract_d3_best_features(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, None, :]
    mean_t = x.mean(axis=1)
    std_t = x.std(axis=1) + 1e-6
    p10 = np.percentile(x, 10, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p90 = np.percentile(x, 90, axis=1)
    iqr = (np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)) + 1e-6

    dt = np.diff(x, axis=1)
    dt_rms = np.sqrt((dt ** 2).mean(axis=1) + 1e-12) if dt.shape[1] > 1 else np.zeros_like(mean_t)

    norm = (x - mean_t[:, None, :]) / std_t[:, None, :]
    n_bins = min(16, max(1, norm.shape[1] // 2 + 1))
    fft_low = np.abs(np.fft.rfft(norm, axis=1))[:, :n_bins, :].mean(axis=1)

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
        feats = extract_d3_best_features(X[:n])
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

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_te = max(1, int(round(0.15 * len(X))))
    te, tr = perm[:n_te], perm[n_te:]

    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42)
    clf.fit(X[tr], R[tr])
    r_pred = clf.predict(X[te])
    room_acc = float(accuracy_score(R[te], r_pred))
    room_f1 = float(f1_score(R[te], r_pred, average="macro"))

    rx = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42).fit(X[tr], Y[tr, 0])
    ry = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42).fit(X[tr], Y[tr, 1])
    pred_hgb = np.stack([rx.predict(X[te]), ry.predict(X[te])], axis=1)
    err_hgb = np.linalg.norm(pred_hgb - Y[te], axis=1)

    rf = RandomForestRegressor(n_estimators=250, n_jobs=-1, random_state=42).fit(X[tr], Y[tr])
    pred_rf = rf.predict(X[te])
    err_rf = np.linalg.norm(pred_rf - Y[te], axis=1)

    summary = {
        "samples_total": int(len(X)),
        "samples_test": int(len(te)),
        "rooms": uniq_rooms,
        "room_clf": {"acc": round(room_acc, 4), "macro_f1": round(room_f1, 4)},
        "xy_hgb": {
            "mean_err_m": round(float(err_hgb.mean()), 3),
            "median_err_m": round(float(np.median(err_hgb)), 3),
            "rmse_m": round(float(root_mean_squared_error(Y[te], pred_hgb)), 3),
            "mae_xy_m": round(float(mean_absolute_error(Y[te], pred_hgb)), 3),
        },
        "xy_rf": {
            "mean_err_m": round(float(err_rf.mean()), 3),
            "median_err_m": round(float(np.median(err_rf)), 3),
            "rmse_m": round(float(root_mean_squared_error(Y[te], pred_rf)), 3),
            "mae_xy_m": round(float(mean_absolute_error(Y[te], pred_rf)), 3),
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
