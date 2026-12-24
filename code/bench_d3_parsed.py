import os
import re
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D3_DIR = os.path.join(BASE_DIR, "data_processed", "domain3_spatial")


def extract_rf_features(arr: np.ndarray) -> np.ndarray:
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
        return room, float(mx.group(1)), float(my.group(1)), True
    return room, 0.0, 0.0, False


def main():
    Xs, coords, rooms, valid_xy = [], [], [], []
    for fname in sorted(os.listdir(D3_DIR)):
        if not fname.endswith("_X.npy"):
            continue
        yp = os.path.join(D3_DIR, fname[:-6] + "_y.npy")
        if not os.path.exists(yp):
            continue
        X = np.load(os.path.join(D3_DIR, fname), mmap_mode="r")
        y = np.load(yp, mmap_mode="r")
        n = min(len(X), len(y))
        feats = extract_rf_features(X[:n])
        for i in range(n):
            val = y[i].item() if hasattr(y[i], "item") else y[i]
            r, px, py, ok = parse_d3_label(val)
            Xs.append(feats[i])
            coords.append([px, py])
            rooms.append(r)
            valid_xy.append(ok)

    X = np.asarray(Xs, dtype=np.float32)
    Y = np.asarray(coords, dtype=np.float32)
    valid_xy = np.asarray(valid_xy, dtype=bool)
    uniq_rooms = sorted(set(rooms))
    R = np.asarray([uniq_rooms.index(r) for r in rooms], dtype=np.int64)

    print(f"D3 total={len(X)}, parsed_xy={valid_xy.sum()}, rooms={uniq_rooms}")

    # Room / zone classification
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_te = max(1, int(round(0.15 * len(X))))
    te, tr = perm[:n_te], perm[n_te:]

    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=8, random_state=42)
    clf.fit(X[tr], R[tr])
    r_pred = clf.predict(X[te])
    print(f"[D3 Room Acc] acc={accuracy_score(R[te], r_pred):.3f} | macro_f1={f1_score(R[te], r_pred, average='macro'):.3f}")

    # 2D coordinate error on parsed (x, y) rows
    if valid_xy.sum() >= 20:
        v_idx = np.where(valid_xy)[0]
        p2 = rng.permutation(len(v_idx))
        n2_te = max(1, int(round(0.15 * len(v_idx))))
        te2, tr2 = v_idx[p2[:n2_te]], v_idx[p2[n2_te:]]

        rx = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=8, random_state=42).fit(X[tr2], Y[tr2, 0])
        ry = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=8, random_state=42).fit(X[tr2], Y[tr2, 1])
        pred_hgb = np.stack([rx.predict(X[te2]), ry.predict(X[te2])], axis=1)
        err_hgb = np.linalg.norm(pred_hgb - Y[te2], axis=1)

        rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42).fit(X[tr2], Y[tr2])
        err_rf = np.linalg.norm(rf.predict(X[te2]) - Y[te2], axis=1)

        print(f"[D3 XY HGB] mean_err={err_hgb.mean():.3f} m | median_err={np.median(err_hgb):.3f} m")
        print(f"[D3 XY RF]  mean_err={err_rf.mean():.3f} m | median_err={np.median(err_rf):.3f} m")


if __name__ == "__main__":
    main()
