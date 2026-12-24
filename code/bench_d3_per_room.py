import os
import re
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D3_DIR = os.path.join(BASE_DIR, "data_processed", "domain3_spatial")


def extract_spatial_features(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)  # (N, T, S)
    if x.ndim == 2:
        x = x[:, None, :]
    mean_t = x.mean(axis=1)
    std_t = x.std(axis=1) + 1e-6
    p10 = np.percentile(x, 10, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p90 = np.percentile(x, 90, axis=1)
    iqr = (np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)) + 1e-6

    dt1 = np.diff(x, axis=1) if x.shape[1] > 1 else np.zeros_like(x[:, :1, :])
    dt1_rms = np.sqrt((dt1 ** 2).mean(axis=1) + 1e-12)

    norm = (x - mean_t[:, None, :]) / std_t[:, None, :]
    n_bins = min(16, max(1, norm.shape[1] // 2 + 1))
    fft_low = np.abs(np.fft.rfft(norm, axis=1))[:, :n_bins, :].mean(axis=1)

    sub_spread = x.std(axis=2)
    spread_stats = np.stack([
        sub_spread.mean(axis=1),
        sub_spread.std(axis=1),
        np.percentile(sub_spread, 90, axis=1) - np.percentile(sub_spread, 10, axis=1),
    ], axis=1)

    feats = np.concatenate([
        mean_t, std_t, p10, p50, p90, iqr,
        np.log(dt1_rms + 1e-6), np.log1p(fft_low), spread_stats,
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
        feats = extract_spatial_features(X[:n])
        for i in range(n):
            val = y[i].item() if hasattr(y[i], "item") else y[i]
            r, px, py, ok = parse_d3_label(val)
            Xs.append(feats[i])
            coords.append([px, py])
            rooms.append(r)
            valid_xy.append(ok)

    X = np.asarray(Xs, dtype=np.float32)
    Y = np.asarray(coords, dtype=np.float32)
    rooms_arr = np.asarray(rooms)
    uniq_rooms = sorted(set(rooms))
    R = np.asarray([uniq_rooms.index(r) for r in rooms], dtype=np.int64)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_te = max(1, int(round(0.15 * len(X))))
    te, tr = perm[:n_te], perm[n_te:]

    # Room classification
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42)
    clf.fit(X[tr], R[tr])
    r_pred = clf.predict(X[te])
    print(f"[D3 Room Clf] acc={accuracy_score(R[te], r_pred):.3f} | macro_f1={f1_score(R[te], r_pred, average='macro'):.3f}")

    # Joint 2D XY regression (RF)
    rf_joint = RandomForestRegressor(n_estimators=250, n_jobs=-1, random_state=42).fit(X[tr], Y[tr])
    err_joint = np.linalg.norm(rf_joint.predict(X[te]) - Y[te], axis=1)
    print(f"[D3 Joint XY RF] mean={err_joint.mean():.3f} m | median={np.median(err_joint):.3f} m")
    for tol in (1.0, 2.0, 3.0):
        print(f"  Joint within +/-{tol:.1f} m: {(err_joint <= tol).mean():.3f}")

    # Per-room 2D XY regression (RF)
    pred_per_room = np.zeros_like(Y[te])
    for r_idx, r_name in enumerate(uniq_rooms):
        tr_m = tr[R[tr] == r_idx]
        te_mask_local = R[te] == r_idx
        if len(tr_m) >= 5 and te_mask_local.sum() > 0:
            rf_r = RandomForestRegressor(n_estimators=250, n_jobs=-1, random_state=42).fit(X[tr_m], Y[tr_m])
            pred_per_room[te_mask_local] = rf_r.predict(X[te][te_mask_local])
            err_r = np.linalg.norm(pred_per_room[te_mask_local] - Y[te][te_mask_local], axis=1)
            print(f"  Room '{r_name}' (n_test={te_mask_local.sum()}): mean={err_r.mean():.3f} m | median={np.median(err_r):.3f} m")
        elif te_mask_local.sum() > 0:
            pred_per_room[te_mask_local] = rf_joint.predict(X[te][te_mask_local])

    err_pr = np.linalg.norm(pred_per_room - Y[te], axis=1)
    print(f"[D3 Per-Room XY RF] mean={err_pr.mean():.3f} m | median={np.median(err_pr):.3f} m")
    for tol in (1.0, 2.0, 3.0):
        print(f"  Per-room within +/-{tol:.1f} m: {(err_pr <= tol).mean():.3f}")


if __name__ == "__main__":
    main()
