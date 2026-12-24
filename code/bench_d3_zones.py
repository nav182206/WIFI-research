import os
import re
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D3_DIR = os.path.join(BASE_DIR, "data_processed", "domain3_spatial")


def extract_d3_mp_features(arr: np.ndarray) -> np.ndarray:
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
    n_bins = min(12, max(1, norm.shape[1] // 2 + 1))
    fft_low = np.abs(np.fft.rfft(norm, axis=1))[:, 1:n_bins, :].mean(axis=1)

    # Cross-subcarrier adjacent difference (captures multipath frequency selectivity)
    sub_diff = np.diff(mean_t, axis=1) if mean_t.shape[1] > 1 else np.zeros_like(mean_t[:, :1])
    sub_diff_abs = np.abs(sub_diff)

    feats = np.concatenate([
        mean_t, std_t, p10, p50, p90, iqr,
        np.log(dt1_rms + 1e-6), np.log1p(fft_low), sub_diff_abs,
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


def make_2x2_zones(coords: np.ndarray, rooms: np.ndarray, per_room: bool = True) -> np.ndarray:
    zones = []
    if per_room:
        for r in np.unique(rooms):
            mask = rooms == r
            xy = coords[mask]
            mx_mid = np.median(xy[:, 0])
            my_mid = np.median(xy[:, 1])
            zx = (xy[:, 0] >= mx_mid).astype(int)
            zy = (xy[:, 1] >= my_mid).astype(int)
            z_id = zx * 2 + zy
            for idx_i, z in zip(np.where(mask)[0], z_id):
                zones.append((idx_i, f"{r}_Z{z}"))
        zones.sort(key=lambda t: t[0])
        labels = [z for _, z in zones]
    else:
        mx_mid = np.median(coords[:, 0])
        my_mid = np.median(coords[:, 1])
        zx = (coords[:, 0] >= mx_mid).astype(int)
        zy = (coords[:, 1] >= my_mid).astype(int)
        labels = [f"G{x_b}{y_b}" for x_b, y_b in zip(zx, zy)]
    uniq = sorted(set(labels))
    return np.array([uniq.index(v) for v in labels], dtype=np.int64)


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
        feats = extract_d3_mp_features(X[:n])
        for i in range(n):
            val = y[i].item() if hasattr(y[i], "item") else y[i]
            r, px, py = parse_d3_label(val)
            Xs.append(feats[i])
            coords.append([px, py])
            rooms.append(r)

    X = np.asarray(Xs, dtype=np.float32)
    Y = np.asarray(coords, dtype=np.float32)
    R = np.asarray(rooms)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    n_te = max(1, int(round(0.15 * len(X))))
    te, tr = perm[:n_te], perm[n_te:]

    # 1) 2D XY Regression check
    rf = RandomForestRegressor(n_estimators=250, n_jobs=-1, random_state=42).fit(X[tr], Y[tr])
    err = np.linalg.norm(rf.predict(X[te]) - Y[te], axis=1)
    print(f"[D3 XY RF + Multipath] mean={err.mean():.3f} m | median={np.median(err):.3f} m")

    # 2) Global 2x2 spatial grid classification
    zg = make_2x2_zones(Y, R, per_room=False)
    hgb_g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42).fit(X[tr], zg[tr])
    et_g = ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=42).fit(X[tr], zg[tr])
    pg = hgb_g.predict(X[te])
    peg = et_g.predict(X[te])
    print(f"[D3 Global 2x2 Zone] HGB acc={accuracy_score(zg[te], pg):.3f} (f1={f1_score(zg[te], pg, average='macro'):.3f}) | ET acc={accuracy_score(zg[te], peg):.3f} (f1={f1_score(zg[te], peg, average='macro'):.3f})")

    # 3) Per-room 2x2 zone classification
    zr = make_2x2_zones(Y, R, per_room=True)
    hgb_r = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42).fit(X[tr], zr[tr])
    et_r = ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=42).fit(X[tr], zr[tr])
    pr = hgb_r.predict(X[te])
    per = et_r.predict(X[te])
    print(f"[D3 Per-Room Zones]  HGB acc={accuracy_score(zr[te], pr):.3f} (f1={f1_score(zr[te], pr, average='macro'):.3f}) | ET acc={accuracy_score(zr[te], per):.3f} (f1={f1_score(zr[te], per, average='macro'):.3f})")


if __name__ == "__main__":
    main()
