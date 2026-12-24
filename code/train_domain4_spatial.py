import csv
import os
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROC_ROOT = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed"


def featurize_batch(batch_200x90: np.ndarray) -> np.ndarray:
    arr = np.asarray(batch_200x90, dtype=np.float32)
    mean_s = arr.mean(axis=1)
    std_s = arr.std(axis=1)
    diff_energy = np.mean(np.abs(np.diff(arr, axis=1)), axis=1)
    p90_p10 = np.percentile(arr, 90, axis=1) - np.percentile(arr, 10, axis=1)
    chunks = np.stack([arr[:, i * 50:(i + 1) * 50, :].mean(axis=1) for i in range(4)], axis=1).reshape(len(arr), -1)
    feats = np.concatenate([mean_s, std_s, diff_energy, p90_p10, chunks], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def euclidean_error_m(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(y_true - y_pred, axis=1)))


def main():
    d4_dir = os.path.join(PROC_ROOT, "domain3_spatial")
    m_path = os.path.join(d4_dir, "manifest.csv")
    arr = np.load(os.path.join(d4_dir, "csi_indoor_loc_X.npy"), mmap_mode="r")

    with open(m_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    idxs, coords, groups = [], [], []
    for i, r in enumerate(rows):
        if i >= len(arr):
            break
        try:
            x = float(r.get("x_m", ""))
            y = float(r.get("y_m", ""))
        except ValueError:
            continue
        idxs.append(i)
        coords.append((x, y))
        groups.append(f"{r.get('room_type', '')}::{r.get('source_file', '')}")

    X_feat = featurize_batch(arr[idxs])
    Y_xy = np.array(coords, dtype=np.float32)

    unique_groups = sorted(set(groups))
    if len(unique_groups) >= 6:
        rng = np.random.default_rng(42)
        shuffled = list(unique_groups)
        rng.shuffle(shuffled)
        n_test = max(1, int(0.15 * len(shuffled)))
        n_val = max(1, int(0.15 * len(shuffled)))
        test_g = set(shuffled[:n_test])
        val_g = set(shuffled[n_test:n_test + n_val])

        tr_m = np.array([g not in test_g and g not in val_g for g in groups])
        va_m = np.array([g in val_g for g in groups])
        te_m = np.array([g in test_g for g in groups])
        splits = {
            "train": (X_feat[tr_m], Y_xy[tr_m]),
            "val": (X_feat[va_m], Y_xy[va_m]),
            "test": (X_feat[te_m], Y_xy[te_m]),
        }
    else:
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_feat, Y_xy, test_size=0.30, random_state=42)
        X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)
        splits = {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te)}

    reg = make_pipeline(
        StandardScaler(),
        MultiOutputRegressor(MLPRegressor(hidden_layer_sizes=(256, 128), max_iter=100, random_state=42, early_stopping=True))
    )
    reg.fit(splits["train"][0], splits["train"][1])

    for sp in ("train", "val", "test"):
        Xs, ys = splits[sp]
        if len(ys) > 0:
            preds = reg.predict(Xs)
            err_m = euclidean_error_m(ys, preds)
            rmse = float(np.sqrt(mean_squared_error(ys, preds)))
            r2 = float(r2_score(ys, preds))
            print(f"  [{sp:5s}] n={len(ys):4d} | mean_euclid_err={err_m:.3f}m | rmse={rmse:.3f}m | r2={r2:.4f}")


if __name__ == "__main__":
    main()

