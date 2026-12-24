import csv
import glob
import os
import re
import numpy as np
import scipy.io as sio

RAW_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_raw\domain3_spatial"
OUT_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed\domain3_spatial"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_T = 200
TARGET_S = 90
WIN_SIZE = 200
STRIDE = 100


def resize_window(win_2d: np.ndarray, target_t: int = TARGET_T, target_s: int = TARGET_S) -> np.ndarray:
    arr = np.asarray(win_2d, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < 2:
        return None
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)

    t_cur, s_cur = arr.shape
    if s_cur != target_s:
        x_old = np.linspace(0.0, 1.0, s_cur)
        x_new = np.linspace(0.0, 1.0, target_s)
        temp = np.empty((t_cur, target_s), dtype=np.float32)
        for i in range(t_cur):
            temp[i] = np.interp(x_new, x_old, arr[i])
        arr = temp

    if t_cur != target_t:
        t_old = np.linspace(0.0, 1.0, t_cur)
        t_new = np.linspace(0.0, 1.0, target_t)
        out = np.empty((target_t, target_s), dtype=np.float32)
        for j in range(target_s):
            out[:, j] = np.interp(t_new, t_old, arr[:, j])
        arr = out

    mean = float(arr.mean())
    std = float(arr.std())
    arr = (arr - mean) / std if std > 1e-6 else (arr - mean)
    return arr.astype(np.float32)


def extract_mat_2d(fp: str) -> np.ndarray:
    m = sio.loadmat(fp)
    candidates = []
    for k, v in m.items():
        if k.startswith("__"):
            continue
        arr = np.asarray(v)
        if np.iscomplexobj(arr):
            arr = np.abs(arr)
        if arr.size >= 10:
            candidates.append((arr.size, arr))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0][1].astype(np.float32)
    if best.ndim == 3:
        return best.mean(axis=0)
    if best.ndim == 2:
        return best
    if best.ndim == 1:
        return best[:, None]
    return None


def parse_coords_from_stem(stem: str):
    digits = re.sub(r"\D", "", stem)
    if len(digits) >= 3:
        x_val = int(digits[:-2])
        y_val = int(digits[-2:])
        return str(x_val), str(y_val)
    if len(digits) == 2:
        return str(int(digits[0])), str(int(digits[1]))
    return "", ""


manifest_rows = []
x_list, y_list = [], []
loc_dir = os.path.join(RAW_DIR, "public_localization", "csi_indoor_loc")
mat_files = sorted(glob.glob(os.path.join(loc_dir, "**", "*.mat"), recursive=True))

for idx, fp in enumerate(mat_files):
    seq = extract_mat_2d(fp)
    if seq is None:
        continue
    w = resize_window(seq)
    if w is None:
        continue

    rel = os.path.relpath(fp, RAW_DIR).replace("\\", "/")
    parts = rel.split("/")
    room_type = parts[2] if len(parts) > 3 else "unknown"
    coord_group = parts[3] if len(parts) > 4 else ""
    stem = os.path.splitext(os.path.basename(fp))[0]
    x_m, y_m = parse_coords_from_stem(stem)

    win_id = f"d4_indoor_{idx:05d}"
    label_str = f"{room_type}|x={x_m}|y={y_m}"
    x_list.append(w)
    y_list.append(label_str)
    manifest_rows.append({
        "window_id": win_id,
        "dataset": "csi_indoor_loc",
        "room_type": room_type,
        "coord_group": coord_group,
        "x_m": x_m,
        "y_m": y_m,
        "source_file": rel,
        "label": label_str,
        "shape": f"{TARGET_T}x{TARGET_S}"
    })

if x_list:
    np.save(os.path.join(OUT_DIR, "csi_indoor_loc_X.npy"), np.stack(x_list))
    np.save(os.path.join(OUT_DIR, "csi_indoor_loc_y.npy"), np.array(y_list))

manifest_path = os.path.join(OUT_DIR, "manifest.csv")
with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["window_id", "dataset", "room_type", "coord_group", "x_m", "y_m", "source_file", "label", "shape"]
    )
    writer.writeheader()
    writer.writerows(manifest_rows)

print(f"[csi_indoor_loc] saved {len(x_list)} windows -> shape ({len(x_list)}, {TARGET_T}, {TARGET_S})")
print(f"Total Domain 3 windows indexed in manifest.csv: {len(manifest_rows)}")

