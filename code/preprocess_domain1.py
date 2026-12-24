import csv
import glob
import os
import re
import numpy as np

RAW_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_raw\domain1_activity"
OUT_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed\domain1_activity"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_T = 200
TARGET_S = 90
WIN_SIZE = 200
STRIDE = 100


def resize_window(win_2d: np.ndarray, target_t: int = TARGET_T, target_s: int = TARGET_S) -> np.ndarray:
    """Resample (T, S) window to (target_t, target_s) and apply per-window z-score normalization."""
    arr = np.asarray(win_2d, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return None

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
    if std > 1e-6:
        arr = (arr - mean) / std
    else:
        arr = arr - mean
    return arr.astype(np.float32)


def window_stream(seq_2d: np.ndarray, win_size: int = WIN_SIZE, stride: int = STRIDE):
    n = seq_2d.shape[0]
    if n < win_size:
        w = resize_window(seq_2d)
        return [w] if w is not None else []
    windows = []
    for start in range(0, n - win_size + 1, stride):
        w = resize_window(seq_2d[start:start + win_size])
        if w is not None:
            windows.append(w)
    return windows


def infer_label_from_name(name: str) -> str:
    cleaned = os.path.splitext(os.path.basename(name))[0].lower()
    cleaned = re.sub(r"^(r\d+_|subj\d+_|s\d+_)", "", cleaned)
    cleaned = re.sub(r"(_\d+|-\d+)$", "", cleaned)
    return cleaned or "unknown"


manifest_rows = []
win_counter = 0

# 1. UT-HAR (NumPy arrays stored with .csv extension)
ut_dir = os.path.join(RAW_DIR, "ut_har")
for split in ["train", "val", "test"]:
    x_path = os.path.join(ut_dir, "data", f"X_{split}.csv")
    y_path = os.path.join(ut_dir, "label", f"y_{split}.csv")
    if os.path.exists(x_path) and os.path.exists(y_path):
        x_arr = np.load(x_path, allow_pickle=True)
        y_arr = np.load(y_path, allow_pickle=True).reshape(-1)
        proc_x = []
        proc_y = []
        for idx in range(len(x_arr)):
            w = resize_window(x_arr[idx])
            if w is not None:
                lbl = str(int(y_arr[idx])) if idx < len(y_arr) else "unknown"
                proc_x.append(w)
                proc_y.append(lbl)
                win_id = f"d1_uthar_{split}_{idx:05d}"
                manifest_rows.append({
                    "window_id": win_id,
                    "dataset": "ut_har",
                    "split": split,
                    "source_file": os.path.relpath(x_path, RAW_DIR).replace("\\", "/"),
                    "label": lbl,
                    "shape": f"{TARGET_T}x{TARGET_S}"
                })
                win_counter += 1
        if proc_x:
            np.save(os.path.join(OUT_DIR, f"ut_har_X_{split}.npy"), np.stack(proc_x))
            np.save(os.path.join(OUT_DIR, f"ut_har_y_{split}.npy"), np.array(proc_y))
            print(f"[ut_har/{split}] saved {len(proc_x)} windows -> shape ({len(proc_x)}, {TARGET_T}, {TARGET_S})")

# 2. HF Office CSI ((4, N_packets, 234) complex64 -> amplitude windows)
hf_dir = os.path.join(RAW_DIR, "hf_office_csi")
hf_files = sorted(glob.glob(os.path.join(hf_dir, "**", "*.npy"), recursive=True))
hf_x, hf_y = [], []
for fp in hf_files:
    arr = np.load(fp, allow_pickle=True)
    if np.iscomplexobj(arr):
        amp = np.abs(arr)
    else:
        amp = np.asarray(arr, dtype=np.float32)
    if amp.ndim == 3:
        # (streams, packets, subcarriers) -> (packets, subcarriers)
        seq = amp.mean(axis=0)
    elif amp.ndim == 2:
        seq = amp
    else:
        continue
    lbl = infer_label_from_name(fp)
    rel = os.path.relpath(fp, RAW_DIR).replace("\\", "/")
    for w_idx, w in enumerate(window_stream(seq)):
        hf_x.append(w)
        hf_y.append(lbl)
        manifest_rows.append({
            "window_id": f"d1_hf_{win_counter:05d}",
            "dataset": "hf_office_csi",
            "split": "unassigned",
            "source_file": rel,
            "label": lbl,
            "shape": f"{TARGET_T}x{TARGET_S}"
        })
        win_counter += 1
if hf_x:
    np.save(os.path.join(OUT_DIR, "hf_office_csi_X.npy"), np.stack(hf_x))
    np.save(os.path.join(OUT_DIR, "hf_office_csi_y.npy"), np.array(hf_y))
    print(f"[hf_office_csi] saved {len(hf_x)} windows from {len(hf_files)} files")

# 3. BUET ESP32-S3 (scan numeric CSV/NPY data files, skipping docs/code)
buet_dir = os.path.join(RAW_DIR, "buet_esp32s3")
skip_parts = {"docs", "doc", "scripts", "code", "firmware", "arduino"}
buet_x, buet_y = [], []
buet_parsed_files = 0
if os.path.isdir(buet_dir):
    for fp in sorted(glob.glob(os.path.join(buet_dir, "**", "*"), recursive=True)):
        if not os.path.isfile(fp):
            continue
        rel = os.path.relpath(fp, RAW_DIR).replace("\\", "/")
        parts_lower = {p.lower() for p in rel.split("/")}
        if parts_lower & skip_parts:
            continue
        ext = os.path.splitext(fp)[1].lower()
        seq = None
        try:
            if ext == ".npy":
                a = np.load(fp, allow_pickle=True)
                if np.iscomplexobj(a):
                    a = np.abs(a)
                a = np.asarray(a, dtype=np.float32)
                if a.ndim == 3:
                    seq = a.mean(axis=0)
                elif a.ndim == 2:
                    seq = a
            elif ext == ".csv":
                rows = []
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        nums = []
                        for tok in line.strip().replace(";", ",").split(","):
                            tok = tok.strip().strip("[]()")
                            try:
                                nums.append(float(tok))
                            except ValueError:
                                pass
                        if len(nums) >= 8:
                            rows.append(nums)
                if len(rows) >= 10:
                    min_cols = min(len(r) for r in rows)
                    seq = np.array([r[:min_cols] for r in rows], dtype=np.float32)
        except Exception:
            seq = None

        if seq is not None and seq.ndim == 2 and seq.shape[0] >= 10 and seq.shape[1] >= 4:
            wins = window_stream(seq)
            if wins:
                lbl = infer_label_from_name(fp)
                buet_parsed_files += 1
                for w in wins:
                    buet_x.append(w)
                    buet_y.append(lbl)
                    manifest_rows.append({
                        "window_id": f"d1_buet_{win_counter:05d}",
                        "dataset": "buet_esp32s3",
                        "split": "unassigned",
                        "source_file": rel,
                        "label": lbl,
                        "shape": f"{TARGET_T}x{TARGET_S}"
                    })
                    win_counter += 1

if buet_x:
    np.save(os.path.join(OUT_DIR, "buet_esp32s3_X.npy"), np.stack(buet_x))
    np.save(os.path.join(OUT_DIR, "buet_esp32s3_y.npy"), np.array(buet_y))
    print(f"[buet_esp32s3] saved {len(buet_x)} windows across {buet_parsed_files} files")
else:
    print("[buet_esp32s3] no numeric CSI matrix files matched yet (check subfolder layout if needed)")

manifest_path = os.path.join(OUT_DIR, "manifest.csv")
with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["window_id", "dataset", "split", "source_file", "label", "shape"])
    writer.writeheader()
    writer.writerows(manifest_rows)

print(f"Total Domain 1 windows indexed in manifest.csv: {len(manifest_rows)}")

