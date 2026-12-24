import csv
import glob
import os
import re
import tarfile
import numpy as np

RAW_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_raw\domain2_physiological"
OUT_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed\domain2_physiological"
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


def parse_intel_csv(fp: str) -> np.ndarray:
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        header_line = f.readline().strip()
        if not header_line:
            return None
        headers = [h.strip() for h in header_line.split(",")]
        real_idx = [i for i, h in enumerate(headers) if h.lower().startswith("real")]
        imag_idx = [i for i, h in enumerate(headers) if h.lower().startswith("imag")]

        amps = []
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                continue
            if real_idx and imag_idx and len(real_idx) == len(imag_idx):
                r_arr = np.array([vals[i] for i in real_idx if i < len(vals)], dtype=np.float32)
                im_arr = np.array([vals[i] for i in imag_idx if i < len(vals)], dtype=np.float32)
                k = min(len(r_arr), len(im_arr))
                if k > 0:
                    amps.append(np.hypot(r_arr[:k], im_arr[:k]))
            else:
                # Skip timestamp (col 0) if present
                num_vals = np.array(vals[1:] if len(vals) > 2 else vals, dtype=np.float32)
                if len(num_vals) >= 2:
                    amps.append(num_vals)
    if len(amps) < 10:
        return None
    min_k = min(len(a) for a in amps)
    return np.stack([a[:min_k] for a in amps], axis=0)


def parse_generic_numeric_file(fp: str) -> np.ndarray:
    ext = os.path.splitext(fp)[1].lower()
    try:
        if ext == ".npy":
            a = np.load(fp, allow_pickle=True)
            if np.iscomplexobj(a):
                a = np.abs(a)
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 3:
                return a.mean(axis=0)
            if a.ndim in (1, 2):
                return a
        elif ext == ".mat":
            import scipy.io as sio
            m = sio.loadmat(fp)
            for k, v in m.items():
                if k.startswith("__"):
                    continue
                arr = np.asarray(v)
                if np.iscomplexobj(arr):
                    arr = np.abs(arr)
                if arr.ndim >= 2 and arr.size >= 50:
                    arr = arr.astype(np.float32)
                    return arr[0] if arr.ndim == 3 else arr
        elif ext in (".csv", ".txt", ".dat"):
            rows = []
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    nums = []
                    for tok in re.split(r"[,\s;\t]+", line.strip()):
                        if not tok:
                            continue
                        try:
                            nums.append(float(tok))
                        except ValueError:
                            pass
                    if len(nums) >= 2:
                        rows.append(nums)
            if len(rows) >= 10:
                min_c = min(len(r) for r in rows)
                return np.array([r[:min_c] for r in rows], dtype=np.float32)
    except Exception:
        return None
    return None


manifest_rows = []
win_counter = 0

# 1. Intel Respiratory CSVs
intel_dir = os.path.join(RAW_DIR, "intel_respiratory")
intel_x, intel_y = [], []
if os.path.isdir(intel_dir):
    for fp in sorted(glob.glob(os.path.join(intel_dir, "**", "*.csv"), recursive=True)):
        seq = parse_intel_csv(fp)
        if seq is not None:
            wins = window_stream(seq)
            lbl = os.path.splitext(os.path.basename(fp))[0].split("_")[-1].lower()
            rel = os.path.relpath(fp, RAW_DIR).replace("\\", "/")
            for w in wins:
                intel_x.append(w)
                intel_y.append(lbl)
                manifest_rows.append({
                    "window_id": f"d2_intel_{win_counter:05d}",
                    "dataset": "intel_respiratory",
                    "source_file": rel,
                    "label": lbl,
                    "shape": f"{TARGET_T}x{TARGET_S}"
                })
                win_counter += 1
if intel_x:
    np.save(os.path.join(OUT_DIR, "intel_respiratory_X.npy"), np.stack(intel_x))
    np.save(os.path.join(OUT_DIR, "intel_respiratory_y.npy"), np.array(intel_y))
    print(f"[intel_respiratory] saved {len(intel_x)} windows -> shape ({len(intel_x)}, {TARGET_T}, {TARGET_S})")

# 2. NIST BreatheSmart (extract .tar.gz inside extracted/ if not yet unpacked, then parse)
nist_dir = os.path.join(RAW_DIR, "nist_breathesmart")
unpack_dir = os.path.join(nist_dir, "unpacked")
nist_x, nist_y = [], []
if os.path.isdir(nist_dir):
    tgz_files = glob.glob(os.path.join(nist_dir, "**", "*.tar.gz"), recursive=True) + glob.glob(os.path.join(nist_dir, "**", "*.tgz"), recursive=True)
    if tgz_files and not os.path.exists(unpack_dir):
        os.makedirs(unpack_dir, exist_ok=True)
        for tf_path in tgz_files:
            sub_out = os.path.join(unpack_dir, os.path.basename(tf_path).replace(".tar.gz", "").replace(".tgz", ""))
            try:
                with tarfile.open(tf_path, "r:gz") as tar:
                    tar.extractall(path=sub_out)
            except Exception:
                pass

    search_roots = [unpack_dir, os.path.join(nist_dir, "extracted")]
    seen = set()
    for sr in search_roots:
        if not os.path.isdir(sr):
            continue
        for fp in sorted(glob.glob(os.path.join(sr, "**", "*"), recursive=True)):
            if not os.path.isfile(fp) or fp in seen:
                continue
            ext = os.path.splitext(fp)[1].lower()
            if ext in (".gz", ".zip", ".docx", ".pdf", ".png", ".jpg", ".md"):
                continue
            seen.add(fp)
            seq = parse_generic_numeric_file(fp)
            if seq is not None:
                wins = window_stream(seq)
                parent_lbl = os.path.basename(os.path.dirname(fp)).lower()
                rel = os.path.relpath(fp, RAW_DIR).replace("\\", "/")
                for w in wins:
                    nist_x.append(w)
                    nist_y.append(parent_lbl)
                    manifest_rows.append({
                        "window_id": f"d2_nist_{win_counter:05d}",
                        "dataset": "nist_breathesmart",
                        "source_file": rel,
                        "label": parent_lbl,
                        "shape": f"{TARGET_T}x{TARGET_S}"
                    })
                    win_counter += 1
if nist_x:
    np.save(os.path.join(OUT_DIR, "nist_breathesmart_X.npy"), np.stack(nist_x))
    np.save(os.path.join(OUT_DIR, "nist_breathesmart_y.npy"), np.array(nist_y))
    print(f"[nist_breathesmart] saved {len(nist_x)} windows -> shape ({len(nist_x)}, {TARGET_T}, {TARGET_S})")
else:
    print("[nist_breathesmart] no numeric/MAT/CSV files parsed yet (check archive inner file format)")

manifest_path = os.path.join(OUT_DIR, "manifest.csv")
with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["window_id", "dataset", "source_file", "label", "shape"])
    writer.writeheader()
    writer.writerows(manifest_rows)

print(f"Total Domain 2 windows indexed in manifest.csv: {len(manifest_rows)}")

