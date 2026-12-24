import ast
import os
import numpy as np
import pandas as pd
from scipy.signal import resample

SAMPLE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_raw\domain4_emotion\WeFineCSI\sample_data"
OUT_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed\domain4_emotion"
os.makedirs(OUT_DIR, exist_ok=True)

LABEL_MAP = {
    "happy": 0,
    "sad": 1,
    "neutral": 2,
    "angry": 3,
}

WINDOW_SIZE = 600
STEP_SIZE = 300
TARGET_STEPS = 200
TARGET_FEATS = 90


def extract_csi_matrix(csv_path: str) -> np.ndarray:
    df = pd.read_csv(csv_path)

    for col in ["data", "csi_data", "csi", "raw_data"]:
        if col in df.columns and df[col].dtype == object:
            parsed_rows = []
            for val in df[col].dropna():
                if isinstance(val, str):
                    arr = np.asarray(ast.literal_eval(val), dtype=np.float32).ravel()
                else:
                    arr = np.asarray(val, dtype=np.float32).ravel()
                if arr.size >= 2:
                    if arr.size % 2 == 1:
                        arr = arr[:-1]
                    amp = np.sqrt(arr[0::2] ** 2 + arr[1::2] ** 2)
                    parsed_rows.append(amp)
            if parsed_rows:
                min_len = min(r.shape[0] for r in parsed_rows)
                return np.stack([r[:min_len] for r in parsed_rows], axis=0)

    num_df = df.select_dtypes(include=[np.number])
    drop_cols = [c for c in num_df.columns if c.lower() in {"id", "index", "seq", "timestamp", "time", "rssi", "label"}]
    if drop_cols and num_df.shape[1] > len(drop_cols) + 2:
        num_df = num_df.drop(columns=drop_cols)

    vals = num_df.to_numpy(dtype=np.float32)
    if vals.shape[1] >= 4 and vals.shape[1] % 2 == 0:
        amp = np.sqrt(vals[:, 0::2] ** 2 + vals[:, 1::2] ** 2)
    else:
        amp = vals
    return amp


def to_200_by_90(window: np.ndarray) -> np.ndarray:
    if window.shape[0] != TARGET_STEPS:
        window = resample(window, TARGET_STEPS, axis=0)
    if window.shape[1] != TARGET_FEATS:
        window = resample(window, TARGET_FEATS, axis=1)

    mean = np.mean(window, axis=0, keepdims=True)
    std = np.std(window, axis=0, keepdims=True) + 1e-8
    return ((window - mean) / std).astype(np.float32)


def main():
    X_list, y_list = [], []

    for fname in sorted(os.listdir(SAMPLE_DIR)):
        if not fname.lower().endswith(".csv"):
            continue
        lower_name = fname.lower()
        label = next((idx for prefix, idx in LABEL_MAP.items() if lower_name.startswith(prefix)), None)
        if label is None:
            print(f"Skipping unrecognized label file: {fname}")
            continue

        fpath = os.path.join(SAMPLE_DIR, fname)
        amp = extract_csi_matrix(fpath)
        print(f"{fname}: raw amplitude shape = {amp.shape}")

        if amp.shape[0] < WINDOW_SIZE:
            X_list.append(to_200_by_90(amp))
            y_list.append(label)
            continue

        for start in range(0, amp.shape[0] - WINDOW_SIZE + 1, STEP_SIZE):
            win = amp[start : start + WINDOW_SIZE]
            X_list.append(to_200_by_90(win))
            y_list.append(label)

    if not X_list:
        raise RuntimeError("No CSI windows generated. Check CSV formatting.")

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=np.int64)

    out_x = os.path.join(OUT_DIR, "wifi_emotion_X.npy")
    out_y = os.path.join(OUT_DIR, "wifi_emotion_y.npy")
    np.save(out_x, X)
    np.save(out_y, y)
    print(f"Saved X: {X.shape} ({X.dtype}) -> {out_x}")
    print(f"Saved y: {y.shape} ({y.dtype}) -> {out_y}")
    print("Class counts (0=happy, 1=sad, 2=neutral, 3=angry):", np.bincount(y, minlength=4).tolist())


if __name__ == "__main__":
    main()
