import argparse
import csv
import glob
import os
import re
import sys
import time
from collections import deque

import joblib
import numpy as np
import serial
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

CSI_PATTERN = re.compile(r"CSI_DATA,(-?\d+),(-?\d+),(\d+),\[([-\d,]+)\]")
NUM_SUB = 64


def parse_csi_line(line: str):
    match = CSI_PATTERN.search(line)
    if not match:
        return None
    ts_us = int(match.group(1))
    rssi = int(match.group(2))
    length = int(match.group(3))
    raw_vals = np.fromstring(match.group(4), dtype=np.int8, sep=",")
    if len(raw_vals) != length or length < 4:
        return None
    imag = raw_vals[0::2].astype(np.float32)
    real = raw_vals[1::2].astype(np.float32)
    amp = np.sqrt(real**2 + imag**2)
    if len(amp) >= NUM_SUB:
        amp = amp[:NUM_SUB]
    else:
        amp = np.pad(amp, (0, NUM_SUB - len(amp)))
    return ts_us, rssi, amp


def extract_window_features(amp_window: np.ndarray, rssi_window: np.ndarray) -> np.ndarray:
    """
    amp_window shape: (W, NUM_SUB)
    Extracts time-domain, inter-frame Doppler delta, and spectral features.
    """
    # Normalize each packet across subcarriers to reduce AGC gain drift
    norm_amp = amp_window / (np.linalg.norm(amp_window, axis=1, keepdims=True) + 1e-6)

    sub_mean = np.mean(norm_amp, axis=0)
    sub_std = np.std(norm_amp, axis=0)
    sub_iqr = np.percentile(norm_amp, 75, axis=0) - np.percentile(norm_amp, 25, axis=0)

    # First-order temporal difference (motion / Doppler sensitivity)
    diff = np.diff(norm_amp, axis=0)
    diff_rms = np.sqrt(np.mean(diff**2, axis=0))
    diff_max = np.max(np.abs(diff), axis=0)

    # Low-frequency breathing/gait FFT energy across time per subcarrier (1-15 Hz bins)
    fft_mag = np.abs(np.fft.rfft(norm_amp - np.mean(norm_amp, axis=0), axis=0))
    low_band = np.mean(fft_mag[1:8, :], axis=0)
    mid_band = np.mean(fft_mag[2:, :], axis=0)

    rssi_feats = np.array(
        [np.mean(rssi_window), np.std(rssi_window)], dtype=np.float32
    )
    return np.concatenate(
        [sub_mean, sub_std, sub_iqr, diff_rms, diff_max, low_band, mid_band, rssi_feats]
    )


def cmd_collect(args):
    os.makedirs("data", exist_ok=True)
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join("data", f"{args.label}_{timestamp_str}.csv")

    ser = serial.Serial(args.port, args.baud, timeout=0.05)
    print(f"[COLLECT] Recording label='{args.label}' for {args.duration}s -> {out_path}")
    print("[COLLECT] Starting in 3 seconds... Position yourself now.")
    time.sleep(3)
    ser.reset_input_buffer()

    start_t = time.time()
    count = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["label", "ts_us", "rssi"] + [f"sub_{i}" for i in range(NUM_SUB)]
        writer.writerow(header)

        while (time.time() - start_t) < args.duration:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            parsed = parse_csi_line(line)
            if parsed is None or parsed[1] < -70:
                continue
            ts_us, rssi, amp = parsed
            writer.writerow([args.label, ts_us, rssi] + amp.tolist())
            count += 1
            if count % 100 == 0:
                elapsed = time.time() - start_t
                print(f"  Captured {count} packets ({elapsed:.1f}/{args.duration}s)")

    ser.close()
    print(f"[DONE] Saved {count} packets to {out_path}")


def cmd_train(args):
    files = sorted(glob.glob(os.path.join("data", "*.csv")))
    if not files:
        print("[ERROR] No CSV files found in data/. Run 'collect' first.")
        sys.exit(1)

    X, y = [], []
    step = max(1, args.window // 4)

    for path in files:
        amps, rssis, labels = [], [], []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if len(row) < 3 + NUM_SUB:
                    continue
                labels.append(row[0])
                rssis.append(float(row[2]))
                amps.append([float(v) for v in row[3 : 3 + NUM_SUB]])

        if len(amps) < args.window:
            print(f"[WARN] Skipping {path} (only {len(amps)} packets < window {args.window})")
            continue

        amp_arr = np.array(amps, dtype=np.float32)
        rssi_arr = np.array(rssis, dtype=np.float32)
        label_name = labels[0]

        for start in range(0, len(amp_arr) - args.window + 1, step):
            feat = extract_window_features(
                amp_arr[start : start + args.window],
                rssi_arr[start : start + args.window],
            )
            X.append(feat)
            y.append(label_name)

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print(f"[ERROR] Need at least 2 distinct activity labels to train. Found: {unique_classes}")
        sys.exit(1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    print("\n=== Validation Classification Report ===")
    print(classification_report(y_test, preds))

    os.makedirs("models", exist_ok=True)
    model_bundle = {"model": clf, "window": args.window, "classes": clf.classes_.tolist()}
    joblib.dump(model_bundle, args.model_out)
    print(f"[DONE] Saved trained model to {args.model_out}")


def cmd_predict(args):
    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found at {args.model}. Run 'train' first.")
        sys.exit(1)

    bundle = joblib.load(args.model)
    clf = bundle["model"]
    win_size = bundle["window"]

    ser = serial.Serial(args.port, args.baud, timeout=0.05)
    amp_buf = deque(maxlen=win_size)
    rssi_buf = deque(maxlen=win_size)

    print(f"[PREDICT] Live inference started on {args.port} (window={win_size} packets)...")
    pkt_counter = 0
    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            parsed = parse_csi_line(line)
            if parsed is None or parsed[1] < -70:
                continue

            _, rssi, amp = parsed
            amp_buf.append(amp)
            rssi_buf.append(float(rssi))
            pkt_counter += 1

            if len(amp_buf) == win_size and pkt_counter % 1 == 0:
                feat = extract_window_features(
                    np.array(amp_buf, dtype=np.float32),
                    np.array(rssi_buf, dtype=np.float32),
                ).reshape(1, -1)
                probs = clf.predict_proba(feat)[0]
                best_idx = int(np.argmax(probs))
                pred_label = clf.classes_[best_idx]
                conf = probs[best_idx] * 100.0
                print(f"[LIVE] Activity: {pred_label:<14} | Confidence: {conf:5.1f}% | RSSI: {rssi} dBm")
    except KeyboardInterrupt:
        print("\n[INFO] Stopped live prediction.")
    finally:
        ser.close()


def main():
    parser = argparse.ArgumentParser(description="Wi-Fi CSI Dataset Collector & ML Classifier")
    sub = parser.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Record labeled CSI session from serial")
    p_col.add_argument("--port", required=True, help="COM port of RX ESP32-S3 (e.g., COM5)")
    p_col.add_argument("--baud", type=int, default=921600)
    p_col.add_argument("--label", required=True, help="Class label (e.g., empty, walking, sitting)")
    p_col.add_argument("--duration", type=int, default=30, help="Recording duration in seconds")
    p_col.set_defaults(func=cmd_collect)

    p_trn = sub.add_parser("train", help="Train Random Forest classifier on collected CSVs")
    p_trn.add_argument("--window", type=int, default=100, help="Sliding window size (100 = 1.0s)")
    p_trn.add_argument("--model-out", default=os.path.join("models", "csi_rf_model.joblib"))
    p_trn.set_defaults(func=cmd_train)

    p_prd = sub.add_parser("predict", help="Run live activity inference from serial stream")
    p_prd.add_argument("--port", required=True, help="COM port of RX ESP32-S3 (e.g., COM5)")
    p_prd.add_argument("--baud", type=int, default=921600)
    p_prd.add_argument("--model", default=os.path.join("models", "csi_rf_model.joblib"))
    p_prd.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()










