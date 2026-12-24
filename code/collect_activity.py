import csv
import os
import sys
import warnings
from datetime import datetime
import numpy as np
import serial
from csi_ml_pipeline import extract_window_features, parse_csi_line

warnings.filterwarnings("ignore", category=RuntimeWarning)

if len(sys.argv) < 2:
    print("Usage: python collect_activity.py <activity_label> [note]")
    print("Labels : walking, sitting, working, sleeping, fall_down")
    sys.exit(1)

act_label = sys.argv[1].strip().lower()
note = sys.argv[2].strip().lower() if len(sys.argv) > 2 else "default"
win_size = 8

ser = serial.Serial("COM12", 921600, timeout=0.05)
amp_hist = []
rssi_hist = []

os.makedirs("data", exist_ok=True)
out_path = os.path.join("data", "activity_dataset.csv")
file_exists = os.path.exists(out_path) and os.path.getsize(out_path) > 0

f_out = open(out_path, "a", newline="", encoding="utf-8")
writer = csv.writer(f_out)
header_written = file_exists
saved = 0

print(f"[ACT-COLLECT] Label={act_label} | Note={note} | File={out_path}")
print("[ACT-COLLECT] Perform the activity naturally. Press Ctrl+C when done (~25-40 windows).")

try:
    while True:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        parsed = parse_csi_line(line)
        if parsed is None or parsed[1] < -80:
            continue
        _, rssi, amp = parsed
        amp_hist.append(np.asarray(amp, dtype=np.float32))
        rssi_hist.append(float(rssi))
        if len(amp_hist) > win_size:
            amp_hist.pop(0)
            rssi_hist.pop(0)
        if len(amp_hist) < win_size:
            continue

        arr = np.array(amp_hist, dtype=np.float32)
        rarr = np.array(rssi_hist, dtype=np.float32)
        feats = extract_window_features(arr, rarr).astype(np.float64)
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        if not header_written:
            feat_cols = [f"f{i}" for i in range(len(feats))]
            writer.writerow(["timestamp", "activity_label", "note", "rssi", *feat_cols])
            header_written = True

        ts_str = datetime.now().isoformat(timespec="seconds")
        writer.writerow([ts_str, act_label, note, int(rssi), *[round(float(x), 6) for x in feats]])
        f_out.flush()
        saved += 1
        print(f"[ACT #{saved:03d}] activity={act_label} note={note} rssi={int(rssi)} feats={len(feats)}")
except KeyboardInterrupt:
    print(f"\n[DONE] Appended {saved} windows for '{act_label}' to {out_path}")
finally:
    f_out.close()
    ser.close()
