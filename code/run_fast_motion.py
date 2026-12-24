import time
from collections import deque
import joblib
import numpy as np
import serial
from csi_ml_pipeline import extract_window_features, parse_csi_line

bundle = joblib.load("models/csi_rf_model.joblib")
clf = bundle["model"]
win_size = bundle["window"]

ser = serial.Serial("COM12", 921600, timeout=0.05)
amp_buf = deque(maxlen=win_size)
rssi_buf = deque(maxlen=win_size)

def read_window():
    while len(amp_buf) < win_size:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        parsed = parse_csi_line(line)
        if parsed is None or parsed[1] < -80:
            continue
        _, rssi, amp = parsed
        amp_buf.append(amp)
        rssi_buf.append(float(rssi))
    while True:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        parsed = parse_csi_line(line)
        if parsed is not None and parsed[1] >= -80:
            _, rssi, amp = parsed
            amp_buf.append(amp)
            rssi_buf.append(float(rssi))
            break
    arr = np.array(amp_buf, dtype=np.float32)
    rarr = np.array(rssi_buf, dtype=np.float32)
    diffs = np.abs(np.diff(arr, axis=0))
    raw_delta = float(np.mean(diffs))
    peak_delta = float(np.max(diffs))
    rssi_swing = float(np.max(rarr) - np.min(rarr))
    feat = extract_window_features(arr, rarr).reshape(1, -1)
    probs = clf.predict_proba(feat)[0]
    m_prob = float(probs[list(clf.classes_).index("motion")]) if "motion" in clf.classes_ else float(np.max(probs))
    # Prioritize direct CSI & RSSI change over noisy ~0.50 RF probabilities
    ml_boost = max(0.0, (m_prob - 0.50) * 0.4)
    score = ml_boost + 0.16 * raw_delta + 0.04 * peak_delta + 0.05 * rssi_swing
    return score, raw_delta, peak_delta, rssi_swing, int(rarr[-1])

print("[CAL] Keep hands away from TX-RX and TX for 6 seconds...")
cal_scores = []
t0 = time.time()
quiet_hold = 0
HOLD_WINDOWS = 2

try:
    while time.time() - t0 < 6.0:
        sc, _, _, _, _ = read_window()
        cal_scores.append(sc)
    base_score = float(np.percentile(cal_scores, 90)) if cal_scores else 0.35
    for _ in range(2):
        read_window()
    print(f"[CAL] Quiet P90={base_score:.2f}. Test 10 hand moves between TX & RX or near TX vs. 10 still intervals.")
    while True:
        sc, rd, pd, sw, rssi = read_window()
        thresh = max(0.45, base_score + 0.22)
        if sc >= thresh:
            label = "motion"
            quiet_hold = HOLD_WINDOWS
        else:
            if quiet_hold > 0:
                quiet_hold -= 1
                label = "motion"
            else:
                label = "empty"
                base_score = 0.94 * base_score + 0.06 * min(sc, thresh)
        print(f"[FAST] {label:<8} | Sc:{sc:.2f} Thr:{thresh:.2f} | Rd:{rd:5.2f} Pk:{pd:5.2f} | Sw:{sw:4.1f}dB | RSSI:{rssi}")
except KeyboardInterrupt:
    print("\n[STOPPED]")
finally:
    ser.close()
