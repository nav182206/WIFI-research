import csv
import os
import sys
import time
import warnings
from collections import Counter, deque
from datetime import datetime
import joblib
import numpy as np
import serial
from csi_ml_pipeline import extract_window_features, parse_csi_line

warnings.filterwarnings("ignore", category=RuntimeWarning)

gt_label = sys.argv[1] if len(sys.argv) > 1 else "unlabeled"

bundle = joblib.load("models/csi_rf_model.joblib")
clf = bundle["model"]
win_size = int(bundle["window"])

ser = serial.Serial("COM12", 921600, timeout=0.02)
amp_buf = deque(maxlen=win_size)
rssi_buf = deque(maxlen=win_size)

MAX_LONG = 60
long_mean_amp = deque(maxlen=MAX_LONG)
long_rssi = deque(maxlen=MAX_LONG)
long_ts = deque(maxlen=MAX_LONG)
pkt_ts = deque(maxlen=60)
rx_line_rem = ""

os.makedirs("logs", exist_ok=True)
log_path = os.path.join("logs", f"state_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

def bar(val, thr, width=16):
    ratio = max(0.0, min(1.5, val / max(thr, 1e-6)))
    filled = int(round((ratio / 1.5) * width))
    return "#" * filled + "-" * (width - filled)

def current_hz():
    if len(pkt_ts) < 2:
        return 1.0
    span = pkt_ts[-1] - pkt_ts[0]
    if span <= 1e-3:
        return 1.0
    return max(0.2, min(100.0, (len(pkt_ts) - 1) / span))

def active_long_n():
    hz = current_hz()
    return max(8, min(MAX_LONG, int(round(hz * 5.0))))

def ingest_serial():
    global rx_line_rem
    n_bytes = ser.in_waiting
    chunk = ser.read(n_bytes if n_bytes > 0 else 1)
    if not chunk:
        return 0
    text = rx_line_rem + chunk.decode("utf-8", errors="ignore")
    parts = text.splitlines(keepends=False)
    if text and not text.endswith(("\n", "\r")):
        rx_line_rem = parts.pop() if parts else ""
    else:
        rx_line_rem = ""

    added = 0
    now = time.time()
    for line in parts:
        s = line.strip()
        if not s:
            continue
        parsed = parse_csi_line(s)
        if parsed is None or parsed[1] < -80:
            continue
        _, rssi, amp = parsed
        amp_arr = np.asarray(amp, dtype=np.float32)
        amp_buf.append(amp_arr)
        rssi_buf.append(float(rssi))
        long_mean_amp.append(float(np.mean(amp_arr)))
        long_rssi.append(float(rssi))
        long_ts.append(now)
        pkt_ts.append(now)
        added += 1
    return added

def read_window():
    while len(amp_buf) < win_size:
        ingest_serial()
        time.sleep(0.005)
    while True:
        if ingest_serial() > 0:
            break
        time.sleep(0.005)

    arr = np.array(list(amp_buf)[-win_size:], dtype=np.float32)
    rarr = np.array(list(rssi_buf)[-win_size:], dtype=np.float32)
    diffs = np.abs(np.diff(arr, axis=0))
    raw_delta = float(np.mean(diffs))
    peak_delta = float(np.max(diffs))
    rssi_swing = float(np.max(rarr) - np.min(rarr))
    feat = extract_window_features(arr, rarr).reshape(1, -1)
    probs = clf.predict_proba(feat)[0]
    m_prob = float(probs[list(clf.classes_).index("motion")]) if "motion" in clf.classes_ else float(np.max(probs))
    ml_boost = max(0.0, (m_prob - 0.50) * 0.4)
    m_score = ml_boost + 0.16 * raw_delta + 0.04 * peak_delta + 0.05 * rssi_swing
    return m_score, raw_delta, peak_delta, rssi_swing, int(rarr[-1])

def presence_metrics():
    n_use = min(len(long_mean_amp), active_long_n())
    if n_use < 6:
        return 0.0, 0.0, 0.0
    a_arr = np.array(list(long_mean_amp)[-n_use:], dtype=np.float32)
    r_arr = np.array(list(long_rssi)[-n_use:], dtype=np.float32)
    t_arr = list(long_ts)[-n_use:]
    dur = max(float(t_arr[-1] - t_arr[0]), 1.0)
    dt = dur / max(len(t_arr) - 1, 1)
    sig = a_arr - np.mean(a_arr)
    freqs = np.fft.rfftfreq(len(sig), d=dt)
    mag = np.abs(np.fft.rfft(sig))
    b02_05 = float(np.sum(mag[(freqs >= 0.2) & (freqs <= 0.5)]))
    r_std = float(np.std(r_arr))
    a_std = float(np.std(a_arr))
    p_score = 0.04 * b02_05 + 0.28 * r_std + 0.50 * a_std
    return p_score, b02_05, r_std

print("[CAL] Keep room empty and still for 6 seconds...")
cal_m, cal_p = [], []
t0 = time.time()
quiet_hold = 0
HOLD_WINDOWS = 1
pres_exit_hold = 0
PRES_EXIT_WINDOWS = 2
prev_state = None
last_alert = "none"
counts = Counter()

f_log = open(log_path, "w", newline="", encoding="utf-8")
writer = csv.writer(f_log)
writer.writerow(["timestamp", "elapsed_s", "ground_truth", "state", "alert", "hz", "m_score", "m_thr", "p_score", "p_thr", "band_02_05", "rssi_std", "rssi"])

try:
    while time.time() - t0 < 6.0:
        ms, _, _, _, _ = read_window()
        cal_m.append(ms)
        if len(long_mean_amp) >= 6:
            ps, _, _ = presence_metrics()
            cal_p.append(ps)
    while len(long_mean_amp) < 6:
        read_window()

    raw_bm = float(np.percentile(cal_m, 90)) if cal_m else 0.35
    raw_bp = float(np.percentile(cal_p, 85)) if cal_p else 0.58
    base_m = min(raw_bm, 0.50)
    base_p = min(raw_bp, 0.80)
    start_run = time.time()
    print(f"[CAL] MotionBase={base_m:.2f} (raw {raw_bm:.2f}) | PresenceBase={base_p:.2f} (raw {raw_bp:.2f}) | Rate={current_hz():.1f}Hz | Logging -> {log_path}")

    while True:
        ms, rd, pd, sw, rssi = read_window()
        ps, b02_05, r_std = presence_metrics()
        hz = current_hz()
        m_thr = max(0.58, min(0.95, base_m + 0.25))
        p_thr = max(0.65, min(1.05, base_p + 0.10))

        if ms >= m_thr:
            state = "motion"
            quiet_hold = HOLD_WINDOWS
            pres_exit_hold = PRES_EXIT_WINDOWS
        elif quiet_hold > 0:
            quiet_hold -= 1
            state = "motion"
        elif ps >= p_thr:
            state = "presence"
            pres_exit_hold = PRES_EXIT_WINDOWS
        else:
            if prev_state == "presence" and pres_exit_hold > 0:
                pres_exit_hold -= 1
                state = "presence"
            else:
                state = "empty"
                base_m = 0.97 * base_m + 0.03 * min(ms, m_thr)
                base_p = 0.92 * base_p + 0.08 * min(ps, p_thr)

        alert_msg = ""
        if prev_state is not None and state != prev_state:
            alert_msg = f"{prev_state}->{state}"
            last_alert = f"{prev_state.upper()} -> {state.upper()} @ {round(time.time() - start_run, 1)}s"
        prev_state = state

        counts[state] += 1
        elapsed = round(time.time() - start_run, 2)
        ts_str = datetime.now().isoformat(timespec="seconds")
        writer.writerow([ts_str, elapsed, gt_label, state, alert_msg, round(hz, 2), round(ms, 4), round(m_thr, 4), round(ps, 4), round(p_thr, 4), round(b02_05, 3), round(r_std, 3), rssi])
        f_log.flush()

        total_w = sum(counts.values())
        sys.stdout.write(
            "\033[H\033[J"
            f"=== CSI 3-STATE LIVE VIEW ===  t={elapsed:5.1f}s  win={total_w}  rate={hz:4.1f}Hz\n"
            f"STATE : {state.upper():<8}   LAST ALERT: {last_alert}\n"
            f"MOTION: [{bar(ms, m_thr)}] {ms:.2f} / {m_thr:.2f}\n"
            f"PRES  : [{bar(ps, p_thr)}] {ps:.2f} / {p_thr:.2f}\n"
            f"B(0.2-0.5Hz): {b02_05:4.1f} | Rs(std): {r_std:4.2f} | RSSI: {rssi} dBm\n"
            f"COUNTS: empty={counts['empty']}  presence={counts['presence']}  motion={counts['motion']}\n"
            f"LOG   : {log_path} (Ctrl+C to stop)\n"
        )
        sys.stdout.flush()
except KeyboardInterrupt:
    total = sum(counts.values())
    print(f"\n[STOPPED] Saved {total} windows to {log_path}")
    for k in ["empty", "presence", "motion"]:
        pct = (100.0 * counts[k] / total) if total else 0.0
        print(f"  {k:<8}: {counts[k]} ({pct:.1f}%)")
finally:
    f_log.close()
    ser.close()
