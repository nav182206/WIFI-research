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

WALK_HOLD_SEC = 20.0
SIT_QUIET_SEC = 5.0
SLEEP_IDLE_SEC = 300.0  # 5 minutes

model_path = os.path.join("models", "activity_model.joblib")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Missing {model_path}. Run train_activity.py first.")

bundle = joblib.load(model_path)
clf = bundle["model"]
scaler = bundle["scaler"]
classes_list = [str(c) for c in clf.classes_]
has_fall_class = "fall_down" in classes_list

os.makedirs("logs", exist_ok=True)
walk_log_path = os.path.join("logs", "walking_events.csv")
sit_log_path = os.path.join("logs", "sitting_events.csv")
work_log_path = os.path.join("logs", "working_events.csv")
sleep_log_path = os.path.join("logs", "sleeping_events.csv")

def open_event_csv(path):
    is_new = not os.path.exists(path) or os.path.getsize(path) == 0
    fh = open(path, "a", newline="", encoding="utf-8")
    wr = csv.writer(fh)
    if is_new:
        wr.writerow(["timestamp", "conf", "max_step", "smooth_mean", "base_mean", "breath_std", "rssi"])
    return fh, wr

f_walk, walk_writer = open_event_csv(walk_log_path)
f_sit, sit_writer = open_event_csv(sit_log_path)
f_work, work_writer = open_event_csv(work_log_path)
f_sleep, sleep_writer = open_event_csv(sleep_log_path)

win_size = 8
ser = serial.Serial("COM12", 921600, timeout=0.05)
amp_hist = []
rssi_hist = []
base_hist = deque(maxlen=20)
step_std_hist = deque(maxlen=8)
smooth_hist = deque(maxlen=2)
pred_hist = deque(maxlen=3)
seen_counts = Counter()

walk_recorded = 0
sit_recorded = 0
work_recorded = 0
sleep_recorded = 0

start_t = time.time()
last_tick_t = start_t
walk_active_elapsed = 0.0
quiet_elapsed = 0.0
idle_sleep_elapsed = 0.0
fall_alert_until = 0.0

def window_motion(arr, rarr):
    if arr.shape[0] < 2:
        return 0.0, 1.0, 0.0, 0.0
    step_e = np.mean(np.abs(np.diff(arr, axis=0)), axis=1) + 0.25 * np.abs(np.diff(rarr))
    max_step = float(np.max(step_e))
    mean_step = float(np.mean(step_e))
    std_step = float(np.std(step_e))

    base_mean = float(np.mean(base_hist)) if len(base_hist) > 0 else mean_step
    base_mean = max(base_mean, 0.5)

    # Only update baseline during calm/moderate windows so bursts do not inflate it rapidly
    if mean_step <= 2.6:
        base_hist.append(mean_step)

    smooth_hist.append(mean_step)
    step_std_hist.append(std_step)

    smooth_mean = float(np.mean(smooth_hist))
    breath_std = float(np.mean(list(step_std_hist)[-4:]))
    return max_step, base_mean, smooth_mean, breath_std

print("[ACT-RUN] Activity recognition started on COM12. Press Ctrl+C to stop.")
try:
    while True:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        parsed = parse_csi_line(line)
        if parsed is None or parsed[1] < -85:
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
        now_t = time.time()
        dt = max(0.0, min(now_t - last_tick_t, 5.0))
        last_tick_t = now_t

        max_step, base_mean, smooth_mean, breath_std = window_motion(arr, rarr)

        feats = extract_window_features(arr, rarr).reshape(1, -1)
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        xs = scaler.transform(feats)
        probs = clf.predict_proba(xs)[0]
        prob_map = {classes_list[i]: float(probs[i]) for i in range(len(classes_list))}

        best_idx = int(np.argmax(probs))
        pred_act = classes_list[best_idx]
        conf = float(probs[best_idx])

        # Motion flags
        walk_signal = (
            (max_step >= 7.0 and smooth_mean >= max(2.8, 1.35 * base_mean))
            or (max_step >= 10.5 and smooth_mean >= 3.4)
        )
        quiet_no_action = (
            (not walk_signal)
            and (max_step < 3.0)
            and (smooth_mean <= 1.65)
            and (breath_std <= 0.95)
        )

        # 1) Walking timer (~20s sustained/accumulated walk)
        if walk_signal:
            walk_active_elapsed = min(WALK_HOLD_SEC + 4.0, walk_active_elapsed + dt)
            quiet_elapsed = 0.0
            idle_sleep_elapsed = 0.0
        else:
            walk_active_elapsed = max(0.0, walk_active_elapsed - dt * 0.5)

        # 2) Quiet sitting (5s without actions) & 5-min sleep timer (no walk/work/action for 300s)
        if not walk_signal and quiet_no_action:
            quiet_elapsed += dt
            idle_sleep_elapsed += dt
        elif not walk_signal and max_step < 5.2 and smooth_mean <= 2.3:
            # Very mild rest/minimal shift: reset 5s strict quiet sit, keep slow sleep idle if ultra-calm
            quiet_elapsed = 0.0
            if max_step < 2.5 and smooth_mean <= 1.35 and breath_std <= 0.85:
                idle_sleep_elapsed += dt * 0.5
            else:
                idle_sleep_elapsed = 0.0
        else:
            quiet_elapsed = 0.0
            idle_sleep_elapsed = 0.0

        # State selection following your exact rules
        if walk_active_elapsed >= WALK_HOLD_SEC:
            state_act = "walking"
            conf = max(conf, prob_map.get("walking", 0.5))
        elif idle_sleep_elapsed >= SLEEP_IDLE_SEC:
            state_act = "sleeping"
            conf = max(conf, prob_map.get("sleeping", 0.5))
        elif quiet_elapsed >= SIT_QUIET_SEC:
            state_act = "sitting"
            conf = max(conf, prob_map.get("sitting", 0.45))
        else:
            state_act = "working"
            conf = max(conf, prob_map.get("working", 0.45))

        pred_hist.append(state_act)
        smooth_act = Counter(pred_hist).most_common(1)[0][0]
        if walk_active_elapsed >= WALK_HOLD_SEC:
            smooth_act = "walking"
        elif idle_sleep_elapsed >= SLEEP_IDLE_SEC:
            smooth_act = "sleeping"

        trained_fall = has_fall_class and pred_act == "fall_down" and conf >= 0.75
        abrupt_spike = (max_step >= 16.5) and (max_step >= 2.6 * base_mean)
        if trained_fall or abrupt_spike:
            fall_alert_until = now_t + 3.0

        display_act = "FALL_DOWN!" if now_t < fall_alert_until else smooth_act.upper()
        seen_counts[display_act] += 1

        ts_now = datetime.now()
        row = [
            ts_now.isoformat(timespec="seconds"),
            round(conf, 3),
            round(max_step, 3),
            round(smooth_mean, 3),
            round(base_mean, 3),
            round(breath_std, 3),
            int(rssi),
        ]
        if display_act == "WALKING":
            walk_recorded += 1
            walk_writer.writerow(row)
            f_walk.flush()
        elif display_act == "SITTING":
            sit_recorded += 1
            sit_writer.writerow(row)
            f_sit.flush()
        elif display_act == "WORKING":
            work_recorded += 1
            work_writer.writerow(row)
            f_work.flush()
        elif display_act == "SLEEPING":
            sleep_recorded += 1
            sleep_writer.writerow(row)
            f_sleep.flush()

        elapsed = now_t - start_t
        ts = ts_now.strftime("%H:%M:%S")

        sys.stdout.write(
            "\033[H\033[J"
            f"=== PART 3: ACTIVITY RECOGNITION ===  t={elapsed:5.1f}s  [{ts}]\n"
            f"ACTIVITY : {display_act:<14}  CONF    : {conf:.2f}\n"
            f"SPIKE_MAX: {max_step:6.2f} (SM {smooth_mean:4.2f} / BASE {base_mean:4.2f}) RSSI: {int(rssi)} dBm\n"
            f"TIMERS   : WALK={walk_active_elapsed:4.1f}/{WALK_HOLD_SEC:.0f}s  SIT_Q={quiet_elapsed:3.1f}/{SIT_QUIET_SEC:.0f}s  SLP_IDLE={idle_sleep_elapsed:5.1f}/{SLEEP_IDLE_SEC:.0f}s\n"
            f"COUNTS   : SIT={sit_recorded:<2} WORK={work_recorded:<2} WALK={walk_recorded:<2} SLP={sleep_recorded:<2}\n"
            f"SEEN     : " + "  ".join(f"{k}={v}" for k, v in sorted(seen_counts.items())) + "\n"
        )
        sys.stdout.flush()
except KeyboardInterrupt:
    print("\n[STOPPED] Activity summary:")
    for k, v in sorted(seen_counts.items()):
        print(f"  {k:<14}: {v}")
    print(f"  Recorded -> SIT:{sit_recorded} WORK:{work_recorded} WALK:{walk_recorded} SLP:{sleep_recorded} (logs\\)")
finally:
    f_walk.close()
    f_sit.close()
    f_work.close()
    f_sleep.close()
    ser.close()
