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

WALK_HOLD_SEC = 8.0
SIT_QUIET_SEC = 5.0
SLEEP_IDLE_SEC = 300.0
EMPTY_IDLE_SEC = 15.0
PERSON_A_ENTER_CONF = 0.52
PERSON_A_KEEP_CONF = 0.65
PID_HOLD_SEC = 4.0

act_model_path = os.path.join("models", "activity_model.joblib")
if not os.path.exists(act_model_path):
    raise FileNotFoundError(f"Missing {act_model_path}. Run train_activity.py first.")

act_bundle = joblib.load(act_model_path)
act_clf = act_bundle["model"]
act_scaler = act_bundle["scaler"]
act_classes = [str(c) for c in act_clf.classes_]
has_fall_class = "fall_down" in act_classes

person_model_path = os.path.join("models", "person_id_model.joblib")
has_person_model = os.path.exists(person_model_path)
if has_person_model:
    pid_bundle = joblib.load(person_model_path)
    pid_clf = pid_bundle["model"]
    pid_scaler = pid_bundle["scaler"]
    pid_classes = [str(c) for c in pid_clf.classes_]
    pa_prof = (pid_bundle.get("class_profiles") or {}).get("person_a") or {}
    pa_centroid = np.asarray(pa_prof["centroid"], dtype=np.float32).reshape(-1) if "centroid" in pa_prof else None
    pa_med = float(pa_prof.get("med_dist", 18.98))
    pa_scale = max(float(pa_prof.get("scale_dist", 2.12)), 1e-6)
    pa_dist_limit = pa_med + 3.5 * pa_scale

os.makedirs("logs", exist_ok=True)
def open_event_csv(path):
    is_new = not os.path.exists(path) or os.path.getsize(path) == 0
    fh = open(path, "a", newline="", encoding="utf-8")
    wr = csv.writer(fh)
    if is_new:
        wr.writerow(["timestamp", "person", "pid_conf", "activity", "act_conf", "max_step", "smooth_mean", "base_mean", "breath_std", "rssi"])
    return fh, wr

f_walk, walk_writer = open_event_csv(os.path.join("logs", "walking_events.csv"))
f_sit, sit_writer = open_event_csv(os.path.join("logs", "sitting_events.csv"))
f_work, work_writer = open_event_csv(os.path.join("logs", "working_events.csv"))
f_sleep, sleep_writer = open_event_csv(os.path.join("logs", "sleeping_events.csv"))

win_size = 8
ser = serial.Serial("COM12", 921600, timeout=0.05)
amp_hist = []
rssi_hist = []
base_hist = deque(maxlen=20)
step_std_hist = deque(maxlen=8)
smooth_hist = deque(maxlen=1)
pred_hist = deque(maxlen=3)
pid_hist = deque(maxlen=8)
person_a_hold_timer = 0.0
current_pid_state = "person_a"
seen_counts = Counter()

walk_recorded = sit_recorded = work_recorded = sleep_recorded = 0
start_t = time.time()
last_tick_t = start_t
walk_active_elapsed = quiet_elapsed = idle_sleep_elapsed = still_empty_elapsed = 0.0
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
    if mean_step <= 2.6:
        base_hist.append(mean_step)

    smooth_hist.append(mean_step)
    step_std_hist.append(std_step)
    smooth_mean = float(np.mean(smooth_hist))
    breath_std = float(np.mean(list(step_std_hist)[-4:]))
    return max_step, base_mean, smooth_mean, breath_std

try:
    while True:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        try:
            parsed = parse_csi_line(line)
        except Exception:
            continue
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
        now_t = time.time()
        dt = max(0.0, min(now_t - last_tick_t, 5.0))
        last_tick_t = now_t
        elapsed = now_t - start_t

        max_step, base_mean, smooth_mean, breath_std = window_motion(arr, rarr)
        feats = extract_window_features(arr, rarr).reshape(1, -1)
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        xs_act = act_scaler.transform(feats)
        probs_act = act_clf.predict_proba(xs_act)[0]
        prob_map = {act_classes[i]: float(probs_act[i]) for i in range(len(act_classes))}
        conf = float(np.max(probs_act))

        if has_person_model:
            xs_pid = np.nan_to_num(pid_scaler.transform(feats), nan=0.0, posinf=0.0, neginf=0.0)
            probs_pid = pid_clf.predict_proba(xs_pid)[0]
            a_prob = float(probs_pid[pid_classes.index("person_a")]) if "person_a" in pid_classes else float(np.max(probs_pid))
            e_prob = float(probs_pid[pid_classes.index("empty")]) if "empty" in pid_classes else 0.0

            # 1. RSSI-invariant normalized subcarrier shape similarity (cosine similarity to person_a profile)
            if pa_centroid is not None and pa_centroid.shape[0] == xs_pid.shape[1]:
                v_live = xs_pid[0]
                v_ref = pa_centroid
                denom = float(np.linalg.norm(v_live) * np.linalg.norm(v_ref))
                shape_sim = float(np.dot(v_live, v_ref) / denom) if denom > 1e-6 else 0.0
            else:
                shape_sim = a_prob

            # 2. Body posture & micro-motion envelope (seated/working rhythm vs standing/walking/different body cross-section)
            posture_ok = (smooth_mean <= 6.2) and (max_step <= 14.0)
            # Combine model affinity (a_prob) + normalized subcarrier shape + posture consistency
            person_score = 0.45 * a_prob + 0.55 * max(0.0, (shape_sim + 1.0) * 0.5)
            req_score = 0.44 if current_pid_state == "person_a" else 0.48
            is_a = posture_ok and (person_score >= req_score)

            raw_dist = person_score
            z_dist = shape_sim
            pid_hist.append("person_a" if is_a else "unknown")
            a_ratio = sum(1 for x in pid_hist if x == "person_a") / max(1, len(pid_hist))
            if a_ratio >= 0.50:
                person_a_hold_timer = 2.0
                current_pid_state = "person_a"
            else:
                person_a_hold_timer = max(0.0, person_a_hold_timer - dt * 2.0)
                if person_a_hold_timer == 0.0:
                    current_pid_state = "unknown"
            voted_pid = current_pid_state
            pid_conf = person_score
        else:
            voted_pid = "person_a"
            pid_conf = a_prob = 1.0
            e_prob = raw_dist = z_dist = 0.0

        if max_step < 1.2 and smooth_mean < 0.9 and breath_std < 0.45:
            still_empty_elapsed += dt
        else:
            still_empty_elapsed = 0.0

        if still_empty_elapsed >= EMPTY_IDLE_SEC:
            person_label = "empty"
            pid_conf = 0.0
        else:
            person_label = voted_pid

        walk_prob = prob_map.get("walking", 0.0)
        walk_signal = (
            (max_step >= 8.5 and smooth_mean >= max(4.5, 2.2 * base_mean) and (walk_prob >= 0.12 or smooth_mean >= max(5.4, 2.6 * base_mean)))
            or (max_step >= 14.5 and smooth_mean >= 5.0)
        )
        quiet_no_action = (
            (not walk_signal)
            and (max_step < 3.0)
            and (smooth_mean <= 1.65)
            and (breath_std <= 0.95)
        )

        if walk_signal:
            walk_active_elapsed = min(WALK_HOLD_SEC + 1.5, walk_active_elapsed + dt)
            quiet_elapsed = 0.0
            idle_sleep_elapsed = 0.0
        else:
            walk_active_elapsed = max(0.0, walk_active_elapsed - dt * 1.5)

        if not walk_signal and quiet_no_action:
            quiet_elapsed += dt
            idle_sleep_elapsed += dt
        elif not walk_signal and max_step < 5.2 and smooth_mean <= 2.3:
            quiet_elapsed = 0.0
            if max_step < 2.5 and smooth_mean <= 1.35 and breath_std <= 0.85:
                idle_sleep_elapsed += dt * 0.5
            else:
                idle_sleep_elapsed = 0.0
        else:
            quiet_elapsed = 0.0
            idle_sleep_elapsed = 0.0

        if walk_active_elapsed >= WALK_HOLD_SEC:
            state_act = "walking"
            conf = max(conf, walk_prob)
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

        trained_fall = has_fall_class and state_act == "fall_down" and conf >= 0.75
        if trained_fall:
            fall_alert_until = now_t + 3.0

        display_act = "FALL_DOWN!" if now_t < fall_alert_until else smooth_act.upper()
        seen_counts[display_act] += 1

        ts_now = datetime.now()
        row = [
            ts_now.isoformat(timespec="seconds"),
            person_label,
            round(pid_conf, 3),
            display_act,
            round(conf, 3),
            round(max_step, 3),
            round(smooth_mean, 3),
            round(base_mean, 3),
            round(breath_std, 3),
            int(rssi),
        ]
        if display_act == "WALKING":
            walk_recorded += 1; walk_writer.writerow(row); f_walk.flush()
        elif display_act == "SITTING":
            sit_recorded += 1; sit_writer.writerow(row); f_sit.flush()
        elif display_act == "WORKING":
            work_recorded += 1; work_writer.writerow(row); f_work.flush()
        elif display_act == "SLEEPING":
            sleep_recorded += 1; sleep_writer.writerow(row); f_sleep.flush()

        if has_person_model:
            xs_dist = np.nan_to_num(pid_scaler.transform(feats), nan=0.0, posinf=0.0, neginf=0.0)
            probs_d = pid_clf.predict_proba(xs_dist)[0]
            a_prob = float(probs_d[pid_classes.index("person_a")]) if "person_a" in pid_classes else float(np.max(probs_d))
            e_prob = float(probs_d[pid_classes.index("empty")]) if "empty" in pid_classes else 0.0
            pa_p = (pid_bundle.get("class_profiles") or {}).get("person_a") or {}
            c_arr = np.asarray(pa_p["centroid"], dtype=np.float32).reshape(-1) if "centroid" in pa_p else None
            m_d = float(pa_p.get("med_dist", 18.98))
            s_d = max(float(pa_p.get("scale_dist", 2.12)), 1e-6)
            raw_dist = float(np.linalg.norm(xs_dist[0] - c_arr)) if (c_arr is not None and c_arr.shape[0] == xs_dist.shape[1]) else 0.0
            z_dist = (raw_dist - m_d) / s_d
        else:
            a_prob, e_prob, raw_dist, z_dist = 1.0, 0.0, 0.0, 0.0
        ts = ts_now.strftime("%H:%M:%S")
        sys.stdout.write(
            "\033[H\033[J"
            f"=== CSI PERSON + ACTIVITY MONITOR ===  t={elapsed:5.1f}s  [{ts}]\n"
            f"PERSON   : {person_label:<18}  SCORE:{raw_dist:4.2f} SHAPE:{z_dist:+5.2f} P_A:{a_prob:.2f}\n"
            f"ACTIVITY : {display_act:<18}  ACT_CONF: {conf:.2f}\n"
            f"SPIKE_MAX: {max_step:6.2f} (SM {smooth_mean:4.2f} / BASE {base_mean:4.2f}) RSSI: {int(rssi)} dBm\n"
            f"TIMERS   : WALK={walk_active_elapsed:4.1f}/{WALK_HOLD_SEC:.0f}s  SIT_Q={quiet_elapsed:3.1f}/{SIT_QUIET_SEC:.0f}s  SLP_IDLE={idle_sleep_elapsed:5.1f}/{SLEEP_IDLE_SEC:.0f}s\n"
            f"COUNTS   : SIT={sit_recorded:<2} WORK={work_recorded:<2} WALK={walk_recorded:<2} SLP={sleep_recorded:<2}\n"
            f"SEEN     : " + "  ".join(f"{k}={v}" for k, v in sorted(seen_counts.items())) + "\n"
        )
        sys.stdout.flush()
except KeyboardInterrupt:
    print("\n[STOPPED] Session summary:")
    for k, v in sorted(seen_counts.items()):
        print(f"  {k:<18}: {v}")
    print(f"  Recorded -> SIT:{sit_recorded} WORK:{work_recorded} WALK:{walk_recorded} SLP:{sleep_recorded} (logs\\)")
finally:
    f_walk.close(); f_sit.close(); f_work.close(); f_sleep.close(); ser.close()
