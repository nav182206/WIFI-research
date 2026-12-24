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

model_path = os.path.join("models", "person_id_model.joblib")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Missing {model_path}. Run train_person_id.py first.")

bundle = joblib.load(model_path)
clf = bundle["model"]
scaler = bundle["scaler"]
feat_cols = bundle["feat_cols"]
class_profiles = bundle["class_profiles"]

win_size = 8
ser = serial.Serial("COM12", 921600, timeout=0.05)
amp_hist = []
rssi_hist = []
recent_energies = deque(maxlen=6)
seen_counts = Counter()
start_t = time.time()
last_zone = "none"
last_known_person = None
last_known_time = 0.0

classes_list = [str(c) for c in clf.classes_]

def motion_mode(arr, rarr):
    # Measure frame-to-frame amplitude delta + RSSI spread over the current window
    if arr.shape[0] < 2:
        return "STILL/WORK", 0.0
    diff_energy = float(np.mean(np.abs(np.diff(arr, axis=0)))) + 0.25 * float(np.std(rarr))
    recent_energies.append(diff_energy)
    smooth_e = float(np.mean(recent_energies))
    return ("WALKING/MOVE" if smooth_e >= 1.35 else "STILL/WORK"), smooth_e

def classify_window(feats, mode_label, now_t):
    global last_known_person, last_known_time
    x = np.asarray(feats, dtype=np.float64).reshape(1, -1)
    if x.shape[1] != len(feat_cols):
        if x.shape[1] < len(feat_cols):
            x = np.pad(x, ((0, 0), (0, len(feat_cols) - x.shape[1])))
        else:
            x = x[:, : len(feat_cols)]
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    xs = scaler.transform(x)[0]

    probs = clf.predict_proba(xs.reshape(1, -1))[0]
    prob_map = {classes_list[i]: float(probs[i]) for i in range(len(classes_list))}

    empty_prob = prob_map.get("empty", 0.0)
    person_candidates = {k: v for k, v in prob_map.items() if k != "empty"}

    if person_candidates:
        best_person = max(person_candidates, key=person_candidates.get)
        best_p_prob = person_candidates[best_person]
        prof = class_profiles.get(best_person, {})
        raw_d = float(np.linalg.norm(xs - prof["centroid"])) if "centroid" in prof else 0.0
        scale_d = max(float(prof.get("scale_dist", 1.0)), 1e-3)
        med_d = float(prof.get("med_dist", 0.0))
        z_dist = (raw_d - med_d) / scale_d
        dist_thr = max(float(prof.get("dist_thr", 12.0)), 35.0)

        # Keep known person identity when moving if recently recognized (e.g. sitting -> walking)
        recent_match = (
            last_known_person is not None
            and (now_t - last_known_time) <= 8.0
            and mode_label == "WALKING/MOVE"
            and empty_prob < 0.78
        )
        if recent_match and best_person not in person_candidates:
            best_person = last_known_person

        if (best_p_prob >= 0.25 and empty_prob < 0.75 and z_dist <= dist_thr) or recent_match:
            chosen = best_person if best_p_prob >= 0.25 else last_known_person
            last_known_person = chosen
            last_known_time = now_t
            zone = "walk_path" if mode_label == "WALKING/MOVE" else prof.get("zone", "desk")
            return chosen, max(best_p_prob, 0.25), z_dist, 1, zone

    if empty_prob >= 0.68 and mode_label != "WALKING/MOVE":
        return "empty", empty_prob, 0.0, 0, "empty_room"

    nearest_d = float("inf")
    for c, p in class_profiles.items():
        if c == "empty":
            continue
        d = (float(np.linalg.norm(xs - p["centroid"])) - p["med_dist"]) / max(p["scale_dist"], 1e-3)
        if d < nearest_d:
            nearest_d = d
    return "unknown", max(person_candidates.values(), default=0.0), nearest_d, 1, "unmapped_zone"

print("[RUN] Person ID + Movement Transition started on COM12. Press Ctrl+C to stop.")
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
        now_t = time.time()
        mode_label, energy = motion_mode(arr, rarr)
        feats = extract_window_features(arr, rarr)
        identity, prob, z_dist, ppl_count, zone = classify_window(feats, mode_label, now_t)
        seen_counts[identity] += 1
        if ppl_count > 0:
            last_zone = zone
        elapsed = now_t - start_t
        ts = datetime.now().strftime("%H:%M:%S")

        sys.stdout.write(
            "\033[H\033[J"
            f"=== PART 2: PERSON ID & MOVEMENT ===  t={elapsed:5.1f}s  [{ts}]\n"
            f"IDENTITY : {identity.upper():<10}  MODE    : {mode_label:<12} (E={energy:.2f})\n"
            f"PPL_EST  : {ppl_count:<10}  ZONE    : {zone:<14} (LAST: {last_zone})\n"
            f"CONF/DIST: prob={prob:.2f} | z_dist={z_dist:.2f} | RSSI: {int(rssi)} dBm\n"
            f"SEEN     : " + "  ".join(f"{k}={v}" for k, v in sorted(seen_counts.items())) + "\n"
        )
        sys.stdout.flush()
except KeyboardInterrupt:
    print("\n[STOPPED] Session summary:")
    for k, v in sorted(seen_counts.items()):
        print(f"  {k:<12}: {v}")
finally:
    ser.close()
