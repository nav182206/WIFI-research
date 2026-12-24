import argparse
import os
import sys
import warnings
from collections import deque
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import serial
from sklearn.decomposition import PCA
from csi_ml_pipeline import extract_window_features, parse_csi_line

warnings.filterwarnings("ignore", category=RuntimeWarning)

parser = argparse.ArgumentParser(description="3D CSI Feature & Scanner Plot")
parser.add_argument("--live", action="store_true", help="Overlay live COM12 windows onto the 3D plot")
args = parser.parse_args()

data_path = os.path.join("data", "person_id_dataset.csv")
model_path = os.path.join("models", "person_id_model.joblib")
if not os.path.exists(data_path) or not os.path.exists(model_path):
    raise FileNotFoundError("Missing dataset or person_id_model.joblib. Collect data and run train_person_id.py first.")

df = pd.read_csv(data_path).dropna(subset=["person_label"]).copy()
df["person_label"] = df["person_label"].astype(str).str.strip().str.lower()
feat_cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
X_raw = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
y = df["person_label"].to_numpy()

bundle = joblib.load(model_path)
scaler = bundle["scaler"]
clf = bundle["model"]

X_scaled = scaler.transform(X_raw)
pca = PCA(n_components=3, random_state=42)
X_3d = pca.fit_transform(X_scaled)

plt.ion()
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")

palette = {
    "empty": "#64748b",
    "person_a": "#2563eb",
    "person_b": "#16a34a",
    "person_c": "#d97706",
}

def draw_base():
    ax.clear()
    for lbl in np.unique(y):
        pts = X_3d[y == lbl]
        color = palette.get(lbl, "#7c3aed")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, label=f"{lbl} (n={len(pts)})", alpha=0.75, s=36)
        c3d = np.mean(pts, axis=0)
        ax.scatter([c3d[0]], [c3d[1]], [c3d[2]], c=color, marker="^", s=110, edgecolors="black")
    ev = pca.explained_variance_ratio_ * 100
    ax.set_title("ESP32-S3 CSI 3D Feature & Scanner View")
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    ax.set_zlabel(f"PC3 ({ev[2]:.1f}%)")

draw_base()
ax.legend(loc="upper left")

if not args.live:
    plt.ioff()
    plt.tight_layout()
    plt.show()
    sys.exit(0)

win_size = 8
ser = serial.Serial("COM12", 921600, timeout=0.05)
amp_hist, rssi_hist = [], []
recent_energies = deque(maxlen=6)
classes_list = [str(c) for c in clf.classes_]
live_trail = []

def get_motion_mode(arr, rarr):
    if arr.shape[0] < 2:
        return "STILL/WORK", 0.0
    diff_energy = float(np.mean(np.abs(np.diff(arr, axis=0)))) + 0.25 * float(np.std(rarr))
    recent_energies.append(diff_energy)
    smooth_e = float(np.mean(recent_energies))
    return ("WALKING/MOVE" if smooth_e >= 1.35 else "STILL/WORK"), smooth_e

print("[SCANNER 3D] Live mode with WALKING/MOVE vs STILL/WORK started on COM12. Close window or press Ctrl+C to exit.")
try:
    while plt.fignum_exists(fig.number):
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        parsed = parse_csi_line(line)
        if parsed is None or parsed[1] < -80:
            plt.pause(0.02)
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
        mode_label, energy = get_motion_mode(arr, rarr)
        feats = extract_window_features(arr, rarr).reshape(1, -1)
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        xs = scaler.transform(feats)
        p3d = pca.transform(xs)[0]

        probs = clf.predict_proba(xs)[0]
        prob_map = {classes_list[i]: float(probs[i]) for i in range(len(classes_list))}
        empty_prob = prob_map.get("empty", 0.0)
        persons = {k: v for k, v in prob_map.items() if k != "empty"}
        if persons and max(persons.values()) >= 0.25 and empty_prob < 0.75:
            status = max(persons, key=persons.get)
        elif empty_prob >= 0.68 and mode_label != "WALKING/MOVE":
            status = "empty"
        else:
            status = "unknown"

        live_trail.append((p3d[0], p3d[1], p3d[2], status, mode_label))
        live_trail = live_trail[-12:]

        draw_base()
        for idx, (lx, ly, lz, st, md) in enumerate(live_trail):
            is_head = idx == len(live_trail) - 1
            st_color = "#dc2626" if st == "unknown" else palette.get(st, "#f59e0b")
            # Diamond ('D') marks WALKING/MOVE; Star ('*') marks STILL/WORK
            marker_sym = "D" if md == "WALKING/MOVE" else "*"
            size_val = (220 if marker_sym == "D" else 190) if is_head else 65
            ax.scatter(
                [lx], [ly], [lz],
                c=st_color,
                marker=marker_sym,
                s=size_val,
                edgecolors="black",
                alpha=1.0 if is_head else 0.45,
            )
        ax.legend(loc="upper left")
        ax.set_title(f"3D Scanner — {status.upper()} | {mode_label} (E={energy:.2f}) | RSSI: {int(rssi)} dBm")
        fig.canvas.draw_idle()
        plt.pause(0.05)
except KeyboardInterrupt:
    print("\n[SCANNER 3D] Stopped.")
finally:
    ser.close()
