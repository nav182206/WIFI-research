import csv
import glob
import numpy as np

def load_series(pattern):
    files = sorted(glob.glob(pattern))
    latest = files[-1]
    amps, rssis, ts = [], [], []
    sub_cols = [f"sub_{i}" for i in range(64)]
    with open(latest, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rssi = float(row["rssi"])
                if rssi < -80:
                    continue
                amp = np.array([float(row.get(c, 0.0) or 0.0) for c in sub_cols], dtype=np.float32)
                t_val = float(row["ts_us"]) * 1e-6 if row.get("ts_us") else len(ts) * 1.0
                amps.append(amp)
                rssis.append(rssi)
                ts.append(t_val)
            except (ValueError, KeyError):
                continue
    return latest, np.array(amps, dtype=np.float32), np.array(rssis, dtype=np.float32), np.array(ts, dtype=np.float64)

def stats(a, r, t):
    if len(a) == 0:
        return {"n": 0}
    mean_sub = np.mean(a, axis=1)
    std_sub = np.std(a, axis=1)
    diff_rms = float(np.sqrt(np.mean(np.diff(a, axis=0) ** 2))) if len(a) > 1 else 0.0
    duration_s = max(float(t[-1] - t[0]), 1.0) if len(t) > 1 else 30.0
    fs = len(t) / duration_s
    dt = duration_s / max(len(t) - 1, 1)
    sig = mean_sub - np.mean(mean_sub)
    freqs = np.fft.rfftfreq(len(sig), d=dt)
    fft_mag = np.abs(np.fft.rfft(sig))
    band_02_05 = float(np.sum(fft_mag[(freqs >= 0.2) & (freqs <= 0.5)]))
    return {
        "n": int(len(a)),
        "fs_hz": round(fs, 2),
        "rssi_mean": round(float(np.mean(r)), 2),
        "rssi_std": round(float(np.std(r)), 2),
        "amp_mean": round(float(np.mean(mean_sub)), 2),
        "sub_std_avg": round(float(np.mean(std_sub)), 2),
        "diff_rms": round(diff_rms, 3),
        "band_02_05": round(band_02_05, 2),
    }

f_e, a_e, r_e, t_e = load_series("data/empty_room_*.csv")
f_p, a_p, r_p, t_p = load_series("data/still_presence_*.csv")
print("EMPTY_ROOM:", f_e, stats(a_e, r_e, t_e))
print("STILL_PRES:", f_p, stats(a_p, r_p, t_p))
