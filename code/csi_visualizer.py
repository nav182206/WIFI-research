import argparse
import re
import sys
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import serial
from scipy.signal import butter, lfilter

CSI_PATTERN = re.compile(r"CSI_DATA,(-?\d+),(-?\d+),(\d+),\[([-\d,]+)\]")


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
    # ESP32 CSI buffer stores pairs of (imaginary, real) int8 values
    imag = raw_vals[0::2].astype(np.float32)
    real = raw_vals[1::2].astype(np.float32)
    amp = np.sqrt(real**2 + imag**2)
    return ts_us, rssi, amp


def main():
    parser = argparse.ArgumentParser(description="Real-Time Wi-Fi CSI Radar Visualizer")
    parser.add_argument("--port", required=True, help="COM port of RX ESP32-S3 (e.g., COM5)")
    parser.add_argument("--baud", type=int, default=921600, help="Serial baud rate (default: 921600)")
    parser.add_argument("--window", type=int, default=200, help="Rolling frame window size")
    args = parser.parse_args()

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
    except serial.SerialException as e:
        print(f"[ERROR] Could not open {args.port}: {e}")
        sys.exit(1)

    num_sub = 64
    waterfall = deque(np.zeros((args.window, num_sub), dtype=np.float32), maxlen=args.window)
    motion_hist = deque(np.zeros(args.window, dtype=np.float32), maxlen=args.window)
    prev_amp = None

    # High-pass filter (0.5 Hz cutoff at ~100 Hz sampling) to isolate human motion from static multipath
    b, a = butter(2, 0.5 / 50.0, btype="highpass")
    zi = np.zeros(max(len(a), len(b)) - 1)

    plt.ion()
    fig, (ax_wf, ax_sub, ax_mot) = plt.subplots(3, 1, figsize=(11, 8))
    fig.canvas.manager.set_window_title("ESP32-S3 Wi-Fi CSI Radar")

    im = ax_wf.imshow(
        np.array(waterfall).T,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        vmin=0,
        vmax=45,
    )
    ax_wf.set_title("CSI Subcarrier Amplitude Waterfall (Time vs. Subcarrier)")
    ax_wf.set_ylabel("Subcarrier Index")
    fig.colorbar(im, ax=ax_wf, label="Amplitude")

    (line_sub,) = ax_sub.plot(np.zeros(num_sub), color="#00bcd4", lw=1.8)
    ax_sub.set_ylim(0, 50)
    ax_sub.set_xlim(0, num_sub - 1)
    ax_sub.set_title("Instantaneous Subcarrier Amplitude Profile")
    ax_sub.set_ylabel("Amplitude")
    ax_sub.grid(True, alpha=0.3)

    (line_mot,) = ax_mot.plot(np.zeros(args.window), color="#ff5722", lw=1.8)
    ax_mot.axhline(1.8, color="yellow", linestyle="--", lw=1, label="Motion Threshold")
    ax_mot.set_ylim(0, 12)
    ax_mot.set_xlim(0, args.window - 1)
    ax_mot.set_title("Filtered Motion / Doppler Disturbance Energy")
    ax_mot.set_xlabel("Recent Packets (100 Hz)")
    ax_mot.set_ylabel("Delta Energy")
    ax_mot.legend(loc="upper right")
    ax_mot.grid(True, alpha=0.3)

    plt.tight_layout()
    print(f"[INFO] Listening on {args.port} at {args.baud} baud. Press Ctrl+C to stop.")

    frame_counter = 0
    try:
        while plt.fignum_exists(fig.number):
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                plt.pause(0.005)
                continue

            parsed = parse_csi_line(raw_line)
            if parsed is None:
                continue

            _, rssi, amp = parsed
            # Normalize length to 64 subcarriers for consistent plotting
            if len(amp) >= num_sub:
                amp = amp[:num_sub]
            else:
                amp = np.pad(amp, (0, num_sub - len(amp)))

            if prev_amp is None:
                prev_amp = amp.copy()

            raw_delta = float(np.mean(np.abs(amp - prev_amp)))
            prev_amp = amp.copy()

            filt_val, zi = lfilter(b, a, [raw_delta], zi=zi)
            energy = float(abs(filt_val[0]) * 3.0)

            waterfall.append(amp)
            motion_hist.append(energy)
            frame_counter += 1

            # Refresh GUI every 5 packets (~20 FPS) so serial buffer never overflows
            if frame_counter % 5 == 0:
                wf_arr = np.array(waterfall).T
                im.set_data(wf_arr)
                im.set_clim(vmin=0, vmax=max(25.0, float(np.percentile(wf_arr, 98))))
                line_sub.set_ydata(amp)
                line_mot.set_ydata(np.array(motion_hist))
                state = "MOTION" if energy > 1.8 else "STATIC"
                ax_mot.set_title(f"Filtered Motion Energy | RSSI: {rssi} dBm | State: {state}")
                fig.canvas.draw_idle()
                plt.pause(0.001)
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        ser.close()
        plt.close("all")


if __name__ == "__main__":
    main()
