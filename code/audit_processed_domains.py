import os
import numpy as np

base = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed"
total_bytes = 0
total_windows = 0

print(f"{'Domain / File':<45} | {'Shape':<18} | {'Size (MB)':>10}")
print("-" * 80)

for root, _, files in sorted(os.walk(base)):
    for f in sorted(files):
        if f.endswith(".npy") or f.endswith(".npz"):
            fp = os.path.join(root, f)
            size_b = os.path.getsize(fp)
            total_bytes += size_b
            rel = os.path.relpath(fp, base)
            if f.endswith(".npy"):
                arr = np.load(fp, mmap_mode="r")
                shape_str = str(arr.shape)
                if arr.ndim == 3 and arr.shape[1:] == (200, 90):
                    total_windows += arr.shape[0]
            else:
                npz = np.load(fp)
                shape_str = ",".join(str(npz[k].shape) for k in npz.files)
            print(f"{rel:<45} | {shape_str:<18} | {size_b / (1024 ** 2):>10.2f}")

print("-" * 80)
print(f"TOTAL WINDOWS (N, 200, 90): {total_windows:,}")
print(f"TOTAL PROCESSED STORAGE:    {total_bytes / (1024 ** 2):.2f} MB ({total_bytes / (1024 ** 3):.3f} GB)")
