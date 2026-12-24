import os
from collections import Counter
import numpy as np
import pandas as pd

PROC_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed"

for dom in ["domain1_activity", "domain2_physiological"]:
    dpath = os.path.join(PROC_DIR, dom)
    cnt = Counter()
    if os.path.isdir(dpath):
        for fname in sorted(os.listdir(dpath)):
            if fname.endswith("_y.npy"):
                y = np.load(os.path.join(dpath, fname), mmap_mode="r")
                for v in y:
                    cnt[str(v.item() if hasattr(v, "item") else v)] += 1
    print(f"=== {dom} ({len(cnt)} unique labels) ===")
    for k, v in cnt.most_common():
        print(f"  {k:<25s}: {v}")

mpath = os.path.join(PROC_DIR, "domain3_spatial", "manifest.csv")
if os.path.exists(mpath):
    df = pd.read_csv(mpath)
    print("\n=== domain3_spatial (x_m, y_m) stats ===")
    print(df[["x_m", "y_m"]].describe())
