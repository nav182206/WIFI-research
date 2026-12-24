import os
import numpy as np

DATA_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed\domain4_emotion"
X = np.load(os.path.join(DATA_DIR, "wifi_emotion_X.npy"))
y = np.load(os.path.join(DATA_DIR, "wifi_emotion_y.npy"))

train_idx, val_idx, test_idx = [], [], []

for cls in np.unique(y):
    idx = np.where(y == cls)[0]  # preserves contiguous recording order
    n = len(idx)
    t_end = int(0.70 * n)
    v_end = int(0.85 * n)
    train_idx.append(idx[:t_end])
    val_idx.append(idx[t_end:v_end])
    test_idx.append(idx[v_end:])

train_idx = np.concatenate(train_idx)
val_idx = np.concatenate(val_idx)
test_idx = np.concatenate(test_idx)

np.savez(
    os.path.join(DATA_DIR, "splits_contiguous.npz"),
    train_idx=train_idx,
    val_idx=val_idx,
    test_idx=test_idx,
)

print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")
for name, arr in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
    print(f"  {name} class counts:", np.bincount(y[arr], minlength=4).tolist())
