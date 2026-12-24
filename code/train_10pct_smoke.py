import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data_processed"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_FRAC = 0.10
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def encode_labels(raw_y, label_map):
    out = []
    for val in raw_y:
        key = val.item() if hasattr(val, "item") else val
        key = str(key)
        if key not in label_map:
            label_map[key] = len(label_map)
        out.append(label_map[key])
    return np.array(out, dtype=np.int64)


def load_xy_pairs(domain_dir, frac=SAMPLE_FRAC):
    Xs, ys = [], []
    label_map = {}
    for fname in sorted(os.listdir(domain_dir)):
        if not fname.endswith("_X.npy"):
            continue
        y_name = fname[:-6] + "_y.npy"
        x_path = os.path.join(domain_dir, fname)
        y_path = os.path.join(domain_dir, y_name)
        if not os.path.exists(y_path):
            continue
        X = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        assert len(X) == len(y), f"Mismatch in {fname} vs {y_name}: {len(X)} vs {len(y)}"
        n = max(1, int(len(X) * frac))
        idx = np.random.choice(len(X), size=n, replace=False)
        Xs.append(np.array(X[idx], dtype=np.float32))
        ys.append(encode_labels(y[idx], label_map))
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0), label_map


def load_domain3_spatial(frac=SAMPLE_FRAC):
    d3 = os.path.join(BASE, "domain3_spatial")
    x_path = os.path.join(d3, "csi_indoor_loc_X.npy")
    m_path = os.path.join(d3, "manifest.csv")
    X = np.load(x_path, mmap_mode="r")
    df = pd.read_csv(m_path)
    assert len(X) == len(df), f"Mismatch in D3: X has {len(X)}, manifest has {len(df)}"
    n = max(1, int(len(X) * frac))
    idx = np.random.choice(len(X), size=n, replace=False)
    coords = df[["x_m", "y_m"]].iloc[idx].to_numpy(dtype=np.float32)
    return np.array(X[idx], dtype=np.float32), coords


class MultiDomainCSINet(nn.Module):
    def __init__(self, n_d1, n_d2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(90, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.head_d1 = nn.Linear(128, n_d1)
        self.head_d2 = nn.Linear(128, n_d2)
        self.head_d3 = nn.Linear(128, 2)

    def encode(self, x):
        x = x.transpose(1, 2)
        x = self.encoder(x)
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        return out.mean(dim=1)

    def forward(self, x, domain):
        feat = self.encode(x)
        if domain == 1:
            return self.head_d1(feat)
        if domain == 2:
            return self.head_d2(feat)
        return self.head_d3(feat)


def make_loaders(X, y, is_reg=False, batch_size=32):
    perm = np.random.permutation(len(X))
    split = max(1, int(0.8 * len(X)))
    tr, va = perm[:split], perm[split:]
    if len(va) == 0:
        va = tr
    y_t = torch.tensor(y, dtype=torch.float32 if is_reg else torch.long)
    X_t = torch.tensor(X, dtype=torch.float32)
    return (
        DataLoader(TensorDataset(X_t[tr], y_t[tr]), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(X_t[va], y_t[va]), batch_size=batch_size),
    )


if __name__ == "__main__":
    print(f"[1/4] Device: {DEVICE} | Data root: {BASE}")
    X1, y1, map1 = load_xy_pairs(os.path.join(BASE, "domain1_activity"))
    X2, y2, map2 = load_xy_pairs(os.path.join(BASE, "domain2_physiological"))
    X3, y3 = load_domain3_spatial()

    for name, arr in [("D1", X1), ("D2", X2), ("D3", X3)]:
        assert np.isfinite(arr).all(), f"NaN/Inf detected in {name}!"
        assert arr.shape[1:] == (200, 90), f"Unexpected shape in {name}: {arr.shape}"

    print(f"[2/4] Loaded 10% data cleanly:")
    print(f"      Domain 1 (HAR):           {X1.shape} | {len(map1)} classes")
    print(f"      Domain 2 (Physiological): {X2.shape} | {len(map2)} classes")
    print(f"      Domain 3 (Spatial):       {X3.shape} | 2D (x_m, y_m)")

    tr1, va1 = make_loaders(X1, y1)
    tr2, va2 = make_loaders(X2, y2)
    tr3, va3 = make_loaders(X3, y3, is_reg=True)

    model = MultiDomainCSINet(len(map1), len(map2)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    reg_loss = nn.SmoothL1Loss()

    print("[3/4] Running 5-epoch multi-head dry run...")
    for epoch in range(1, 6):
        model.train()
        for (bx1, by1), (bx2, by2) in zip(tr1, tr2):
            opt.zero_grad()
            loss = ce(model(bx1.to(DEVICE), 1), by1.to(DEVICE)) + ce(model(bx2.to(DEVICE), 2), by2.to(DEVICE))
            loss.backward()
            opt.step()
        for bx3, by3 in tr3:
            opt.zero_grad()
            loss3 = 0.2 * reg_loss(model(bx3.to(DEVICE), 3), by3.to(DEVICE))
            loss3.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            acc1 = np.mean([(model(bx.to(DEVICE), 1).argmax(1).cpu() == by).numpy().mean() for bx, by in va1])
            acc2 = np.mean([(model(bx.to(DEVICE), 2).argmax(1).cpu() == by).numpy().mean() for bx, by in va2])
            err3 = np.mean([torch.norm(model(bx.to(DEVICE), 3).cpu() - by, dim=1).numpy().mean() for bx, by in va3])
        print(f"      Epoch {epoch}/5 | D1 Acc: {acc1*100:5.1f}% | D2 Acc: {acc2*100:5.1f}% | D3 Dist Err: {err3:.2f}m")

    print("[4/4] SUCCESS: Zero errors. Ready to scale to 100% data on lab GPU.")
