import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
PROC_DIR = os.path.join(BASE_DIR, "data_processed")
SKIP_D1 = {"all_features", "train_features", "test_features", "val_features"}


def canonical_d1(label: str):
    s = label.strip().lower()
    if s in SKIP_D1:
        return None
    if s.startswith("empty"):
        return "empty"
    if "walk" in s:
        return "walking"
    if "sit" in s:
        return "sitting"
    if "stand" in s:
        return "standing"
    return None


def normalize_windows(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] == 0:
        return x
    mean_t = x.mean(axis=1, keepdims=True)
    std_t = x.std(axis=1, keepdims=True)
    norm = (x - mean_t) / (std_t + 1e-6)
    # First-order temporal difference (captures motion dynamics across 200 steps)
    diff_t = np.zeros_like(norm)
    diff_t[:, 1:, :] = norm[:, 1:, :] - norm[:, :-1, :]
    diff_std = diff_t.std(axis=1, keepdims=True) + 1e-6
    diff_norm = diff_t / diff_std
    return np.concatenate([norm, diff_norm], axis=2)  # (N, 200, 180)


def stratified_split(y: np.ndarray, seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_te = max(1, int(round(n * test_frac))) if n >= 5 else 0
        n_va = max(1, int(round(n * val_frac))) if n - n_te >= 4 else 0
        te.extend(idx[:n_te])
        va.extend(idx[n_te:n_te + n_va])
        tr.extend(idx[n_te + n_va:])
    return np.array(tr, dtype=np.int64), np.array(va, dtype=np.int64), np.array(te, dtype=np.int64)


def load_d1():
    Xs, ys = [], []
    d1_dir = os.path.join(PROC_DIR, "domain1_activity")
    for fname in sorted(os.listdir(d1_dir)):
        if not fname.endswith("_X.npy"):
            continue
        y_path = os.path.join(d1_dir, fname[:-6] + "_y.npy")
        if not os.path.exists(y_path):
            continue
        X = np.load(os.path.join(d1_dir, fname), mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        n = min(len(X), len(y))
        mapped = [canonical_d1(str(v.item() if hasattr(v, "item") else v)) for v in y[:n]]
        keep = [i for i, m in enumerate(mapped) if m is not None]
        if keep:
            Xs.append(normalize_windows(X[:n][keep]))
            ys.extend(mapped[i] for i in keep)
    classes = ["empty", "standing", "sitting", "walking"]
    cls_to_id = {c: i for i, c in enumerate(classes)}
    return np.concatenate(Xs, axis=0), np.array([cls_to_id[c] for c in ys], dtype=np.int64), classes


def load_d3():
    d3_dir = os.path.join(PROC_DIR, "domain3_spatial")
    X = np.load(os.path.join(d3_dir, "csi_indoor_loc_X.npy"), mmap_mode="r")
    df = pd.read_csv(os.path.join(d3_dir, "manifest.csv"))
    n = min(len(X), len(df))
    coords = df[["x_m", "y_m"]].iloc[:n].to_numpy(dtype=np.float32)
    valid = np.isfinite(coords).all(axis=1)
    return normalize_windows(X[:n][valid]), coords[valid]


class CSISeqNet(nn.Module):
    def __init__(self, in_ch: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 192, kernel_size=5, padding=2),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(192, 192, kernel_size=3, padding=1),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(192, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))
        seq, _ = self.lstm(h.transpose(1, 2))
        feat = torch.cat([seq.mean(dim=1), seq.max(dim=1).values], dim=1) if False else seq.mean(dim=1)
        return self.head(feat)


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

    # D1 Canonical Activity
    X1, y1, c1 = load_d1()
    tr, va, te = stratified_split(y1)
    counts = np.bincount(y1[tr], minlength=len(c1))
    weights = torch.tensor(len(y1[tr]) / (len(c1) * np.maximum(counts, 1)), dtype=torch.float32)

    tr_l = DataLoader(TensorDataset(torch.from_numpy(X1[tr]), torch.from_numpy(y1[tr])), batch_size=64, shuffle=True)
    va_l = DataLoader(TensorDataset(torch.from_numpy(X1[va]), torch.from_numpy(y1[va])), batch_size=128)
    te_l = DataLoader(TensorDataset(torch.from_numpy(X1[te]), torch.from_numpy(y1[te])), batch_size=128)

    m1 = CSISeqNet(in_ch=180, out_dim=len(c1), dropout=0.3)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=25)
    crit1 = nn.CrossEntropyLoss(weight=weights)

    best_va, best_st = -1.0, None
    for _ in range(25):
        m1.train()
        for bx, by in tr_l:
            opt1.zero_grad()
            loss = crit1(m1(bx), by)
            loss.backward()
            opt1.step()
        sched1.step()
        m1.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for bx, by in va_l:
                ok += (m1(bx).argmax(dim=1) == by).sum().item()
                tot += len(by)
        va_acc = ok / max(tot, 1)
        if va_acc >= best_va:
            best_va = va_acc
            best_st = {k: v.clone() for k, v in m1.state_dict().items()}

    m1.load_state_dict(best_st)
    m1.eval()
    ok, tot = 0, 0
    with torch.no_grad():
        for bx, by in te_l:
            ok += (m1(bx).argmax(dim=1) == by).sum().item()
            tot += len(by)
    print(f"[D1 Upgraded Conv1d+2L-BiLSTM] val_acc={best_va:.3f} | heldout_test_acc={ok/max(tot,1):.3f}", flush=True)

    # D3 Spatial
    X3, y3 = load_d3()
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X3))
    n_te = max(1, int(0.15 * len(X3)))
    n_va = max(1, int(0.15 * len(X3)))
    te_i, va_i, tr_i = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]

    y_mean = y3[tr_i].mean(axis=0, keepdims=True)
    y_std = y3[tr_i].std(axis=0, keepdims=True) + 1e-6
    y3_norm = (y3 - y_mean) / y_std

    tr3_l = DataLoader(TensorDataset(torch.from_numpy(X3[tr_i]), torch.from_numpy(y3_norm[tr_i])), batch_size=64, shuffle=True)
    m3 = CSISeqNet(in_ch=180, out_dim=2, dropout=0.15)
    opt3 = torch.optim.AdamW(m3.parameters(), lr=1e-3, weight_decay=1e-4)
    sched3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=35)
    crit3 = nn.SmoothL1Loss()

    for _ in range(35):
        m3.train()
        for bx, by in tr3_l:
            opt3.zero_grad()
            loss = crit3(m3(bx), by)
            loss.backward()
            opt3.step()
        sched3.step()

    m3.eval()
    with torch.no_grad():
        pred_norm = m3(torch.from_numpy(X3[te_i])).numpy()
    pred_m = pred_norm * y_std + y_mean
    errs = np.linalg.norm(pred_m - y3[te_i], axis=1)
    print(f"[D3 Upgraded Conv1d+2L-BiLSTM] mean_err={errs.mean():.3f} m | median_err={np.median(errs):.3f} m", flush=True)


if __name__ == "__main__":
    main()
