import os
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
PROC_DIR = os.path.join(BASE_DIR, "data_processed")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")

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
    return (x - mean_t) / (std_t + 1e-6)


def stratified_split_indices(y: np.ndarray, seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15):
    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_te = max(1, int(round(n * test_frac))) if n >= 5 else 0
        n_va = max(1, int(round(n * val_frac))) if n - n_te >= 4 else 0
        te_idx.extend(idx[:n_te])
        va_idx.extend(idx[n_te:n_te + n_va])
        tr_idx.extend(idx[n_te + n_va:])
    return np.array(tr_idx, dtype=np.int64), np.array(va_idx, dtype=np.int64), np.array(te_idx, dtype=np.int64)


def load_d1_clean():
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
    y_arr = np.array([cls_to_id[c] for c in ys], dtype=np.int64)
    return np.concatenate(Xs, axis=0), y_arr, classes


def load_d2_clean():
    Xs, labels = [], []
    d2_dir = os.path.join(PROC_DIR, "domain2_physiological")
    for fname in sorted(os.listdir(d2_dir)):
        if not fname.endswith("_X.npy"):
            continue
        y_path = os.path.join(d2_dir, fname[:-6] + "_y.npy")
        if not os.path.exists(y_path):
            continue
        X = np.load(os.path.join(d2_dir, fname), mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        n = min(len(X), len(y))
        if n > 0:
            Xs.append(normalize_windows(X[:n]))
            labels.extend(str(v.item() if hasattr(v, "item") else v) for v in y[:n])
    classes = sorted(set(labels))
    cls_to_id = {c: i for i, c in enumerate(classes)}
    y_arr = np.array([cls_to_id[c] for c in labels], dtype=np.int64)
    return np.concatenate(Xs, axis=0), y_arr, classes


def load_d3_clean():
    d3_dir = os.path.join(PROC_DIR, "domain3_spatial")
    X = np.load(os.path.join(d3_dir, "csi_indoor_loc_X.npy"), mmap_mode="r")
    df = pd.read_csv(os.path.join(d3_dir, "manifest.csv"))
    n = min(len(X), len(df))
    coords = df[["x_m", "y_m"]].iloc[:n].to_numpy(dtype=np.float32)
    valid = np.isfinite(coords).all(axis=1)
    return normalize_windows(X[:n][valid]), coords[valid]


class CSIClassifier(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(90, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2))


def train_and_eval_clf(name: str, X: np.ndarray, y: np.ndarray, classes: list, epochs: int = 15, lr: float = 1e-3):
    tr, va, te = stratified_split_indices(y)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr])), batch_size=64, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X[va]), torch.from_numpy(y[va])), batch_size=128)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(X[te]), torch.from_numpy(y[te])), batch_size=128)

    model = CSIClassifier(len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_va, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for bx, by in tr_loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        model.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for bx, by in va_loader:
                ok += (model(bx).argmax(dim=1) == by).sum().item()
                tot += len(by)
        va_acc = ok / max(tot, 1)
        if va_acc >= best_va:
            best_va = va_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    ok, tot = 0, 0
    with torch.no_grad():
        for bx, by in te_loader:
            ok += (model(bx).argmax(dim=1) == by).sum().item()
            tot += len(by)
    te_acc = ok / max(tot, 1)
    print(f"[{name}] classes={classes} | val_acc={best_va:.3f} | heldout_test_acc={te_acc:.3f}")
    print("  counts:", dict(Counter(classes[i] for i in y)))


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    X1, y1, c1 = load_d1_clean()
    train_and_eval_clf("D1 Canonical Activity", X1, y1, c1, epochs=15, lr=1e-3)

    X2, y2, c2 = load_d2_clean()
    train_and_eval_clf("D2 Physiological", X2, y2, c2, epochs=15, lr=1e-3)

    X3, y3 = load_d3_clean()
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X3))
    n_te = max(1, int(0.15 * len(X3)))
    n_va = max(1, int(0.15 * len(X3)))
    te_i, va_i, tr_i = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]

    y_mean = y3[tr_i].mean(axis=0, keepdims=True)
    y_std = y3[tr_i].std(axis=0, keepdims=True) + 1e-6
    y3_norm = (y3 - y_mean) / y_std

    tr_l = DataLoader(TensorDataset(torch.from_numpy(X3[tr_i]), torch.from_numpy(y3_norm[tr_i])), batch_size=64, shuffle=True)
    reg = nn.Sequential(
        nn.Conv1d(90, 128, kernel_size=5, padding=2),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.MaxPool1d(2),
        nn.Conv1d(128, 128, kernel_size=3, padding=1),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(128, 2),
    )
    opt = torch.optim.AdamW(reg.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    for _ in range(25):
        reg.train()
        for bx, by in tr_l:
            opt.zero_grad()
            loss = loss_fn(reg(bx.transpose(1, 2)), by)
            loss.backward()
            opt.step()
    reg.eval()
    with torch.no_grad():
        pred_norm = reg(torch.from_numpy(X3[te_i]).transpose(1, 2)).numpy()
    pred_m = pred_norm * y_std + y_mean
    errs = np.linalg.norm(pred_m - y3[te_i], axis=1)
    print(f"[D3 Spatial Heldout] mean_err={errs.mean():.3f} m | median_err={np.median(errs):.3f} m")


if __name__ == "__main__":
    main()
