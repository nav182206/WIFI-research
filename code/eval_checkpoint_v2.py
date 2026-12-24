import os
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
PROC_DIR = os.path.join(BASE_DIR, "data_processed")
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "full_multidomain_laptop_v2.pt")
EMOTION_CLASSES = ["happy", "sad", "neutral", "angry"]


def normalize_windows(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] == 0:
        return x
    mean_t = x.mean(axis=1, keepdims=True)
    std_t = x.std(axis=1, keepdims=True)
    return (x - mean_t) / (std_t + 1e-6)


def load_clf_with_names(domain_dir: str):
    Xs, labels = [], []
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
        n = min(len(X), len(y))
        if n == 0:
            continue
        Xs.append(normalize_windows(X[:n]))
        labels.extend(str(v.item() if hasattr(v, "item") else v) for v in y[:n])
    if not Xs:
        return None, []
    return np.concatenate(Xs, axis=0), labels


def load_spatial(domain_dir: str):
    x_path = os.path.join(domain_dir, "csi_indoor_loc_X.npy")
    m_path = os.path.join(domain_dir, "manifest.csv")
    X = np.load(x_path, mmap_mode="r")
    df = pd.read_csv(m_path)
    n = min(len(X), len(df))
    coords = df[["x_m", "y_m"]].iloc[:n].to_numpy(dtype=np.float32)
    valid = np.isfinite(coords).all(axis=1)
    return normalize_windows(X[:n][valid]), coords[valid]


class MultiDomainCSINet(nn.Module):
    def __init__(self, n_d1: int, n_d2: int, n_d4: int = 4):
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
        self.d4_drop = nn.Dropout(0.3)
        self.head_d4 = nn.Linear(128, n_d4)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x.transpose(1, 2))
        seq_out, _ = self.lstm(h.transpose(1, 2))
        return seq_out.mean(dim=1)

    def forward(self, x: torch.Tensor, head: str) -> torch.Tensor:
        emb = self.encode(x)
        if head == "d1":
            return self.head_d1(emb)
        if head == "d2":
            return self.head_d2(emb)
        if head == "d3":
            return self.head_d3(emb)
        return self.head_d4(self.d4_drop(emb))


def main():
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    n_d1 = ckpt.get("n_d1", 48)
    n_d2 = ckpt.get("n_d2", 5)

    model = MultiDomainCSINet(n_d1=n_d1, n_d2=n_d2, n_d4=4)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Reconstruct exact global label maps used during training
    X1, raw_y1 = load_clf_with_names(os.path.join(PROC_DIR, "domain1_activity"))
    map1 = {}
    y1 = np.array([map1.setdefault(k, len(map1)) for k in raw_y1], dtype=np.int64)

    X2, raw_y2 = load_clf_with_names(os.path.join(PROC_DIR, "domain2_physiological"))
    map2 = {}
    y2 = np.array([map2.setdefault(k, len(map2)) for k in raw_y2], dtype=np.int64)

    X3, y3 = load_spatial(os.path.join(PROC_DIR, "domain3_spatial"))

    with torch.no_grad():
        # D1 accuracy
        l1 = DataLoader(TensorDataset(torch.from_numpy(X1), torch.from_numpy(y1)), batch_size=128)
        ok1, tot1 = 0, 0
        for bx, by in l1:
            ok1 += (model(bx, "d1").argmax(dim=1) == by).sum().item()
            tot1 += len(by)
        print(f"D1 Activity   : acc={ok1/max(tot1,1):.3f} ({ok1}/{tot1}) | classes={len(map1)}")
        print("  Top D1 counts:", Counter(raw_y1).most_common(8))

        # D2 accuracy
        l2 = DataLoader(TensorDataset(torch.from_numpy(X2), torch.from_numpy(y2)), batch_size=128)
        ok2, tot2 = 0, 0
        for bx, by in l2:
            ok2 += (model(bx, "d2").argmax(dim=1) == by).sum().item()
            tot2 += len(by)
        print(f"D2 Phys       : acc={ok2/max(tot2,1):.3f} ({ok2}/{tot2}) | classes={len(map2)}")
        print("  D2 counts    :", dict(Counter(raw_y2)))

        # D3 Euclidean distance error in meters
        l3 = DataLoader(TensorDataset(torch.from_numpy(X3), torch.from_numpy(y3)), batch_size=128)
        errs = []
        for bx, by in l3:
            pred = model(bx, "d3").numpy()
            gt = by.numpy()
            errs.append(np.linalg.norm(pred - gt, axis=1))
        all_errs = np.concatenate(errs)
        print(f"D3 Spatial    : mean_err={all_errs.mean():.3f} m | median_err={np.median(all_errs):.3f} m")


if __name__ == "__main__":
    main()
