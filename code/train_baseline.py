import argparse
import csv
import hashlib
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROC_ROOT = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed"


def assign_split(row: dict, val_ratio: float = 0.15, test_ratio: float = 0.15) -> str:
    sp = (row.get("split") or "").strip().lower()
    if sp in ("train", "val", "test"):
        return sp
    group_key = f"{row.get('dataset', '')}::{row.get('source_file', row.get('window_id', ''))}"
    digest = hashlib.md5(group_key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


class CSIDomainDataset(Dataset):
    def __init__(self, domain: str, split: str, label_to_idx: dict = None):
        self.domain_dir = os.path.join(PROC_ROOT, domain)
        manifest_path = os.path.join(self.domain_dir, "manifest.csv")

        arrays = {}
        for fn in os.listdir(self.domain_dir):
            if fn.endswith("_X.npy"):
                prefix = fn[:-6]
                arrays[prefix] = np.load(os.path.join(self.domain_dir, fn), mmap_mode="r")

        # Map each dataset prefix to its slice index inside X.npy
        # Note: ut_har has separate train/val/test files
        self.samples = []
        per_prefix_cursor = {k: 0 for k in arrays}

        with open(manifest_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        # Reconstruct row index per dataset source_file order
        source_indices = {}
        for i, r in enumerate(rows):
            ds = r.get("dataset", "")
            sp = (r.get("split") or "").strip()
            key = f"{ds}_{sp}" if ds == "ut_har" and sp in ("train", "val", "test") else ds
            idx_in_arr = source_indices.get(key, 0)
            source_indices[key] = idx_in_arr + 1

            if key in arrays and idx_in_arr < len(arrays[key]):
                if assign_split(r) == split:
                    self.samples.append((key, idx_in_arr, r.get("label", "unknown")))

        if label_to_idx is None:
            uniq = sorted({lbl for _, _, lbl in self.samples})
            self.label_to_idx = {lbl: i for i, lbl in enumerate(uniq)}
        else:
            self.label_to_idx = label_to_idx

        self.arrays = arrays
        self.filtered = [
            (k, idx, self.label_to_idx[lbl])
            for k, idx, lbl in self.samples
            if lbl in self.label_to_idx
        ]

    def __len__(self):
        return len(self.filtered)

    def __getitem__(self, i):
        k, idx, y = self.filtered[i]
        # (200, 90) -> channels-first (90, 200) for Conv1d
        x = np.asarray(self.arrays[k][idx], dtype=np.float32).T
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


class CSI1DCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="domain2_physiological",
                        choices=["domain1_activity", "domain2_physiological", "domain3_spatial"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_ds = CSIDomainDataset(args.domain, "train")
    val_ds = CSIDomainDataset(args.domain, "val", label_to_idx=train_ds.label_to_idx)
    num_classes = len(train_ds.label_to_idx)

    print(f"Domain: {args.domain} | Classes: {num_classes} | Train: {len(train_ds)} | Val: {len(val_ds)}")
    if len(train_ds) == 0 or num_classes < 2:
        print("Not enough training samples or classes for classification baseline.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = CSI1DCNN(in_channels=90, num_classes=num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_ok, tr_tot = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            out = model(bx)
            loss = crit(out, by)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(by)
            tr_ok += (out.argmax(dim=1) == by).sum().item()
            tr_tot += len(by)

        model.eval()
        va_ok, va_tot = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                va_ok += (out.argmax(dim=1) == by).sum().item()
                va_tot += len(by)

        va_acc = (va_ok / va_tot) if va_tot else 0.0
        print(f"Epoch {ep:02d}/{args.epochs:02d} | train_loss={tr_loss/max(tr_tot,1):.4f} | train_acc={tr_ok/max(tr_tot,1):.3f} | val_acc={va_acc:.3f}")


if __name__ == "__main__":
    main()

