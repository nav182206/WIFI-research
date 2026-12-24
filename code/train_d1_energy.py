import os
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
PROC_DIR = os.path.join(BASE_DIR, "data_processed", "domain1_activity")
SKIP_D1 = {"all_features", "train_features", "test_features", "val_features"}
CLASSES = ["empty", "standing", "sitting", "walking"]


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


def make_features(arr: np.ndarray):
    x = np.asarray(arr, dtype=np.float32)
    # Global window log-RMS energy per subcarrier (1 value per subcarrier -> (N, 90))
    rms_sub = np.sqrt((x ** 2).mean(axis=1) + 1e-12)
    log_rms_sub = np.log(rms_sub + 1e-6)
    g_mean = log_rms_sub.mean(axis=0, keepdims=True)
    g_std = log_rms_sub.std(axis=0, keepdims=True) + 1e-6
    energy_feat = ((log_rms_sub - g_mean) / g_std).astype(np.float32)

    # Normalized temporal sequence + first difference -> (N, 200, 180)
    mean_t = x.mean(axis=1, keepdims=True)
    std_t = x.std(axis=1, keepdims=True)
    norm = (x - mean_t) / (std_t + 1e-6)
    diff_t = np.zeros_like(norm)
    diff_t[:, 1:, :] = norm[:, 1:, :] - norm[:, :-1, :]
    diff_norm = diff_t / (diff_t.std(axis=1, keepdims=True) + 1e-6)
    seq_feat = np.concatenate([norm, diff_norm], axis=2).astype(np.float32)
    return seq_feat, energy_feat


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
    seqs, ens, ys, srcs = [], [], [], []
    for fname in sorted(os.listdir(PROC_DIR)):
        if not fname.endswith("_X.npy"):
            continue
        y_path = os.path.join(PROC_DIR, fname[:-6] + "_y.npy")
        if not os.path.exists(y_path):
            continue
        X = np.load(os.path.join(PROC_DIR, fname), mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        n = min(len(X), len(y))
        mapped = [canonical_d1(str(v.item() if hasattr(v, "item") else v)) for v in y[:n]]
        keep = [i for i, m in enumerate(mapped) if m is not None]
        if keep:
            s_f, e_f = make_features(X[:n][keep])
            seqs.append(s_f)
            ens.append(e_f)
            ys.extend(mapped[i] for i in keep)
            srcs.extend([fname] * len(keep))
    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    return (
        np.concatenate(seqs, axis=0),
        np.concatenate(ens, axis=0),
        np.array([cls_to_id[c] for c in ys], dtype=np.int64),
        np.array(srcs),
    )


class D1EnergySeqNet(nn.Module):
    def __init__(self, seq_ch: int, e_dim: int, n_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(seq_ch, 192, kernel_size=5, padding=2),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(192, 192, kernel_size=3, padding=1),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(192, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.e_proj = nn.Sequential(
            nn.Linear(e_dim, 64),
            nn.GELU(),
        )
        # seq mean (256) + seq max (256) + energy proj (64) = 576
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(576, 192),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(192, n_classes),
        )

    def forward(self, x_seq: torch.Tensor, x_e: torch.Tensor) -> torch.Tensor:
        h = self.conv(x_seq.transpose(1, 2))
        seq, _ = self.lstm(h.transpose(1, 2))
        feat = torch.cat([seq.mean(dim=1), seq.max(dim=1).values, self.e_proj(x_e)], dim=1)
        return self.head(feat)


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    X_seq, X_e, y, srcs = load_d1()
    tr, va, te = stratified_split(y)

    counts = np.bincount(y[tr], minlength=len(CLASSES))
    weights = torch.tensor(len(y[tr]) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)

    tr_l = DataLoader(TensorDataset(torch.from_numpy(X_seq[tr]), torch.from_numpy(X_e[tr]), torch.from_numpy(y[tr])), batch_size=64, shuffle=True)
    va_l = DataLoader(TensorDataset(torch.from_numpy(X_seq[va]), torch.from_numpy(X_e[va]), torch.from_numpy(y[va])), batch_size=128)
    te_l = DataLoader(TensorDataset(torch.from_numpy(X_seq[te]), torch.from_numpy(X_e[te]), torch.from_numpy(y[te])), batch_size=128)

    model = D1EnergySeqNet(seq_ch=180, e_dim=90, n_classes=len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    crit = nn.CrossEntropyLoss(weight=weights)

    best_va, best_st = -1.0, None
    for ep in range(1, 26):
        model.train()
        for bs, be, by in tr_l:
            opt.zero_grad()
            loss = crit(model(bs, be), by)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for bs, be, by in va_l:
                ok += (model(bs, be).argmax(dim=1) == by).sum().item()
                tot += len(by)
        va_acc = ok / max(tot, 1)
        if va_acc >= best_va:
            best_va = va_acc
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (5, 10, 15, 20, 25):
            print(f"Ep {ep:02d}/25 | val_acc={va_acc:.3f}", flush=True)

    model.load_state_dict(best_st)
    model.eval()
    preds = []
    with torch.no_grad():
        for bs, be, _ in te_l:
            preds.append(model(bs, be).argmax(dim=1).numpy())
    yp = np.concatenate(preds)
    yt = y[te]
    te_srcs = srcs[te]

    print(f"\nOverall D1 Test Acc: {(yp == yt).mean():.3f} ({(yp == yt).sum()}/{len(yt)})")
    for i, c in enumerate(CLASSES):
        mask = yt == i
        acc_c = (yp[mask] == i).mean() if mask.sum() > 0 else 0.0
        print(f"  {c:<10s}: {acc_c:.3f} ({(yp[mask] == i).sum()}/{mask.sum()})")

    src_ok, src_tot = defaultdict(int), defaultdict(int)
    for s, t, p in zip(te_srcs, yt, yp):
        src_tot[s] += 1
        if t == p:
            src_ok[s] += 1
    print("\nBy source file on test split:")
    for s in sorted(src_tot):
        print(f"  {s:<25s}: {src_ok[s]/src_tot[s]:.3f} ({src_ok[s]}/{src_tot[s]})")


if __name__ == "__main__":
    main()
