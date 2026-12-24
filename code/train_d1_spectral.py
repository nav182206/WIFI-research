import os
from collections import Counter, defaultdict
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
    x = np.asarray(arr, dtype=np.float32)  # (N, 200, 90)

    # 1. Global window log-RMS per subcarrier -> (N, 90)
    rms_sub = np.sqrt((x ** 2).mean(axis=1) + 1e-12)
    log_rms = np.log(rms_sub + 1e-6)
    e_feat = ((log_rms - log_rms.mean(axis=0, keepdims=True)) / (log_rms.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)

    # 2. Normalized CSI + 1st diff + 2nd diff (acceleration) across time -> (N, 200, 270)
    mean_t = x.mean(axis=1, keepdims=True)
    std_t = x.std(axis=1, keepdims=True) + 1e-6
    norm = (x - mean_t) / std_t

    d1 = np.zeros_like(norm)
    d1[:, 1:, :] = norm[:, 1:, :] - norm[:, :-1, :]
    d1 /= (d1.std(axis=1, keepdims=True) + 1e-6)

    d2 = np.zeros_like(norm)
    d2[:, 2:, :] = d1[:, 2:, :] - d1[:, 1:-1, :]
    d2 /= (d2.std(axis=1, keepdims=True) + 1e-6)

    # 3. FFT magnitude bins (first 16 frequency bins along time axis=1) -> (N, 16, 90)
    fft_mag = np.abs(np.fft.rfft(norm, axis=1))[:, :16, :]
    fft_log = np.log1p(fft_mag)
    fft_norm = ((fft_log - fft_log.mean(axis=0, keepdims=True)) / (fft_log.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)

    seq_feat = np.concatenate([norm, d1, d2], axis=2).astype(np.float32)
    return seq_feat, fft_norm, e_feat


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
    seqs, ffts, ens, ys, srcs, raws = [], [], [], [], [], []
    for fname in sorted(os.listdir(PROC_DIR)):
        if not fname.endswith("_X.npy"):
            continue
        y_path = os.path.join(PROC_DIR, fname[:-6] + "_y.npy")
        if not os.path.exists(y_path):
            continue
        X = np.load(os.path.join(PROC_DIR, fname), mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        n = min(len(X), len(y))
        raw_strs = [str(v.item() if hasattr(v, "item") else v) for v in y[:n]]
        mapped = [canonical_d1(s) for s in raw_strs]
        keep = [i for i, m in enumerate(mapped) if m is not None]
        if keep:
            s_f, f_f, e_f = make_features(X[:n][keep])
            seqs.append(s_f)
            ffts.append(f_f)
            ens.append(e_f)
            ys.extend(mapped[i] for i in keep)
            srcs.extend([fname] * len(keep))
            raws.extend(raw_strs[i] for i in keep)
    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    return (
        np.concatenate(seqs, axis=0),
        np.concatenate(ffts, axis=0),
        np.concatenate(ens, axis=0),
        np.array([cls_to_id[c] for c in ys], dtype=np.int64),
        np.array(srcs),
        np.array(raws),
    )


class D1SpecNet(nn.Module):
    def __init__(self, seq_ch: int, fft_ch: int, e_dim: int, n_classes: int):
        super().__init__()
        self.t_conv = nn.Sequential(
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
        self.f_conv = nn.Sequential(
            nn.Conv1d(fft_ch, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.e_proj = nn.Sequential(
            nn.Linear(e_dim, 64),
            nn.GELU(),
        )
        # 256 + 256 + 96 + 64 = 672
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(672, 224),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(224, n_classes),
        )

    def forward(self, xs: torch.Tensor, xf: torch.Tensor, xe: torch.Tensor) -> torch.Tensor:
        ht = self.t_conv(xs.transpose(1, 2))
        seq, _ = self.lstm(ht.transpose(1, 2))
        hf = self.f_conv(xf)
        feat = torch.cat([seq.mean(dim=1), seq.max(dim=1).values, hf, self.e_proj(xe)], dim=1)
        return self.head(feat)


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    Xs, Xf, Xe, y, srcs, raws = load_d1()
    tr, va, te = stratified_split(y)

    counts = np.bincount(y[tr], minlength=len(CLASSES))
    weights = torch.tensor(len(y[tr]) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)

    tr_l = DataLoader(TensorDataset(torch.from_numpy(Xs[tr]), torch.from_numpy(Xf[tr]), torch.from_numpy(Xe[tr]), torch.from_numpy(y[tr])), batch_size=64, shuffle=True)
    va_l = DataLoader(TensorDataset(torch.from_numpy(Xs[va]), torch.from_numpy(Xf[va]), torch.from_numpy(Xe[va]), torch.from_numpy(y[va])), batch_size=128)
    te_l = DataLoader(TensorDataset(torch.from_numpy(Xs[te]), torch.from_numpy(Xf[te]), torch.from_numpy(Xe[te]), torch.from_numpy(y[te])), batch_size=128)

    model = D1SpecNet(seq_ch=270, fft_ch=16, e_dim=90, n_classes=len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    crit = nn.CrossEntropyLoss(weight=weights)

    best_va, best_st = -1.0, None
    for ep in range(1, 31):
        model.train()
        for bs, bf, be, by in tr_l:
            opt.zero_grad()
            loss = crit(model(bs, bf, be), by)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for bs, bf, be, by in va_l:
                ok += (model(bs, bf, be).argmax(dim=1) == by).sum().item()
                tot += len(by)
        va_acc = ok / max(tot, 1)
        if va_acc >= best_va:
            best_va = va_acc
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (10, 20, 30):
            print(f"Ep {ep:02d}/30 | val_acc={va_acc:.3f}", flush=True)

    model.load_state_dict(best_st)
    model.eval()
    preds = []
    with torch.no_grad():
        for bs, bf, be, _ in te_l:
            preds.append(model(bs, bf, be).argmax(dim=1).numpy())
    yp = np.concatenate(preds)
    yt = y[te]
    te_srcs = srcs[te]
    te_raws = raws[te]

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
    print("\nBy source file:")
    for s in sorted(src_tot):
        print(f"  {s:<25s}: {src_ok[s]/src_tot[s]:.3f} ({src_ok[s]}/{src_tot[s]})")

    # Top raw labels misclassified on test split
    bad_raws = Counter(r for r, t, p in zip(te_raws, yt, yp) if t != p)
    print("\nTop misclassified raw labels:", bad_raws.most_common(8))


if __name__ == "__main__":
    main()
