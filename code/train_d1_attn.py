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
    x = np.asarray(arr, dtype=np.float32)  # (N, 200, 90)

    sub_spread_t = x.std(axis=2, keepdims=True)
    sub_spread_norm = ((sub_spread_t - sub_spread_t.mean(axis=1, keepdims=True)) / (sub_spread_t.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)

    rms_sub = np.sqrt((x ** 2).mean(axis=1) + 1e-12)
    std_sub = x.std(axis=1) + 1e-6
    rng_sub = (x.max(axis=1) - x.min(axis=1)) + 1e-6
    p90_p10_sub = (np.percentile(x, 90, axis=1) - np.percentile(x, 10, axis=1)) + 1e-6
    g_raw = np.concatenate(
        [np.log(rms_sub + 1e-6), np.log(std_sub), np.log(rng_sub), np.log(p90_p10_sub)],
        axis=1,
    )
    g_feat = ((g_raw - g_raw.mean(axis=0, keepdims=True)) / (g_raw.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)

    mean_t = x.mean(axis=1, keepdims=True)
    std_t = x.std(axis=1, keepdims=True) + 1e-6
    norm = (x - mean_t) / std_t

    d1 = np.zeros_like(norm)
    d1[:, 1:, :] = norm[:, 1:, :] - norm[:, :-1, :]
    d1 /= (d1.std(axis=1, keepdims=True) + 1e-6)

    d2 = np.zeros_like(norm)
    d2[:, 2:, :] = d1[:, 2:, :] - d1[:, 1:-1, :]
    d2 /= (d2.std(axis=1, keepdims=True) + 1e-6)

    seq_feat = np.concatenate([norm, d1, d2, sub_spread_norm], axis=2).astype(np.float32)

    fft_mag = np.abs(np.fft.rfft(norm, axis=1))[:, :24, :]
    fft_log = np.log1p(fft_mag)
    fft_norm = ((fft_log - fft_log.mean(axis=0, keepdims=True)) / (fft_log.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)

    return seq_feat, fft_norm, g_feat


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
    seqs, ffts, gs, ys, srcs = [], [], [], [], []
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
            s_f, f_f, g_f = make_features(X[:n][keep])
            seqs.append(s_f)
            ffts.append(f_f)
            gs.append(g_f)
            ys.extend(mapped[i] for i in keep)
            srcs.extend([fname] * len(keep))
    cls_to_id = {c: i for i, c in enumerate(CLASSES)}
    return (
        np.concatenate(seqs, axis=0),
        np.concatenate(ffts, axis=0),
        np.concatenate(gs, axis=0),
        np.array([cls_to_id[c] for c in ys], dtype=np.int64),
        np.array(srcs),
    )


class D1AttnNet(nn.Module):
    def __init__(self, seq_ch: int, fft_ch: int, g_dim: int, n_classes: int):
        super().__init__()
        self.t_conv = nn.Sequential(
            nn.Conv1d(seq_ch, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(256, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.attn = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.f_conv = nn.Sequential(
            nn.Conv1d(fft_ch, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.g_proj = nn.Sequential(
            nn.Linear(g_dim, 160),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        # mean (256) + max (256) + attn (256) + fft (128) + g (160) = 1056
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1056, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        )

    def forward(self, xs: torch.Tensor, xf: torch.Tensor, xg: torch.Tensor) -> torch.Tensor:
        ht = self.t_conv(xs.transpose(1, 2))
        seq, _ = self.lstm(ht.transpose(1, 2))
        w = torch.softmax(self.attn(seq).squeeze(-1), dim=1).unsqueeze(-1)
        attn_pool = (seq * w).sum(dim=1)
        hf = self.f_conv(xf)
        feat = torch.cat([seq.mean(dim=1), seq.max(dim=1).values, attn_pool, hf, self.g_proj(xg)], dim=1)
        return self.head(feat)


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    Xs, Xf, Xg, y, srcs = load_d1()
    tr, va, te = stratified_split(y)

    counts = np.bincount(y[tr], minlength=len(CLASSES))
    w_raw = (len(y[tr]) / (len(CLASSES) * np.maximum(counts, 1))) ** 0.25
    weights = torch.tensor(w_raw / w_raw.mean(), dtype=torch.float32)

    tr_l = DataLoader(TensorDataset(torch.from_numpy(Xs[tr]), torch.from_numpy(Xf[tr]), torch.from_numpy(Xg[tr]), torch.from_numpy(y[tr])), batch_size=64, shuffle=True)
    va_l = DataLoader(TensorDataset(torch.from_numpy(Xs[va]), torch.from_numpy(Xf[va]), torch.from_numpy(Xg[va]), torch.from_numpy(y[va])), batch_size=128)
    te_l = DataLoader(TensorDataset(torch.from_numpy(Xs[te]), torch.from_numpy(Xf[te]), torch.from_numpy(Xg[te]), torch.from_numpy(y[te])), batch_size=128)

    model = D1AttnNet(seq_ch=271, fft_ch=24, g_dim=360, n_classes=len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    crit = nn.CrossEntropyLoss(weight=weights)

    best_va, best_st = -1.0, None
    for ep in range(1, 51):
        model.train()
        for bs, bf, bg, by in tr_l:
            opt.zero_grad()
            loss = crit(model(bs, bf, bg), by)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        ok, tot = 0, 0
        with torch.no_grad():
            for bs, bf, bg, by in va_l:
                ok += (model(bs, bf, bg).argmax(dim=1) == by).sum().item()
                tot += len(by)
        va_acc = ok / max(tot, 1)
        if va_acc >= best_va:
            best_va = va_acc
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (10, 25, 40, 50):
            print(f"Ep {ep:02d}/50 | val_acc={va_acc:.3f}", flush=True)

    model.load_state_dict(best_st)
    model.eval()
    preds = []
    with torch.no_grad():
        for bs, bf, bg, _ in te_l:
            preds.append(model(bs, bf, bg).argmax(dim=1).numpy())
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
    print("\nBy source file:")
    for s in sorted(src_tot):
        print(f"  {s:<25s}: {src_ok[s]/src_tot[s]:.3f} ({src_ok[s]}/{src_tot[s]})")


if __name__ == "__main__":
    main()
