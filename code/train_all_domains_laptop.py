import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
PROC_DIR = os.path.join(BASE_DIR, "data_processed")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
EMOTION_CLASSES = ["happy", "sad", "neutral", "angry"]


def log(msg: str):
    print(msg, flush=True)


def normalize_windows(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] == 0:
        return x
    mean_t = x.mean(axis=1, keepdims=True)
    std_t = x.std(axis=1, keepdims=True)
    return (x - mean_t) / (std_t + 1e-6)


def encode_labels_global(raw_y, label_map: dict) -> np.ndarray:
    out = []
    for val in raw_y:
        key = str(val.item() if hasattr(val, "item") else val)
        if key not in label_map:
            label_map[key] = len(label_map)
        out.append(label_map[key])
    return np.array(out, dtype=np.int64)


def load_classification_domain(domain_dir: str, name: str):
    Xs, ys = [], []
    label_map = {}
    if not os.path.isdir(domain_dir):
        log(f"[{name}] Directory missing: {domain_dir}")
        return None, None, label_map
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
        log(f"[{name}] Loading + normalizing {fname} ({n} samples)...")
        Xs.append(normalize_windows(X[:n]))
        ys.append(encode_labels_global(y[:n], label_map))
    if not Xs:
        return None, None, label_map
    return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0), label_map


def load_spatial_domain(domain_dir: str):
    x_path = os.path.join(domain_dir, "csi_indoor_loc_X.npy")
    m_path = os.path.join(domain_dir, "manifest.csv")
    if not (os.path.exists(x_path) and os.path.exists(m_path)):
        return None, None
    log("[D3 Spatial] Loading + normalizing csi_indoor_loc_X.npy...")
    X = np.load(x_path, mmap_mode="r")
    df = pd.read_csv(m_path)
    n = min(len(X), len(df))
    coords = df[["x_m", "y_m"]].iloc[:n].to_numpy(dtype=np.float32)
    valid = np.isfinite(coords).all(axis=1)
    return normalize_windows(X[:n][valid]), coords[valid]


def load_emotion_domain(emotion_dir: str):
    log("[D4 Emotion] Loading + normalizing wifi_emotion_X.npy & splits_contiguous.npz...")
    x_path = os.path.join(emotion_dir, "wifi_emotion_X.npy")
    y_path = os.path.join(emotion_dir, "wifi_emotion_y.npy")
    s_path = os.path.join(emotion_dir, "splits_contiguous.npz")
    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    splits = np.load(s_path)
    return (
        normalize_windows(X),
        np.asarray(y, dtype=np.int64),
        splits["train_idx"],
        splits["val_idx"],
        splits["test_idx"],
    )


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


def save_checkpoint(model, path, status="ok", stage=0, epoch=0, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "status": status,
        "stage": stage,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    log(f"[CHECKPOINT SAVED -> {status}] {path}")


def eval_emotion(model, loader, device):
    model.eval()
    correct, total = 0, 0
    preds_all, targs_all = [], []
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            preds = model(bx, "d4").argmax(dim=1)
            correct += (preds == by).sum().item()
            total += len(by)
            preds_all.append(preds.cpu().numpy())
            targs_all.append(by.cpu().numpy())
    if not targs_all:
        return 0.0, 0.0, [0.0] * 4
    yt = np.concatenate(targs_all)
    yp = np.concatenate(preds_all)
    f1s = []
    for c in range(4):
        tp = np.sum((yp == c) & (yt == c))
        fp = np.sum((yp == c) & (yt != c))
        fn = np.sum((yp != c) & (yt == c))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return (correct / max(total, 1)), float(np.mean(f1s)), f1s


def set_backbone_frozen(model: MultiDomainCSINet, frozen: bool):
    for p in model.encoder.parameters():
        p.requires_grad = not frozen
    for p in model.lstm.parameters():
        p.requires_grad = not frozen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-epochs", type=int, default=6)
    parser.add_argument("--stage2-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d4-lr", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device("cpu")
    log(f"Starting Two-Stage CPU Training | threads={args.threads} | batch_size={args.batch_size}")

    ckpt_path = os.path.join(CKPT_DIR, "full_multidomain_laptop_v2.pt")
    best_ckpt_path = os.path.join(CKPT_DIR, "full_multidomain_laptop_v2_best_d4.pt")
    fail_ckpt_path = os.path.join(CKPT_DIR, "full_multidomain_laptop_v2_partial_failed.pt")

    X1, y1, map1 = load_classification_domain(os.path.join(PROC_DIR, "domain1_activity"), "D1 Activity")
    X2, y2, map2 = load_classification_domain(os.path.join(PROC_DIR, "domain2_physiological"), "D2 Phys")
    X3, y3 = load_spatial_domain(os.path.join(PROC_DIR, "domain3_spatial"))
    X4, y4, tr4, va4, te4 = load_emotion_domain(os.path.join(PROC_DIR, "domain4_emotion"))

    n_d1 = max(2, len(map1), int(y1.max()) + 1 if y1 is not None and len(y1) else 6)
    n_d2 = max(2, len(map2), int(y2.max()) + 1 if y2 is not None and len(y2) else 6)
    log(f"Classes -> D1: {n_d1} {list(map1.keys())} | D2: {n_d2} {list(map2.keys())} | D4: 4")

    model = MultiDomainCSINet(n_d1=n_d1, n_d2=n_d2, n_d4=4).to(device)
    save_checkpoint(model, fail_ckpt_path, status="initialized", stage=0, epoch=0, extra={"n_d1": n_d1, "n_d2": n_d2})

    stage1_loaders = {}
    if X1 is not None and len(X1) > 0:
        stage1_loaders["d1"] = DataLoader(TensorDataset(torch.from_numpy(X1), torch.from_numpy(y1)), batch_size=args.batch_size, shuffle=True)
    if X2 is not None and len(X2) > 0:
        stage1_loaders["d2"] = DataLoader(TensorDataset(torch.from_numpy(X2), torch.from_numpy(y2)), batch_size=args.batch_size, shuffle=True)
    if X3 is not None and len(X3) > 0:
        stage1_loaders["d3"] = DataLoader(TensorDataset(torch.from_numpy(X3), torch.from_numpy(y3)), batch_size=args.batch_size, shuffle=True)

    d4_tr_loader = DataLoader(TensorDataset(torch.from_numpy(X4[tr4]), torch.from_numpy(y4[tr4])), batch_size=min(args.batch_size, 32), shuffle=True)
    d4_va_loader = DataLoader(TensorDataset(torch.from_numpy(X4[va4]), torch.from_numpy(y4[va4])), batch_size=64, shuffle=False)
    d4_te_loader = DataLoader(TensorDataset(torch.from_numpy(X4[te4]), torch.from_numpy(y4[te4])), batch_size=64, shuffle=False)

    d4_counts = np.bincount(y4[tr4], minlength=4)
    d4_weights = torch.tensor(len(y4[tr4]) / (4.0 * np.maximum(d4_counts, 1)), dtype=torch.float32, device=device)

    crit_ce = nn.CrossEntropyLoss()
    crit_d4 = nn.CrossEntropyLoss(weight=d4_weights)
    crit_d3 = nn.SmoothL1Loss()

    best_va_f1 = -1.0
    current_stage = 1
    current_ep = 0

    try:
        if stage1_loaders and args.stage1_epochs > 0:
            set_backbone_frozen(model, frozen=False)
            opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            for ep in range(1, args.stage1_epochs + 1):
                current_stage, current_ep = 1, ep
                t0 = time.time()
                model.train()
                iters = {k: iter(v) for k, v in stage1_loaders.items()}
                max_steps = max(len(v) for v in stage1_loaders.values())
                running_loss = {k: 0.0 for k in stage1_loaders}
                step_counts = {k: 0 for k in stage1_loaders}

                for step_idx in range(1, max_steps + 1):
                    for k in stage1_loaders:
                        try:
                            bx, by = next(iters[k])
                        except StopIteration:
                            iters[k] = iter(stage1_loaders[k])
                            bx, by = next(iters[k])
                        bx, by = bx.to(device), by.to(device)
                        opt1.zero_grad()
                        out = model(bx, k)
                        loss = (0.1 * crit_d3(out, by)) if k == "d3" else crit_ce(out, by)
                        loss.backward()
                        opt1.step()
                        running_loss[k] += loss.item()
                        step_counts[k] += 1

                    if step_idx % 35 == 0 or step_idx == max_steps:
                        log(f"  [Stage 1 Ep {ep:02d}] step {step_idx}/{max_steps} ({time.time() - t0:.1f}s)")

                summary = " | ".join(f"{k}_loss={running_loss[k]/max(step_counts[k],1):.4f}" for k in stage1_loaders)
                log(f"Stage 1 Epoch {ep:02d}/{args.stage1_epochs:02d} ({time.time() - t0:.1f}s) | {summary}")
                save_checkpoint(model, ckpt_path, status="stage1_epoch", stage=1, epoch=ep, extra={"n_d1": n_d1, "n_d2": n_d2})

        set_backbone_frozen(model, frozen=True)
        opt2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.d4_lr, weight_decay=1e-4)
        for ep in range(1, args.stage2_epochs + 1):
            current_stage, current_ep = 2, ep
            t0 = time.time()
            model.train()
            tr_loss, tr_ok, tr_tot = 0.0, 0, 0
            for bx, by in d4_tr_loader:
                bx, by = bx.to(device), by.to(device)
                opt2.zero_grad()
                out = model(bx, "d4")
                loss = crit_d4(out, by)
                loss.backward()
                opt2.step()
                tr_loss += loss.item() * len(by)
                tr_ok += (out.argmax(dim=1) == by).sum().item()
                tr_tot += len(by)

            va_acc, va_f1, _ = eval_emotion(model, d4_va_loader, device)
            log(
                f"Stage 2 Epoch {ep:02d}/{args.stage2_epochs:02d} ({time.time() - t0:.1f}s) | "
                f"d4_train_loss={tr_loss/max(tr_tot,1):.4f} | d4_train_acc={tr_ok/max(tr_tot,1):.3f} | "
                f"d4_val_acc={va_acc:.3f} | d4_val_f1={va_f1:.3f}"
            )
            save_checkpoint(model, ckpt_path, status="stage2_epoch", stage=2, epoch=ep, extra={"n_d1": n_d1, "n_d2": n_d2})
            if va_f1 >= best_va_f1:
                best_va_f1 = va_f1
                save_checkpoint(model, best_ckpt_path, status="best_d4", stage=2, epoch=ep, extra={"n_d1": n_d1, "n_d2": n_d2, "val_f1": va_f1})

        saved = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(saved["model_state_dict"])
        te_acc, te_f1, per_f1 = eval_emotion(model, d4_te_loader, device)
        log(f"\nDomain 4 Test Acc: {te_acc:.3f} | Test Macro-F1: {te_f1:.3f}")
        for name, val in zip(EMOTION_CLASSES, per_f1):
            log(f"  {name:<8s}: F1 = {val:.3f}")

    except BaseException as exc:
        log(f"\n[ERROR / INTERRUPT at stage {current_stage} epoch {current_ep}]: {type(exc).__name__}: {exc}")
        save_checkpoint(
            model,
            fail_ckpt_path,
            status=f"failed_s{current_stage}_e{current_ep}",
            stage=current_stage,
            epoch=current_ep,
            extra={"n_d1": n_d1, "n_d2": n_d2, "error": str(exc)},
        )
        raise
    finally:
        if not os.path.exists(ckpt_path):
            save_checkpoint(model, ckpt_path, status="finally_fallback", stage=current_stage, epoch=current_ep, extra={"n_d1": n_d1, "n_d2": n_d2})


if __name__ == "__main__":
    main()
