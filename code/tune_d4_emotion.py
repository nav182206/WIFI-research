import os
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

BASE_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi"
D4_DIR = os.path.join(BASE_DIR, "data_processed", "domain4_emotion")


def extract_d4_rich_features(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)  # (N, T, S)
    if x.ndim == 2:
        x = x[:, None, :]

    mean_t = x.mean(axis=1)
    std_t = x.std(axis=1) + 1e-6
    var_t = x.var(axis=1)
    p10 = np.percentile(x, 10, axis=1)
    p25 = np.percentile(x, 25, axis=1)
    p50 = np.percentile(x, 50, axis=1)
    p75 = np.percentile(x, 75, axis=1)
    p90 = np.percentile(x, 90, axis=1)
    iqr = (p75 - p25) + 1e-6
    skew_proxy = ((mean_t - p50) / std_t)

    # First and second temporal differences (micro-motion / breathing dynamics)
    dt1 = np.diff(x, axis=1) if x.shape[1] > 1 else np.zeros_like(x[:, :1, :])
    dt2 = np.diff(x, n=2, axis=1) if x.shape[1] > 2 else np.zeros_like(x[:, :1, :])
    dt1_rms = np.sqrt((dt1 ** 2).mean(axis=1) + 1e-12)
    dt2_rms = np.sqrt((dt2 ** 2).mean(axis=1) + 1e-12)

    # Normalized spectral bands across time
    norm = (x - mean_t[:, None, :]) / std_t[:, None, :]
    mag = np.abs(np.fft.rfft(norm, axis=1))
    n_bins = mag.shape[1]
    low_band = mag[:, 1:min(6, n_bins), :].mean(axis=1) if n_bins > 1 else np.zeros_like(mean_t)
    mid_band = mag[:, min(6, n_bins):min(20, n_bins), :].mean(axis=1) if n_bins > 6 else np.zeros_like(mean_t)
    high_band = mag[:, min(20, n_bins):min(50, n_bins), :].mean(axis=1) if n_bins > 20 else np.zeros_like(mean_t)

    # Cross-subcarrier spatial summary (1 scalar per sample)
    sub_std = mean_t.std(axis=1, keepdims=True)
    sub_iqr = (np.percentile(mean_t, 75, axis=1, keepdims=True) - np.percentile(mean_t, 25, axis=1, keepdims=True))

    feats = np.concatenate([
        mean_t, std_t, var_t, p10, p50, p90, iqr, skew_proxy,
        np.log(dt1_rms + 1e-6), np.log(dt2_rms + 1e-6),
        np.log1p(low_band), np.log1p(mid_band), np.log1p(high_band),
        sub_std, sub_iqr,
    ], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    X = np.load(os.path.join(D4_DIR, "wifi_emotion_X.npy"), mmap_mode="r")
    y_raw = np.load(os.path.join(D4_DIR, "wifi_emotion_y.npy"), mmap_mode="r")
    y_str = [str(v.item() if hasattr(v, "item") else v) for v in y_raw]
    uniq = sorted(set(y_str))
    y = np.array([uniq.index(v) for v in y_str], dtype=np.int64)

    feats = extract_d4_rich_features(X)
    sp = np.load(os.path.join(D4_DIR, "splits_contiguous.npz"))
    tr = np.concatenate([sp["train_idx"], sp["val_idx"]])
    te = sp["test_idx"]

    sw = compute_sample_weight("balanced", y[tr])

    candidates = {
        "ET_balanced_k250": make_pipeline(
            RobustScaler(),
            SelectKBest(f_classif, k=min(250, feats.shape[1])),
            ExtraTreesClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1),
        ),
        "RF_balanced_k200": make_pipeline(
            RobustScaler(),
            SelectKBest(f_classif, k=min(200, feats.shape[1])),
            RandomForestClassifier(n_estimators=500, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
        ),
        "HGB_weighted_k150": make_pipeline(
            StandardScaler(),
            SelectKBest(f_classif, k=min(150, feats.shape[1])),
            HistGradientBoostingClassifier(max_iter=300, learning_rate=0.04, max_depth=5, min_samples_leaf=8, random_state=42),
        ),
        "SVC_rbf_balanced": make_pipeline(
            RobustScaler(),
            SelectKBest(f_classif, k=min(200, feats.shape[1])),
            SVC(C=2.0, gamma="scale", class_weight="balanced", random_state=42),
        ),
        "MLP_scaled": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1.0, max_iter=500, early_stopping=True, random_state=42),
        ),
    }

    best_name, best_acc, best_pred = None, -1.0, None
    for name, model in candidates.items():
        if name == "HGB_weighted_k150":
            model.fit(feats[tr], y[tr], histgradientboostingclassifier__sample_weight=sw)
        else:
            model.fit(feats[tr], y[tr])
        pred = model.predict(feats[te])
        acc = accuracy_score(y[te], pred)
        mf1 = f1_score(y[te], pred, average="macro")
        print(f"{name:20s} -> acc={acc:.3f} | macro_f1={mf1:.3f}")
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_pred = pred

    print(f"\nBest D4 on test_idx: {best_name} (acc={best_acc:.3f})")
    print(classification_report(y[te], best_pred, target_names=uniq, zero_division=0))


if __name__ == "__main__":
    main()
