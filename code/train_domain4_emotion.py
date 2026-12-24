import os
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EMOTION_DIR = r"C:\Users\suria\wifi_csi_sensing\research_csi\data_processed\domain4_emotion"
CLASS_NAMES = ["happy", "sad", "neutral", "angry"]


def featurize_batch(batch_200x90: np.ndarray) -> np.ndarray:
    arr = np.asarray(batch_200x90, dtype=np.float32)
    mean_s = arr.mean(axis=1)
    std_s = arr.std(axis=1)
    diff_energy = np.mean(np.abs(np.diff(arr, axis=1)), axis=1)
    p90_p10 = np.percentile(arr, 90, axis=1) - np.percentile(arr, 10, axis=1)
    chunks = np.stack([arr[:, i * 50:(i + 1) * 50, :].mean(axis=1) for i in range(4)], axis=1).reshape(len(arr), -1)
    feats = np.concatenate([mean_s, std_s, diff_energy, p90_p10, chunks], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def main():
    X = np.load(os.path.join(EMOTION_DIR, "wifi_emotion_X.npy"))
    y = np.load(os.path.join(EMOTION_DIR, "wifi_emotion_y.npy"))
    splits = np.load(os.path.join(EMOTION_DIR, "splits_contiguous.npz"))

    tr_idx, va_idx, te_idx = splits["train_idx"], splits["val_idx"], splits["test_idx"]

    X_tr = featurize_batch(X[tr_idx])
    X_va = featurize_batch(X[va_idx])
    X_te = featurize_batch(X[te_idx])
    y_tr, y_va, y_te = y[tr_idx], y[va_idx], y[te_idx]

    # Inverse-frequency class weights aligned with class imbalance
    counts = np.bincount(y_tr, minlength=4)
    cls_weights = len(y_tr) / (4.0 * np.maximum(counts, 1))
    sample_weights = cls_weights[y_tr]
    print("Train class weights:", np.round(cls_weights, 4).tolist())

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        ),
    )
    clf.fit(X_tr, y_tr, mlpclassifier__sample_weight=sample_weights)

    for split_name, Xs, ys in [("val", X_va, y_va), ("test", X_te, y_te)]:
        preds = clf.predict(Xs)
        acc = accuracy_score(ys, preds)
        mf1 = f1_score(ys, preds, average="macro", zero_division=0)
        print(f"  [{split_name:4s}] n={len(ys):3d} | acc={acc:.4f} | macro_f1={mf1:.4f}")

    test_preds = clf.predict(X_te)
    print("\nTest Confusion Matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_te, test_preds, labels=[0, 1, 2, 3]))
    print("\nTest Classification Report:")
    print(classification_report(y_te, test_preds, labels=[0, 1, 2, 3], target_names=CLASS_NAMES, zero_division=0))


if __name__ == "__main__":
    main()
