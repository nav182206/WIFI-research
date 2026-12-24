import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

data_path = os.path.join("data", "person_id_dataset.csv")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Missing {data_path}. Collect data first.")

df = pd.read_csv(data_path)
df = df.dropna(subset=["person_label"]).copy()
df["person_label"] = df["person_label"].astype(str).str.strip().str.lower()

feat_cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
X = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
y = df["person_label"].to_numpy()
zones = df["zone_note"].astype(str).to_numpy() if "zone_note" in df.columns else np.array(["default"] * len(y))

classes, counts = np.unique(y, return_counts=True)
print("[DATASET] Class counts:")
for c, n in zip(classes, counts):
    print(f"  {c:<12}: {n}")

if len(classes) < 2:
    raise ValueError("Need at least 2 classes (e.g., person_a and empty) in person_id_dataset.csv before training.")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

min_cls = int(np.min(counts))
if min_cls >= 3:
    n_splits = min(5, min_cls)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_pred = cross_val_predict(
        RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        X_scaled,
        y,
        cv=cv,
    )
    print(f"[CV ({n_splits}-fold)] Accuracy: {accuracy_score(y, oof_pred):.3f}")
    print(classification_report(y, oof_pred, zero_division=0))

clf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
clf.fit(X_scaled, y)

class_profiles = {}
for c in classes:
    idx = np.where(y == c)[0]
    sub = X_scaled[idx]
    centroid = np.mean(sub, axis=0)
    dists = np.linalg.norm(sub - centroid, axis=1)
    med_d = float(np.median(dists))
    mad_d = float(np.median(np.abs(dists - med_d)))
    scale_d = max(mad_d * 1.4826, float(np.std(dists)), 1e-3)
    z_vals = (dists - med_d) / scale_d
    dist_thr = float(max(12.0, np.percentile(z_vals, 95) + 4.0))
    zone_mode = pd.Series(zones[idx]).mode()
    class_profiles[c] = {
        "centroid": centroid,
        "med_dist": med_d,
        "scale_dist": scale_d,
        "dist_thr": dist_thr,
        "zone": str(zone_mode.iloc[0]) if len(zone_mode) else "default",
    }

os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "person_id_model.joblib")
joblib.dump(
    {
        "model": clf,
        "scaler": scaler,
        "feat_cols": feat_cols,
        "class_profiles": class_profiles,
        "prob_thr": 0.45,
    },
    model_path,
)
print(f"[SAVED] Trained open-set person model -> {model_path}")
for c, prof in class_profiles.items():
    print(f"  Profile '{c}': zone={prof['zone']} | med_dist={prof['med_dist']:.2f} | dist_thr={prof['dist_thr']:.2f}")
