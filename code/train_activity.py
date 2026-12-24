import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

data_path = os.path.join("data", "activity_dataset.csv")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Missing {data_path}. Collect activity windows first.")

df = pd.read_csv(data_path).dropna(subset=["activity_label"]).copy()
df["activity_label"] = df["activity_label"].astype(str).str.strip().str.lower()

feat_cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
X = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
y = df["activity_label"].to_numpy()

classes, counts = np.unique(y, return_counts=True)
print("[ACTIVITY DATASET] Class counts:")
for c, n in zip(classes, counts):
    print(f"  {c:<12}: {n}")

if len(classes) < 2:
    raise ValueError("Need at least 2 activity classes in data/activity_dataset.csv to train.")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

min_cls = int(np.min(counts))
if min_cls >= 3:
    n_splits = min(5, min_cls)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_pred = cross_val_predict(
        RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
        X_scaled,
        y,
        cv=cv,
    )
    print(f"[CV ({n_splits}-fold)] Accuracy: {accuracy_score(y, oof_pred):.3f}")
    print(classification_report(y, oof_pred, zero_division=0))

clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
clf.fit(X_scaled, y)

os.makedirs("models", exist_ok=True)
out_model = os.path.join("models", "activity_model.joblib")
joblib.dump({"model": clf, "scaler": scaler, "feat_cols": feat_cols}, out_model)
print(f"[SAVED] Activity classifier -> {out_model}")
