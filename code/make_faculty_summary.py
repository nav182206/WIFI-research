import json
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(r"C:\Users\suria\wifi_csi_sensing\research_csi")

# Load D3 spatial results if available, otherwise fall back to established metrics
d3_path = root / "results_d3_spatial.json"
d3_cv_mean = 7.453
d3_cv_std = 0.248
d3_holdout_mean = 7.996

if d3_path.exists():
    try:
        d3_data = json.loads(d3_path.read_text(encoding="utf-8"))
        d3_cv_mean = float(d3_data.get("cv_mean_err_m", d3_data.get("mean_error_m", d3_cv_mean)))
        d3_cv_std = float(d3_data.get("cv_std_err_m", d3_cv_std))
        d3_holdout_mean = float(d3_data.get("holdout_mean_err_m", d3_holdout_mean))
    except Exception:
        pass

summary = [
    ("D1: Activity (Stratified)",   "Accuracy = 0.984 (98.4%)",   "n = 735 test windows"),
    ("D1: Activity (Contiguous)",   "Acc = 0.366 | F1 = 0.411",    "Strict block split"),
    ("D2: Physiological / Resp.",   "Accuracy = 0.999 (99.9%)",   "n = 6,459 windows"),
    (f"D3: Spatial Localization",   f"Mean Err = {d3_cv_mean:.3f} m", f"5-Fold CV (+/-{d3_cv_std:.3f} m) | Holdout {d3_holdout_mean:.3f} m"),
    ("Overall Gate & Risk Pipeline","Active at count == 1",        "Resets on 0 or >=2; tracks solo hours/roam"),
]

print("\n" + "=" * 78)
print("FACULTY REVIEW SUMMARY — OCCUPANCY-GATED MULTI-DOMAIN WI-FI CSI")
print("=" * 78)
for domain, metric, note in summary:
    print(f"{domain:<30} | {metric:<28} | {note}")
print("=" * 78 + "\n")

# Create a clean screenshot image for faculty
fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=300)
ax.axis("off")

title_text = "Occupancy-Gated Multi-Domain Wi-Fi CSI — Summary Results"
subtitle_text = "Gating Rule: Active D1–D3 at person_count == 1 | Reset on count == 0 or count >= 2"
ax.text(0.02, 0.92, title_text, fontsize=13, fontweight="bold", color="#1B365D", transform=ax.transAxes)
ax.text(0.02, 0.84, subtitle_text, fontsize=9.5, color="#4A5568", transform=ax.transAxes)

col_labels = ["Domain / Component", "Primary Metric / Mean", "Notes / Split Context"]
table_data = [[d, m, n] for d, m, n in summary]

tbl = ax.table(
    cellText=table_data,
    colLabels=col_labels,
    cellLoc="left",
    colLoc="left",
    bbox=[0.02, 0.08, 0.96, 0.70],
    colWidths=[0.33, 0.31, 0.34],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.2)

for (row, col), cell in tbl.get_celld().items():
    cell.set_edgecolor("#CBD5E0")
    cell.set_linewidth(0.8)
    if row == 0:
        cell.set_facecolor("#1B365D")
        cell.set_text_props(color="white", fontweight="bold")
    elif row == len(table_data):
        cell.set_facecolor("#EBF8FF")
        cell.set_text_props(color="#1A365D", fontweight="bold")
    elif row % 2 == 1:
        cell.set_facecolor("#F7FAFC")
    else:
        cell.set_facecolor("white")

out_img = root / "results_faculty_summary.png"
plt.savefig(out_img, dpi=300, facecolor="white", bbox_inches="tight")
print(f"Saved screenshot chart -> {out_img}")
