import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.5)
ax.axis("off")

def draw_box(x, y, w, h, text, fc="#F4F7FB", ec="#2B5B84", fontsize=8.5, weight="normal"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                         facecolor=fc, edgecolor=ec, linewidth=1.4)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, weight=weight, color="#111111")

# Top Tier: Offline Training
ax.text(0.3, 5.15, "A. Offline Single-Person Training Pipeline", fontsize=10, weight="bold", color="#1B365D")
draw_box(0.3, 4.15, 2.2, 0.75, "Single-Person CSI\n(T x S Windows)", fc="#EAF2F8", weight="bold")
draw_box(3.0, 4.15, 2.6, 0.75, "Shared Feature Extractor\n(Stats, IQR, dt_rms, FFT)", fc="#EAF2F8", weight="bold")
draw_box(6.2, 4.55, 4.4, 0.42, "D1 Model (HGB): Activity Recognition (0.984 Acc)", fc="#E8F8F5", ec="#117864")
draw_box(6.2, 4.05, 4.4, 0.42, "D2 Model (HGB): Physiological Sensing (0.999 Acc)", fc="#E8F8F5", ec="#117864")
draw_box(6.2, 3.55, 4.4, 0.42, "D3 Model (RF/HGB): 2D Localization (7.45m 5-Fold CV)", fc="#E8F8F5", ec="#117864")

ax.annotate("", xy=(2.95, 4.52), xytext=(2.55, 4.52), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2B5B84"))
for y_target in [4.76, 4.26, 3.76]:
    ax.annotate("", xy=(6.15, y_target), xytext=(5.65, 4.52), arrowprops=dict(arrowstyle="->", lw=1.2, color="#117864"))

# Divider
ax.plot([0.2, 10.8], [3.25, 3.25], linestyle="--", color="#AAAAAA", lw=1.0)

# Bottom Tier: Runtime State Machine
ax.text(0.3, 2.92, "B. Runtime Occupancy-Gated State Machine (0 -> 1 -> 2 -> 1 Reset Cycle)", fontsize=10, weight="bold", color="#1B365D")
draw_box(0.3, 1.55, 2.1, 0.9, "Occupancy Gate\nInput: Count N\n& Live CSI", fc="#FEF9E7", ec="#B7950B", weight="bold")
draw_box(3.0, 2.05, 2.3, 0.65, "N == 0 (Empty Home)\nPause D1-D3 | Reset Timer=0", fc="#FDEDEC", ec="#922B21")
draw_box(3.0, 0.95, 2.3, 0.65, "N >= 2 (Visitor Present)\nSuspend D1-D3 | Output N\nReset Isolation Timer = 0", fc="#FDEDEC", ec="#922B21")
draw_box(5.9, 1.45, 2.4, 0.95, "N == 1 (Owner Alone)\nRun D1 + D2 + D3\nAccumulate Solo Hours\n& Roaming Distance", fc="#E8F8F5", ec="#117864", weight="bold")
draw_box(8.8, 1.45, 1.9, 0.95, "Hikikomori Risk\n& Alert Output\n(Restarts when\nN returns to 1)", fc="#EBF5FB", ec="#1F618D", weight="bold")

ax.annotate("", xy=(2.95, 2.35), xytext=(2.45, 2.05), arrowprops=dict(arrowstyle="->", lw=1.3, color="#922B21"))
ax.annotate("", xy=(2.95, 1.30), xytext=(2.45, 1.85), arrowprops=dict(arrowstyle="->", lw=1.3, color="#922B21"))
ax.annotate("", xy=(5.85, 1.92), xytext=(2.45, 1.95), arrowprops=dict(arrowstyle="->", lw=1.4, color="#117864"))
ax.annotate("", xy=(5.85, 1.65), xytext=(5.35, 1.30), arrowprops=dict(arrowstyle="->", lw=1.2, linestyle="--", color="#117864"))
ax.annotate("", xy=(8.75, 1.92), xytext=(8.35, 1.92), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1F618D"))

plt.tight_layout()
out_path = r"C:\Users\suria\wifi_csi_sensing\research_csi\fig1_architecture.png"
plt.savefig(out_path, dpi=300)
print(f"Saved architecture diagram -> {out_path}")
