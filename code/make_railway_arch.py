import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
ax.set_xlim(-1.2, 7.4)
ax.set_ylim(-2.6, 2.6)
ax.axis("off")

# Nodes: (x, y, label, color, ha, va, dx, dy)
nodes = {
    "start":  (0.0,  0.0,  "Start: Train Models\n(D1, D2, D3)", "#1B365D", "center", "top",    0.0,  -0.25),
    "up_1":   (1.5,  1.25, "Count = 0 (Empty)\nIdle | Timer = 0", "#5D6D7E", "center", "bottom", 0.0,   0.22),
    "dn_1":   (1.5, -1.25, "Count = 1 (Solo)\nRun D1, D2, D3", "#117864", "center", "top",    0.0,  -0.22),
    "mid_1":  (3.0,  0.0,  "Solo Accumulator\nHours & Roaming", "#1F618D", "left",   "center", 0.22,  0.0),
    "up_2":   (4.3,  1.25, "Count >= 2 (Visitor)\nSuspend D1-D3", "#C0392B", "center", "bottom", 0.0,   0.22),
    "dn_2":   (4.3, -1.25, "Count = 1 Again\nRestart Cycle", "#117864", "center", "top",    0.0,  -0.22),
    "hub":    (5.5,  0.0,  "Reset / Gate Check\n(0 or >=2 -> Reset)", "#B7950B", "center", "bottom", 0.0,   0.24),
    "end":    (6.8,  0.0,  "Hikikomori Risk\nAlert Output", "#8E44AD", "center", "top",    0.0,  -0.25),
}

# Directed edges matching the branched railway topology
edges = [
    ("start", "up_1", "#2C3E50", "-"),
    ("start", "dn_1", "#117864", "-"),
    ("dn_1",  "mid_1", "#117864", "-"),
    ("mid_1", "up_2", "#C0392B", "--"),
    ("mid_1", "dn_2", "#117864", "-"),
    ("up_1",  "hub",  "#5D6D7E", "--"),
    ("up_2",  "hub",  "#C0392B", "--"),
    ("dn_2",  "hub",  "#117864", "-"),
    ("hub",   "end",  "#8E44AD", "-"),
]

for u, v, color, ls in edges:
    x1, y1 = nodes[u][0], nodes[u][1]
    x2, y2 = nodes[v][0], nodes[v][1]
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            lw=2.0,
            linestyle=ls,
            color=color,
            shrinkA=10,
            shrinkB=10,
        ),
        zorder=2,
    )

for key, (x, y, text, color, ha, va, dx, dy) in nodes.items():
    ax.scatter(
        x, y, s=240, facecolor="white", edgecolor=color, linewidth=2.6, zorder=3
    )
    ax.scatter(
        x, y, s=65, facecolor=color, edgecolor="none", zorder=4
    )
    ax.text(
        x + dx, y + dy, text,
        ha=ha, va=va, fontsize=8.3, linespacing=1.3, color="#111111", zorder=5
    )

ax.set_title(
    "Branched Track Architecture: Occupancy Gating & Hikikomori Reset Flow",
    fontsize=11, fontweight="bold", color="#1B365D", pad=12
)

plt.tight_layout()
out_path = r"C:\Users\suria\wifi_csi_sensing\research_csi\fig1_railway_architecture.png"
plt.savefig(out_path, dpi=300, facecolor="white")
print(f"Saved -> {out_path}")
