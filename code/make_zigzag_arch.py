import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 5.2), dpi=300)
ax.set_xlim(-0.6, 5.8)
ax.set_ylim(-2.4, 2.4)
ax.axis("off")

# Central baseline track (subtle dashed guide)
ax.plot([0, 5], [0, 0], linestyle=":", color="#CCCCCC", linewidth=1.2, zorder=1)

# Zig-zag point coordinates: Start -> Up -> Down -> Up -> Down -> End
nodes = [
    {
        "x": 0.0,
        "y": 0.0,
        "color": "#1B365D",
        "title": "START: Offline Training",
        "desc": "Single-Person CSI\nD1 HAR (0.984)\nD2 Physio (0.999)\nD3 Spatial (7.45 m)",
        "va": "top",
        "dy": -0.25,
    },
    {
        "x": 1.0,
        "y": 1.05,
        "color": "#5D6D7E",
        "title": "1. Count = 0 (Empty)",
        "desc": "D1–D3 Idle\nSolo Timer = 0 h",
        "va": "bottom",
        "dy": 0.22,
    },
    {
        "x": 2.0,
        "y": -1.05,
        "color": "#117864",
        "title": "2. Count = 1 (Owner Alone)",
        "desc": "Run D1 + D2 + D3\nAccumulate Solo Hours\n& Roaming Distance",
        "va": "top",
        "dy": -0.22,
    },
    {
        "x": 3.0,
        "y": 1.05,
        "color": "#C0392B",
        "title": "3. Count >= 2 (Visitor)",
        "desc": "Suspend D1–D3\nShow Person Count Only\nReset Timer = 0 h",
        "va": "bottom",
        "dy": 0.22,
    },
    {
        "x": 4.0,
        "y": -1.05,
        "color": "#1F618D",
        "title": "4. Count = 1 Again",
        "desc": "Re-enable D1–D3\nRestart Timer from 0 h",
        "va": "top",
        "dy": -0.22,
    },
    {
        "x": 5.0,
        "y": 0.0,
        "color": "#8E44AD",
        "title": "OUTPUT: Hikikomori Risk",
        "desc": "Alert if Solo Days >= Threshold\n& High Sedentary / Low Roam",
        "va": "top",
        "dy": -0.25,
    },
]

# Draw connecting arrows between consecutive points
for i in range(len(nodes) - 1):
    x1, y1 = nodes[i]["x"], nodes[i]["y"]
    x2, y2 = nodes[i + 1]["x"], nodes[i + 1]["y"]
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            lw=2.2,
            color="#2C3E50",
            shrinkA=11,
            shrinkB=11,
        ),
        zorder=2,
    )

# Draw circular points and clean text labels
for n in nodes:
    ax.scatter(
        n["x"],
        n["y"],
        s=260,
        color=n["color"],
        edgecolors="white",
        linewidths=2.2,
        zorder=3,
    )
    label_text = f"{n['title']}\n{n['desc']}"
    ax.text(
        n["x"],
        n["y"] + n["dy"],
        label_text,
        ha="center",
        va=n["va"],
        fontsize=8.5,
        linespacing=1.35,
        color="#111111",
        fontweight="medium",
    )

# Bold just the title line by overlaying or using clean header
ax.set_title(
    "Occupancy-Gated Multi-Domain Wi-Fi CSI State Progression (0 → 1 → ≥2 → 1)",
    fontsize=11,
    fontweight="bold",
    color="#1B365D",
    pad=12,
)

plt.tight_layout()
out_path = r"C:\Users\suria\wifi_csi_sensing\research_csi\fig1_zigzag_architecture.png"
plt.savefig(out_path, dpi=300, facecolor="white")
print(f"Saved -> {out_path}")
