"""Figure 1 of the paper: (a) schematic of two multiplexed wells; (b) panel B (Test R) of Supplementary Figure S15,
reused unchanged.

Usage:
    python scripts/fig1_problem.py <path to aim2_tahoe_shared_well_effect.png> [out.png]

The input is Figure S15 as written by aim2_released_labels.ipynb (cell B32).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image

src_path = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("fig1_problem.png")
plt.rcParams.update({"font.size": 9, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})

src = Image.open(src_path)
W, H = src.size
crop = np.asarray(src.crop((int(W * 0.502), int(H * 0.034), W, int(H * 0.505))).convert("RGB"))   # panel B of S15

fig = plt.figure(figsize=(6.6, 2.8))
axA = fig.add_axes([0.0, 0.0, 0.40, 0.80]); axA.set_xlim(0, 10); axA.set_ylim(0, 7.4); axA.set_aspect("equal"); axA.axis("off")
axB = fig.add_axes([0.42, 0.0, 0.58, 0.81]); axB.imshow(crop); axB.axis("off")
tints = ["#DCE6F2", "#EBDDF0"]; edges = ["#2F6EB0", "#7B4FB5"]
resp = [[1, 4], [2]]; names = ["Well 1, drug X", "Well 2, drug Y"]
for w, x0 in enumerate([0.2, 5.2]):
    axA.add_patch(FancyBboxPatch((x0, 1.6), 4.5, 4.4, boxstyle="round,pad=0.1,rounding_size=0.6",
                                 fc=tints[w], ec=edges[w], lw=1.4))
    axA.text(x0 + 2.25, 6.3, names[w], ha="center", va="bottom", fontsize=8)
    for i in range(6):
        cx = x0 + 0.85 + (i % 3) * 1.4; cy = 4.85 - (i // 3) * 2.0
        axA.add_patch(Circle((cx, cy), 0.5, fc="#D55E00" if i in resp[w] else "white", ec="black", lw=0.9))
axA.add_patch(Circle((0.5, 0.75), 0.28, fc="#D55E00", ec="black", lw=0.8)); axA.text(0.95, 0.75, "responds", va="center", fontsize=7)
axA.add_patch(Circle((3.7, 0.75), 0.28, fc="white", ec="black", lw=0.8)); axA.text(4.15, 0.75, "internal\ncontrol", va="center", fontsize=7)
axA.text(6.4, 0.75, "tint: technical\nwell signature", va="center", fontsize=7)
fig.text(0.0, 0.99, "a", fontweight="bold", fontsize=10, va="top")
fig.text(0.03, 0.99, "Every cell carries its well's signature;\nnon-responders measure it", fontsize=9, va="top")
fig.text(0.42, 0.99, "b", fontweight="bold", fontsize=10, va="top")
fig.text(0.45, 0.99, "Lines of one well share residuals that hold no\nbiology (Tahoe-100M, replicate plates, Test R)", fontsize=9, va="top")
fig.savefig(out)
print("saved", out)
