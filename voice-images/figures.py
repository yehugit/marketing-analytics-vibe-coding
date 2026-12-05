# figures.py -- figures for Chapter 19 (Figures 19.2 and 19.5). Plain ASCII only.
# Run from anywhere: python3 figures.py
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({"font.size": 15})

# Figure 19.2: median complaint pitch across the 240 calls, 10-hertz bins
d = pd.read_csv(os.path.join("data", "call_features.csv"))
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
ax.hist(d["f0_complaint_hz"], bins=range(60, 270, 10), color="0.4", edgecolor="white")
ax.set_xlabel("Median pitch during the complaint (hertz)")
ax.set_ylabel("Number of calls")
ax.set_xlim(60, 260)
ax.spines[["top", "right"]].set_visible(False)
fig.patch.set_facecolor("white")
fig.tight_layout()
fig.savefig(os.path.join("figures", "fig19_2_pitch_hist_py.png"), facecolor="white")

# Figure 19.5: the first photo of listings L001 to L008, enlarged, with labels
fig, axes = plt.subplots(2, 4, figsize=(8, 4.6), dpi=200)
for k, ax in enumerate(axes.ravel()):
    lid = "L%03d" % (k + 1)
    img = Image.open(os.path.join("data", "photos", lid + "_1.png")).convert("RGB")
    ax.imshow(np.asarray(img), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(lid)
fig.patch.set_facecolor("white")
fig.tight_layout()
fig.savefig(os.path.join("figures", "fig19_5_photo_sheet_py.png"), facecolor="white")

for f in ["fig19_2_pitch_hist_py.png", "fig19_5_photo_sheet_py.png"]:
    p = os.path.join("figures", f)
    Image.open(p).convert("RGB").save(p)              # flatten any transparency
print("ok")
