# ch05_figures.py
# Chapter 5 figures 5.4, 5.6 and 5.7 in Python (matplotlib), drawn from the CSV files that
# python/ch05_main.py writes. Run from inside the prediction folder after ch05_main.py:
#   python3 python/ch05_figures.py
# (Figures 5.1, 5.2 and 5.5 are live charts in the doc; 5.3 is a diagram.)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "legend.fontsize": 15,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.unicode_minus": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
FIGSIZE = (8, 5)  # 8 x 5 inches at 200 dpi = 1600 x 1000 pixels


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    img = Image.open(path)                       # flatten to plain RGB on white
    if img.mode != "RGB":
        bg = Image.new("RGB", img.size, "white")
        bg.paste(img, mask=img.convert("RGBA").split()[3])
        bg.save(path)


# Figure 5.4: area under the curve by maximum tree depth, training data and cross-validation
sw = pd.read_csv("figures/fig5_4_depth.csv")
best = int(sw.loc[sw["cv"].idxmax(), "depth"])
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.grid(color="0.92")
ax.plot(sw["depth"], sw["train"], "o-", color="black", lw=2.2, ms=7, label="Training data")
ax.plot(sw["depth"], sw["cv"], "o--", color="black", lw=2.2, ms=7, label="Cross-validation")
ax.axvline(best, color="0.6", lw=1.5)
ax.text(best + 0.2, 0.555, f"Depth chosen by\ncross-validation: {best}", fontsize=14, va="bottom")
ax.set_xticks(range(1, 13))
ax.set_xlabel("Maximum tree depth")
ax.set_ylabel("Area under the curve")
ax.legend(loc="upper left", frameon=False)
save(fig, "figures/fig5_4_depth_py.png")

# Figure 5.6: partial dependence of the forest's prediction on age and on unscented lotion
pdp = pd.read_csv("figures/fig5_6_partial_dependence.csv")
fig, axes = plt.subplots(1, 2, figsize=(8, 4.6))
for ax, var, label in [(axes[0], "age", "Age"), (axes[1], "lotion_unscented", "Unscented lotion bought")]:
    d = pdp[pdp["variable"] == var]
    ax.grid(color="0.92")
    ax.plot(d["value"], d["avg_prediction"], "o-", color="black", lw=2.2, ms=7)
    ax.set_xlabel(label)
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("Average predicted probability")
axes[0].set_xticks([20, 30, 40, 50, 60, 70])
axes[1].set_xticks(range(0, 6))
save(fig, "figures/fig5_6_partial_dependence_py.png")

# Figure 5.7: weekly sales 2022-2025 with the forest and regression forecasts for 2025
fc = pd.read_csv("figures/fig5_7_forecast.csv")
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.grid(color="0.92")
ax.axvspan(156.5, 208.5, color="0.94", lw=0)
ax.plot(fc["week"], fc["actual"] / 1e6, color="black", lw=1.3, label="Actual sales")
ax.plot(fc["week"], fc["regression"] / 1e6, color="0.55", lw=2.6, label="Regression forecast")
ax.plot(fc["week"], fc["forest"] / 1e6, color="black", lw=2.2, ls=(0, (4, 2)), label="Forest forecast")
ax.text(158, ax.get_ylim()[0] + 0.03, "2025 (forecast)", fontsize=14)
ax.set_xticks([1, 53, 105, 157, 208])
ax.set_xticklabels(["Jan 2022", "Jan 2023", "Jan 2024", "Jan 2025", "Dec 2025"])
ax.set_ylabel("Weekly sales ($ millions)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=13)
save(fig, "figures/fig5_7_forecast_py.png")
