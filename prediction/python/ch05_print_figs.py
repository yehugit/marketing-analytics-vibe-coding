"""Static versions of the three interactive charts in Chapter 5 (Figures 5.1, 5.2, 5.5),
for the printed book and the EPUB. Run from the prediction folder:
    python python/ch05_print_figs.py
Reads figures/fig5_roc.csv and figures/fig5_5_calibration.csv; the confusion-matrix
counts are the ones ch05_main.py prints for the logistic regression on the test set."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})

# Figure 5.1: confusion matrix at the 0.5 threshold
cells = {("Flagged (score above 0.5)", "Bought"): (26, "True positive"),
         ("Flagged (score above 0.5)", "Did not buy"): (11, "False positive"),
         ("Not flagged", "Bought"): (283, "False negative"),
         ("Not flagged", "Did not buy"): (5680, "True negative")}
rows, cols = ["Flagged (score above 0.5)", "Not flagged"], ["Bought", "Did not buy"]
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, r in enumerate(rows):
    for j, c in enumerate(cols):
        n, lab = cells[(r, c)]
        miss = lab == "False negative"
        ax.add_patch(plt.Rectangle((j, 1 - i), 0.96, 0.94, facecolor="#bbbbbb" if miss else "#eeeeee",
                                   edgecolor="black" if miss else "none", lw=2))
        ax.text(j + 0.48, 1 - i + 0.58, f"{n:,}", ha="center", fontsize=22, fontweight="bold")
        ax.text(j + 0.48, 1 - i + 0.28, lab, ha="center", fontsize=13)
for j, c in enumerate(cols):
    ax.text(j + 0.48, 2.05, c, ha="center", fontsize=13)
for i, r in enumerate(rows):
    ax.text(-0.05, 1 - i + 0.47, r, ha="right", va="center", fontsize=13)
ax.text(0.98, 2.3, "What actually happened", ha="center", fontsize=14, fontweight="bold")
ax.text(-0.05, 2.3, "What the model predicted", ha="right", fontsize=14, fontweight="bold")
ax.set_xlim(-1.6, 2); ax.set_ylim(0, 2.45); ax.axis("off")
fig.tight_layout()
fig.savefig("figures/fig5_1_confusion_py.png", dpi=200)

# Figure 5.2: ROC curves
roc = pd.read_csv("figures/fig5_roc.csv")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
styles = {"Logistic regression": dict(color="black", lw=2.2, ls="-"),
          "True probability": dict(color="#777777", lw=2.2, ls="--")}
for m, d in roc.groupby("model", sort=False):
    ax.plot(d.fpr, d.tpr, label=m, **styles.get(m, {}))
ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls=":")
fpr, tpr = 11 / (11 + 5680), 26 / (26 + 283)
ax.plot(fpr, tpr, "o", color="black", ms=8, mfc="white", mew=2)
ax.annotate("0.5 threshold", (fpr, tpr), xytext=(0.12, 0.05), arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("False positive rate (share of non-buyers flagged)")
ax.set_ylabel("True positive rate (share of buyers flagged)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("figures/fig5_2_roc_py.png", dpi=200)

# Figure 5.5: calibration
cal = pd.read_csv("figures/fig5_5_calibration.csv")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
mk = {"logistic": ("o", "black", "-", "Logistic regression"),
      "random forest": ("s", "#555555", "--", "Random forest"),
      "boosting": ("^", "#999999", ":", "Gradient boosting")}
for m, d in cal.groupby("model", sort=False):
    s, c, ls, lab = mk[m]
    ax.plot(d.predicted, d.actual, marker=s, color=c, ls=ls, lw=1.5, ms=7, label=lab)
ax.plot([0, 0.65], [0, 0.65], color="#bbbbbb", lw=1, label="Perfect calibration")
ax.set_xlabel("Average predicted probability in the group")
ax.set_ylabel("Share who bought")
ax.set_xlim(0, 0.65); ax.set_ylim(0, 0.65); ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("figures/fig5_5_calibration_py.png", dpi=200)
