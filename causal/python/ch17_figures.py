# Chapter 17 figures 17.1 to 17.3 in Python (matplotlib).
# Run from inside the causal folder: python3 python/ch17_figures.py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from PIL import Image

plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "legend.fontsize": 15,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.unicode_minus": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
FIGSIZE = (8, 5)  # 8 x 5 inches at 200 dpi = 1600 x 1000 pixels


def finish(fig, ax, path):
    ax.grid(color="0.92")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    # Flatten to plain RGB on white so no transparency is left in the file
    img = Image.open(path)
    if img.mode != "RGB":
        bg = Image.new("RGB", img.size, "white")
        bg.paste(img, mask=img.convert("RGBA").split()[3])
        bg.save(path)


# Figure 17.1: quarterly gaps between remodeled stores and two comparison groups
rem = pd.read_csv("data/remodel.csv")
rem["log_sales"] = np.log(rem["sales"])
rem["q"] = np.floor((rem["week"] - 53) / 13).astype(int)
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.axhline(0, color="0.6", lw=1)
ax.axvline(-0.5, color="0.6", lw=1)
for ctrl, label, ls in [("other", "All other stores", "-"),
                        ("remodel_2026", "Stores remodeled in 2026", "--")]:
    m = rem[rem.group.isin(["remodel_2025", ctrl])].groupby(["q", "group"])["log_sales"].mean().unstack()
    gap = m["remodel_2025"] - m[ctrl]
    gap = gap - gap[-1]
    ax.plot(gap.index, gap.values, ls, color="black", lw=2, marker="o", ms=6, label=label)
ax.axhline(0.058, color="black", ls=":", lw=1)
ax.set_xlabel("Quarter relative to remodel (quarter -1 = 0)")
ax.set_ylabel("Gap in log sales")
finish(fig, ax, "figures/fig17_1_event_study_py.png")

# Figure 17.2: Westbury and its synthetic control
mk = pd.read_csv("data/markets.csv")
mk["log_sales"] = np.log(mk["sales"])
Y = mk.pivot(index="week", columns="market", values="log_sales")
pre = Y.index < 79
y1 = Y["M01"].values
Y0 = Y.drop(columns="M01").values
J = Y0.shape[1]
res = minimize(lambda w: np.sum((y1[pre] - Y0[pre] @ w) ** 2), np.full(J, 1 / J),
               jac=lambda w: -2 * Y0[pre].T @ (y1[pre] - Y0[pre] @ w), method="SLSQP",
               bounds=[(0, 1)] * J, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
               options={"ftol": 1e-15, "maxiter": 1000})
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.plot(Y.index, y1, "-", color="black", lw=1.8, label="Westbury")
ax.plot(Y.index, Y0 @ res.x, "--", color="black", lw=1.8, label="Synthetic Westbury")
ax.axvline(78.5, color="0.6", lw=1)
ax.set_xlabel("Week")
ax.set_ylabel("Log weekly sales")
finish(fig, ax, "figures/fig17_2_synthetic_py.png")

# Figure 17.3: binned 2026 spend around the gold threshold, with two fits
gs = pd.read_csv("data/gold_status.csv")
gs["x"] = gs["spend_2025"] - 1000
near = gs[gs.x.abs() <= 600].copy()
near["b"] = np.floor(near.x / 25) * 25 + 12.5
bins = near.groupby("b")["spend_2026"].mean()
glob = smf.ols("spend_2026 ~ gold + x", data=gs).fit()
s = gs[gs.x.abs() <= 200].copy()
loc = smf.wls("spend_2026 ~ gold * x", data=s, weights=1 - s.x.abs() / 200).fit()
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.scatter(bins.index, bins.values, s=20, color="0.6", zorder=2)
for side, xs in [(0, np.arange(-600, 0, 5)), (1, np.arange(0, 601, 5))]:
    g = pd.DataFrame({"x": xs, "gold": side})
    ax.plot(xs, glob.predict(g), "-", color="black", lw=1.8,
            label="One straight line, all members" if side else None)
    g2 = g[g.x.abs() <= 200]
    ax.plot(g2.x, loc.predict(g2), "--", color="black", lw=2.6, zorder=3,
            label="Separate lines within $200" if side else None)
ax.axvline(0, color="0.6", lw=1)
ax.set_xlabel("2025 spend minus $1,000")
ax.set_ylabel("Average 2026 spend ($)")
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
finish(fig, ax, "figures/fig17_3_discontinuity_py.png")
print("Figures written")
