# Figure 2.1: satisfaction values as exported, by channel (grayscale for print)
# Run from the chapter folder:  python3 python/fig_2_1_satisfaction.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

orders = pd.read_csv("data/orders.csv").drop_duplicates()
counts = (orders.dropna(subset=["satisfaction"])
          .groupby(["channel", "satisfaction"]).size()
          .unstack("channel", fill_value=0)
          .reindex(range(6), fill_value=0))

plt.rcParams.update({"font.size": 15, "axes.edgecolor": "#555555"})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, facecolor="white")
for ax, channel in zip(axes, ["Online", "Store"]):
    ax.set_facecolor("white")
    ax.bar(counts.index, counts[channel], width=0.7, color="#555555", zorder=2)
    ax.set_xticks(range(6))
    ax.set_title(channel, fontsize=16)
    ax.grid(axis="y", color="#e5e5e5", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
store_zeros = counts.loc[0, "Store"]
axes[1].text(0.45, store_zeros, f"{store_zeros:,} zeros:\nno response",
             fontsize=14, va="top")
axes[0].set_ylabel("Number of orders")
axes[0].set_ylim(0, counts.values.max() * 1.15)
axes[0].yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.text(0.53, 0.02, "Satisfaction value in the export file", ha="center", fontsize=15)
out = "figures/fig_2_1_satisfaction_py.png"
fig.savefig(out, dpi=160, facecolor="white")
Image.open(out).convert("RGB").save(out)   # flatten: no transparency
print(counts)
