"""Chapter 13: Measuring When Tracking Fails. Run from the advertising folder."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects

rep = pd.read_csv("data/platform_report.csv")
by_channel = rep.groupby("channel")[["spend", "tracked_conversions"]].sum()
by_channel["cost_per_conversion"] = (by_channel["spend"] / by_channel["tracked_conversions"]).round(2)
print(by_channel)

dev = rep.groupby(["channel", "device"])[["clicks", "tracked_conversions"]].sum()
dev["click_share"] = (dev["clicks"] / dev.groupby(level="channel")["clicks"].transform("sum")).round(2)
dev["tracked_per_100_clicks"] = (100 * dev["tracked_conversions"] / dev["clicks"]).round(2)
print(dev[["click_share", "tracked_per_100_clicks"]])
site = pd.read_csv("data/site_orders.csv")
site["orders_per_100_visits"] = (100 * site["orders"] / site["visits"]).round(2)
print(site)

geo = pd.read_csv("data/geo_social_holdout.csv")
fit = smf.wls("test_orders ~ pre_orders + social_spend_saved", data=geo, weights=1 / geo["pre_orders"]).fit()
per_dollar = -fit.params["social_spend_saved"]
low, high = -fit.conf_int().loc["social_spend_saved"]
print(f"Orders caused per $1,000 of social: {1000 * per_dollar:.1f} (95% interval {1000 * high:.1f} to {1000 * low:.1f})")
print(f"Cost per incremental order: ${1 / per_dollar:.2f} (interval ${1 / low:.2f} to ${1 / high:.2f})")

truth = pd.read_csv("data/signal_truth.csv").set_index("channel")
print(pd.DataFrame({"platform_cost_per_conversion": by_channel["cost_per_conversion"],
                    "true_cost_per_incremental_order": truth["true_cost_per_incremental_order"]}))

# Figure 13.10
fig, ax = plt.subplots(figsize=(6.8, 3.4))
labels = ["Social", "Search"]
plat = [by_channel.loc["social", "cost_per_conversion"], by_channel.loc["search", "cost_per_conversion"]]
true = [truth.loc["social", "true_cost_per_incremental_order"], truth.loc["search", "true_cost_per_incremental_order"]]
y = np.arange(2)
ax.barh(y + 0.2, plat, 0.38, color="#9aa9bd", label="Platform report: cost per tracked conversion")
ax.barh(y - 0.2, true, 0.38, color="#2f5d8a", label="True cost per order the ads caused")
eb = ax.errorbar([1 / per_dollar], [-0.32], xerr=[[1 / per_dollar - 1 / low], [1 / high - 1 / per_dollar]],
                 fmt="o", color="#b0182f", mfc="white", mec="#b0182f", ms=7, elinewidth=2, capthick=2, capsize=4,
                 label="Geographic holdout estimate, 95% interval")
for art in [eb.lines[0], *eb.lines[1], *eb.lines[2]]:      # white halo so the interval reads on the dark bar
    art.set_path_effects([patheffects.withStroke(linewidth=4.5, foreground="white"), patheffects.Normal()])
for yy, v in zip(y + 0.2, plat):
    ax.text(v + 0.8, yy, f"${v:.2f}", va="center", fontsize=9)
for yy, v in zip(y - 0.2, true):
    ax.text(v - 0.8, yy + 0.1, f"${v:.2f}", va="center", ha="right", fontsize=9, color="white")
ax.set_yticks(y, labels); ax.invert_yaxis()
ax.set_xlabel("Dollars per order"); ax.set_xlim(0, 58)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
fig.tight_layout()
fig.savefig("figures/fig13_10_signal_loss_py.png", dpi=200)
