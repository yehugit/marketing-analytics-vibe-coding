# Chapter 1, Figure 1.2: weekly revenue by region, Tallgrass Hardware.
# Run from the chapter folder: python python/fig_weekly_revenue.py
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sales = pd.read_csv("data/tallgrass_sales.csv", parse_dates=["date"])
stores = pd.read_csv("data/tallgrass_stores.csv")
df = sales.merge(stores, on="store_id", how="left")
# Weeks start on Monday; missing revenue is skipped, as in the first analysis.
# Only full weeks are drawn, so the partial weeks at either end of the data
# do not show as false drops.
df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
full = df.groupby("week")["date"].nunique()
df = df[df["week"].isin(full[full == 7].index)]
weekly = df.groupby(["region", "week"])["revenue"].sum().div(1e6).reset_index()

plt.rcParams.update({"font.size": 15})
fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
styles = {"Midwest": ("-", "black"), "Northeast": ("--", "black"),
          "Southeast": (":", "dimgray"), "West": ("-.", "gray")}
for region, g in weekly.groupby("region"):
    ls, col = styles[region]
    ax.plot(g["week"], g["revenue"], linestyle=ls, color=col, linewidth=2,
            label=region)
ax.set_ylabel("Weekly revenue (millions of dollars)")
ax.set_ylim(0, 1.3)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.grid(color="0.92", linewidth=1)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4,
          frameon=False, handlelength=2.5)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
fig.tight_layout()
fig.savefig("figures/fig1_2_weekly_revenue_py.png", facecolor="white")
