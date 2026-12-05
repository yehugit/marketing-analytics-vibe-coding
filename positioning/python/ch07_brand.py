"""Chapter 7: Is the Brand Getting Stronger? Tracking brand health.

Run from the positioning folder: python python/ch07_brand.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. Monthly shares as the survey reports them, with 95 percent intervals
tr = pd.read_csv("data/tracker.csv")
raw = tr.groupby("month")[["aware", "consider", "prefer"]].mean()
n = tr.groupby("month").size()
half = 1.96 * np.sqrt(raw["aware"] * (1 - raw["aware"]) / n)
show = pd.DataFrame({"n": n, "aware": 100 * raw["aware"], "low": 100 * (raw["aware"] - half),
                     "high": 100 * (raw["aware"] + half), "consider": 100 * raw["consider"]}).round(1)
print(show.loc[12:20].to_string())
print("Awareness, months 1-16:", round(100 * tr[tr.month <= 16]["aware"].mean(), 1),
      " months 17-24:", round(100 * tr[tr.month >= 17]["aware"].mean(), 1))

# 2. Who answered: share of each age group among respondents, before and after month 17
mix = pd.crosstab(np.where(tr.month <= 16, "months 1-16", "months 17-24"), tr["age_group"],
                  normalize="index").round(3)
print(mix)
print((tr.groupby("age_group")[["aware", "consider"]].mean() * 100).round(1))

# 3. Weight each month's respondents to the population's age shares
pop = pd.read_csv("data/age_shares.csv").set_index("age_group")["population_share"]
cell = tr.groupby(["month", "age_group"]).size() / tr.groupby("month").size()
tr["weight"] = pop.reindex(tr["age_group"]).to_numpy() / cell.reindex(
    pd.MultiIndex.from_arrays([tr["month"], tr["age_group"]])).to_numpy()


def wmean(d, col):
    return (d[col] * d["weight"]).sum() / d["weight"].sum()


wtd = tr.groupby("month").apply(lambda d: pd.Series({c: wmean(d, c) for c in ["aware", "consider", "prefer"]}))
roll = wtd.rolling(3).mean()
print(pd.DataFrame({"aware": 100 * raw["aware"], "aware_wtd": 100 * wtd["aware"],
                    "aware_wtd_3mo": 100 * roll["aware"]}).loc[12:20].round(1).to_string())

# 4. The funnel: conversion from each stage to the next, before and after the campaign
def funnel(d):
    aware, consider, prefer = wmean(d, "aware"), wmean(d, "consider"), wmean(d, "prefer")
    return pd.Series({"aware": aware, "consider_if_aware": consider / aware,
                      "prefer_if_consider": prefer / consider})


period = pd.cut(tr["month"], [0, 12, 18, 24], labels=["months 1-12", "months 13-18", "months 19-24"])
print((tr.groupby(period, observed=True).apply(funnel) * 100).round(1))

# 5. Compare with the truth
truth = pd.read_csv("data/tracker_truth.csv").set_index("month")
print(pd.DataFrame({"raw jump": 100 * (raw.loc[17] - raw.loc[16]),
                    "weighted jump": 100 * (wtd.loc[17] - wtd.loc[16]),
                    "true jump": 100 * (truth.loc[17] - truth.loc[16])}).round(1))
print("Average awareness, months 17-24: raw", round(100 * raw.loc[17:, "aware"].mean(), 1),
      " weighted", round(100 * wtd.loc[17:, "aware"].mean(), 1), " true", round(100 * truth.loc[17:, "aware"].mean(), 1))
print("True consideration among the aware: month 12", round(100 * truth.loc[12, "consider"] / truth.loc[12, "aware"], 1),
      " month 24", round(100 * truth.loc[24, "consider"] / truth.loc[24, "aware"], 1))

# Figure 7.6: awareness as reported, weighted, and true
fig, ax = plt.subplots(figsize=(6.6, 4.3))
m = raw.index
ax.fill_between(m, 100 * (raw["aware"] - half), 100 * (raw["aware"] + half), color="#cfd8e3", label="95% interval, as reported")
ax.plot(m, 100 * raw["aware"], "o-", color="#4a6fa5", mfc="white", ms=4, lw=1.2, label="As reported")
ax.plot(m, 100 * wtd["aware"], "s--", color="#9e2a3a", ms=3.5, lw=1.2, label="Weighted to population ages")
ax.plot(truth.index, 100 * truth["aware"], color="black", lw=2, label="True")
ax.axvline(16.5, color="grey", ls="--", lw=1); ax.text(16.7, 57.5, "sponsorship starts;\nnew survey panel", fontsize=8.5, color="dimgrey")
ax.set_xlabel("Month"); ax.set_ylabel("Aware of Fernhollow (%)")
ax.set_ylim(28, 62); ax.set_xticks(range(1, 25, 2))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5, frameon=False, ncol=2)
fig.tight_layout()
fig.savefig("figures/fig7_6_brand_tracker_py.png", dpi=200)
