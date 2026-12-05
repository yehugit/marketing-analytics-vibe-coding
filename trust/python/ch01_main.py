# Chapter 1 (trust): main analysis in Python, block by block as printed in the chapter.
# Run from the chapter folder (the folder that holds data/): python python/ch01_main.py
# In a notebook, save the notebook in that folder and run one block per cell.
# Part 1 is the first, flawed analysis (fourth quarter vs first quarter).
# Part 2 is the revised analysis (data checks and like-for-like comparison).
# Setup block as printed in the chapter (the %pip line runs once, in a notebook cell):
# %pip install pandas matplotlib statsmodels
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

# ---------------------------------------------------------------------
# Part 1. First request: "Why did revenue drop?" (contains the planted errors)
# ---------------------------------------------------------------------
sales = pd.read_csv("data/tallgrass_sales.csv", parse_dates=["date"])
stores = pd.read_csv("data/tallgrass_stores.csv")
sales = sales.merge(stores, on="store_id", how="left")
sales["quarter"] = sales["date"].dt.to_period("Q").astype(str)
by_region = (sales[sales["quarter"].isin(["2025Q4", "2026Q1"])]
             .groupby(["region", "quarter"])
             .agg(revenue=("revenue", "sum"), store_days=("revenue", "size"))
             .reset_index())

table = by_region.pivot(index="region", columns="quarter", values="revenue") / 1e6
table["change_pct"] = (100 * (table["2026Q1"] / table["2025Q4"] - 1)).round(1)
total = table[["2025Q4", "2026Q1"]].sum()
print("Total change, Q1 2026 vs Q4 2025:",
      round(100 * (total["2026Q1"] / total["2025Q4"] - 1), 1), "percent\n")
print(table.round(2).sort_values("change_pct").reset_index()
      .rename_axis(columns=None).to_string(index=False))
print("\nStore-days by region and quarter:")
print(by_region[["region", "quarter", "store_days"]].to_string(index=False))

# ---------------------------------------------------------------------
# Part 2. Revised request: same quarter a year apart, with data checks
# ---------------------------------------------------------------------
print()
q1 = sales[sales["quarter"].isin(["2025Q1", "2026Q1"])].copy()
q1["year"] = q1["date"].dt.year
days = (q1.groupby(["region", "year"])
        .agg(rows=("revenue", "size"), reported_days=("revenue", "count"))
        .reset_index())
print("Rows and reported store-days, first quarter:")
print(days.to_string(index=False))

gaps = (q1[q1["revenue"].isna()]
        .groupby(["store_id", "region"])
        .agg(first=("date", "min"), last=("date", "max"), days=("date", "size"))
        .reset_index())
print("\nStore-days with no revenue recorded:")
print(gaps.to_string(index=False))
print()
# Method 1: average revenue per store-day with revenue recorded
yoy = q1.groupby(["region", "year"])["revenue"].mean().unstack()
yoy["change_pct"] = (100 * (yoy[2026] / yoy[2025] - 1)).round(1)

# Method 2: like for like. Drop the same store and calendar day
# from both years wherever revenue is missing in either year.
q1["md"] = q1["date"].dt.strftime("%m-%d")
missing = q1.loc[q1["revenue"].isna(), ["store_id", "md"]].drop_duplicates()
matched = q1.merge(missing, on=["store_id", "md"], how="left", indicator=True)
matched = matched[matched["_merge"] == "left_only"]
like = matched.groupby(["region", "year"])["revenue"].sum().unstack() / 1e6
like["change_pct"] = (100 * (like[2026] / like[2025] - 1)).round(1)

print("Revenue per reported store-day, first quarter (dollars):")
yoy[[2025, 2026]] = yoy[[2025, 2026]].round().astype(int)
print(yoy.reset_index().rename_axis(columns=None).to_string(index=False))
print("\nLike-for-like revenue, first quarter (millions of dollars):")
print(like.round(2).reset_index().rename_axis(columns=None).to_string(index=False))
total = like[[2025, 2026]].sum()
print("\nAll stores, like-for-like change:",
      round(100 * (total[2026] / total[2025] - 1), 1), "percent")
# Extra check behind the prose (not printed in the chapter): store-days kept per year
print("Store-days kept per year:", matched.groupby("year").size().to_dict())
