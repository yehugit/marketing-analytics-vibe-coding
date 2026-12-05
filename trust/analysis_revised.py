# Chapter 1: Python translation of analysis_revised.R, as an assistant wrote it.
# Run from the chapter folder: python analysis_revised.py
import pandas as pd

sales = pd.read_csv("data/tallgrass_sales.csv", parse_dates=["date"])
stores = pd.read_csv("data/tallgrass_stores.csv")

q1 = sales.merge(stores, on="store_id", how="left")
q1 = q1[q1["date"].dt.month.isin([1, 2, 3])].copy()
q1["year"] = q1["date"].dt.year

# Step 1: count rows by region and year
days = q1.groupby(["region", "year"]).agg(rows=("revenue", "count")).reset_index()
print("Rows by region and year, first quarter:")
print(days.to_string(index=False))

# Step 4: like-for-like comparison
q1["md"] = q1["date"].dt.strftime("%m-%d")
missing = q1.loc[q1["revenue"].isna(), ["store_id", "md"]].drop_duplicates()
matched = q1.merge(missing, on=["store_id", "md"], how="left", indicator=True)
matched = matched[matched["_merge"] == "left_only"]
like = matched.groupby(["region", "year"])["revenue"].sum().unstack()
like["change_pct"] = (100 * (like[2026] / like[2025] - 1)).round(1)
print("\nLike-for-like change, first quarter (percent):")
print(like["change_pct"].to_string())
tot = matched.groupby("year")["revenue"].sum()
print("\nAll stores, like-for-like change:", round(100 * (tot[2026] / tot[2025] - 1), 1), "percent")
