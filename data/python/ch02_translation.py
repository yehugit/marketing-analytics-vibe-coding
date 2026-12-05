# Chapter 2: the same analysis in Python (pandas), as an assistant translated it
# Run from the chapter folder:  python3 python/ch02_translation.py
import pandas as pd

customers = pd.read_csv("data/customers.csv")
orders = pd.read_csv("data/orders.csv")
lines = pd.read_csv("data/order_lines.csv")
products = pd.read_csv("data/products.csv")
web_cats = pd.read_csv("data/web_categories.csv")

# dates in three formats
customers["signup_date"] = pd.to_datetime(customers["signup_date"], format="mixed")
print("unparsed dates:", customers["signup_date"].isna().sum())

# customers by loyalty tier (pandas reads the label "None" as missing)
print(customers["loyalty_tier"].value_counts(dropna=False))

# missing-value code for age
customers["age"] = customers["age"].replace(-99, pd.NA)

# duplicate rows
orders = orders.drop_duplicates()
print("orders after dedup:", len(orders))

# satisfaction by channel, zeros not yet recoded (mirrors the planted error)
print(orders.groupby("channel")["satisfaction"].mean().round(2))

# satisfaction with 0 recoded as missing
orders.loc[~orders["satisfaction"].isin([1, 2, 3, 4, 5]), "satisfaction"] = pd.NA
print(orders.groupby("channel")["satisfaction"].mean().round(2))

# revenue by region
oc = orders.merge(customers, on="customer_id", how="left")
rev = oc.groupby("region")["order_total"].sum()
print((rev / rev.sum()).round(3))
print("revenue in regional table:", round(rev.sum(), 2),
      " total revenue:", round(orders["order_total"].sum(), 2))

# category revenue using the website category list
lc = lines.merge(web_cats, on="product_id", how="left")
print("rows before and after merge:", len(lines), len(lc))
print(lc.groupby("category")["line_total"].sum().sort_values(ascending=False).round(0))
print("sum of category revenue:", round(lc["line_total"].sum(), 2))
