# Chapter 2: What Do the Data Actually Say? -- the chapter's main code in Python.
# Run from the chapter folder:  python3 python/ch02_main.py
# Lines that start with "#### " mark where one block of the chapter ends and the next begins.
import os
import sys

import numpy as np
import pandas as pd


pd.set_option("display.width", 90)


def mark(label):
    print("#### " + label)


# ======================= Reading and Inspecting Data =======================
mark("B01 read")
# only empty cells mean missing; "None" is a loyalty tier, not a missing value
customers = pd.read_csv("data/customers.csv", keep_default_na=False, na_values=[""])
orders = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
print(customers.dtypes)
print(customers.head())

mark("B02 ranges")
print(customers["age"].describe().round(2))
print(orders.groupby("channel")["satisfaction"].value_counts(dropna=False)
      .unstack("channel", fill_value=0).sort_index())
print(customers["loyalty_tier"].value_counts(dropna=False))
print(len(orders), orders["order_id"].nunique())

mark("CHECK default read of loyalty_tier")
print(pd.read_csv("data/customers.csv")["loyalty_tier"].value_counts(dropna=False))

# ======================= Cleaning =======================
mark("B03 dates")
d = customers["signup_date"]
parsed = pd.to_datetime(d, format="%Y-%m-%d", errors="coerce")          # 2023-11-01
parsed = parsed.fillna(pd.to_datetime(d, format="%m/%d/%Y", errors="coerce"))   # 11/01/2023
parsed = parsed.fillna(pd.to_datetime(d, format="%B %d, %Y", errors="coerce"))  # November 01, 2023
customers["signup_date"] = parsed
print("failed to convert:", customers["signup_date"].isna().sum())
print("earliest:", customers["signup_date"].min().date(),
      " latest:", customers["signup_date"].max().date())

mark("B04 age")
customers["age"] = customers["age"].replace(-99, np.nan)
print(customers["age"].describe().round(2))
print("missing ages:", customers["age"].isna().sum())

mark("B05 dedup")
orders_dedup = orders.drop_duplicates()
print(len(orders), len(orders_dedup), orders_dedup["order_id"].nunique())

mark("B06 naive satisfaction")
print(orders_dedup.groupby("channel")["satisfaction"]
      .agg(avg_satisfaction="mean", responses="count").round(2))

mark("B07 corrected satisfaction")
orders_clean = orders_dedup.copy()
sat = orders_clean["satisfaction"]
orders_clean["satisfaction"] = sat.where(sat.isin([1, 2, 3, 4, 5]))  # else missing
print(orders_clean.groupby("channel")["satisfaction"]
      .agg(avg_satisfaction="mean", responses="count",
           response_rate=lambda s: s.notna().mean())
      .round({"avg_satisfaction": 2, "response_rate": 3}))

mark("CHECK distribution of satisfaction")
resp = orders_clean.dropna(subset=["satisfaction"])
print(resp.groupby("channel")["satisfaction"]
      .agg(top_two=lambda s: (s >= 4).mean(), bottom_two=lambda s: (s <= 2).mean()).round(3))
print("store zeros before / after dedup:",
      ((orders["channel"] == "Store") & (orders["satisfaction"] == 0)).sum(),
      ((orders_dedup["channel"] == "Store") & (orders_dedup["satisfaction"] == 0)).sum())

# loyalty_tier is ordinal: give it its natural order
customers["loyalty_tier"] = pd.Categorical(customers["loyalty_tier"],
                                           categories=["None", "Silver", "Gold"], ordered=True)
print(customers["loyalty_tier"].value_counts(sort=False))

# ======================= Joining Tables =======================
mark("B08 one-to-many join")
print(len(orders_clean))
orders_cust = orders_clean.merge(customers, on="customer_id", how="left")
print(len(orders_cust))

mark("B09 revenue by region")
by_region = orders_cust.groupby("region", dropna=False)["order_total"].sum().to_frame("revenue")
by_region["share"] = by_region["revenue"] / by_region["revenue"].sum()
print(by_region.round({"revenue": 0, "share": 4}))

mark("CHECK region without the missing group (pandas default)")
r0 = orders_cust.groupby("region")["order_total"].sum()
print((r0 / r0.sum()).round(3), round(r0.sum(), 2))

mark("B10 category via website list (planted error)")
lines = pd.read_csv("data/order_lines.csv")
web_cats = pd.read_csv("data/web_categories.csv")
lines_cat = lines.merge(web_cats, on="product_id", how="left")
print(lines_cat.groupby("category")["line_total"].sum()
      .sort_values(ascending=False).round(0))

mark("B11 checks")
print("rows before and after the join:", len(lines), len(lines_cat))
print("revenue before and after the join:",
      round(lines["line_total"].sum(), 2), round(lines_cat["line_total"].sum(), 2))
print("products listed more than once:", web_cats["product_id"].duplicated().sum())

mark("CHECK validate raises")
try:
    lines.merge(web_cats, on="product_id", how="left", validate="many_to_one")
except Exception as e:
    print(type(e).__name__, str(e)[:120])

mark("B12 category via product master")
products = pd.read_csv("data/products.csv")
by_cat = (lines.merge(products[["product_id", "primary_category"]], on="product_id", how="left")
          .groupby("primary_category")["line_total"].sum().to_frame("revenue")
          .sort_values("revenue", ascending=False))
by_cat["share"] = by_cat["revenue"] / by_cat["revenue"].sum()
print(by_cat.round({"revenue": 0, "share": 3}))

# ======================= Clickstream =======================
mark("B13 first answer: 30-minute sessions")
ev = pd.read_csv("data/web_events.csv", parse_dates=["timestamp"])
ev = ev.sort_values(["user_id", "timestamp"])
ev_nobot = ev[~ev["user_agent"].str.contains("bot", case=False)]   # drop declared bots

def sessionize(ev, timeout_min):
    # a visitor's new session starts after a pause longer than timeout_min minutes
    ev = ev.copy()
    ev["gap_min"] = ev.groupby("user_id")["timestamp"].diff().dt.total_seconds() / 60
    ev["new_session"] = ev["gap_min"].isna() | (ev["gap_min"] > timeout_min)
    ev["session_id"] = (ev["user_id"] + "-" +
                        ev.groupby("user_id")["new_session"].cumsum().astype(str))
    return ev

def conv_by_device(ev):
    # sessions, sessions with a purchase, and conversion rate in percent, by device
    ev = ev.assign(bought=ev["event_type"] == "purchase")
    per_session = ev.groupby(["device", "session_id"])["bought"].any()
    out = per_session.groupby("device").agg(
        sessions="size", purchases="sum", conversion="mean")
    out["conversion"] = (100 * out["conversion"]).round(2)
    return out

print(conv_by_device(sessionize(ev_nobot, 30)))   # 30-minute timeout

mark("CHECK gaps computed down the whole table (no grouping by visitor)")
flat = ev_nobot.copy()
g = flat["timestamp"].diff().dt.total_seconds() / 60
flat["session_id"] = (g.isna() | (g > 120)).cumsum().astype(str)
print(conv_by_device(flat))
print(conv_by_device(sessionize(ev_nobot, 120)))

mark("CHECK one session per visitor per day")
day = ev_nobot.copy()
day["session_id"] = day["user_id"] + " " + day["timestamp"].dt.date.astype(str)
print(conv_by_device(day))

mark("B14 gaps by band")
gaps = sessionize(ev_nobot, 30).dropna(subset=["gap_min"])
bands = pd.cut(gaps["gap_min"], [0, 10, 30, 90, 180, 1440, np.inf], include_lowest=True,
               labels=["0-10 min", "10-30 min", "30-90 min", "90-180 min",
                       "3-24 hours", "over 1 day"])
print(pd.crosstab(bands, gaps["device"]))   # one column per device

mark("B15 timeout sensitivity")
rows = []
for tmo in [10, 30, 60, 120, 240, 1440]:
    conv = conv_by_device(sessionize(ev_nobot, tmo))["conversion"]
    rows.append({"timeout_min": tmo, **conv.to_dict()})
print(pd.DataFrame(rows).to_string(index=False))

mark("B16 bots")
s = sessionize(ev_nobot, 120)
s["gap_sec"] = s.groupby("session_id")["timestamp"].diff().dt.total_seconds()
s["page"] = s["event_type"] == "page_view"
s["bought"] = s["event_type"] == "purchase"
s["carted"] = s["event_type"] == "add_to_cart"
sess = (s.groupby(["user_id", "device", "session_id"])          # one row per session
        .agg(start=("timestamp", "min"), pages=("page", "sum"),
             median_gap_sec=("gap_sec", "median"),
             bought=("bought", "any"), carted=("carted", "any"))
        .reset_index())
sess["suspect_bot"] = (sess["pages"] >= 15) & (sess["median_gap_sec"] < 5) & ~sess["carted"]
print(sess.groupby("device").apply(lambda g: pd.Series({
    "all_sessions": round(100 * g["bought"].mean(), 2),
    "humans_only": round(100 * g.loc[~g["suspect_bot"], "bought"].mean(), 2)})))

mark("B16b flagged sessions")
print(sess.groupby("device")["suspect_bot"].sum().rename("suspected_bots"))

# ======================= APIs =======================
mark("B17 first loop")
sys.path.append("python")   # folder with fake_reviews_api.py; run from the chapter folder
from fake_reviews_api import fake_reviews_api, api_wait   # the simulated platform
out, page = [], 1
while True:
    resp = fake_reviews_api(page)
    out += resp["reviews"]
    if resp.get("next_page") is None:
        break
    page = resp["next_page"]
dates = [r["date"] for r in out]
ratings = [r["rating"] for r in out if "rating" in r]
print("Reviews collected:", len(out), "of total_count", resp["total_count"])
print("Date range:", min(dates), "to", max(dates))
print("Average rating:", round(np.mean(ratings), 2))

mark("B18 revised loop")
# no reset: the platform still remembers the first loop's requests, so the first answer is a 429
out, page = [], 1
while True:
    resp = fake_reviews_api(page)
    if resp["status"] == 429:                 # too many requests: wait, try again
        api_wait(resp["retry_after"])
        continue
    if resp["status"] != 200:
        raise RuntimeError(f"Unexpected status {resp['status']}")
    out += resp["reviews"]
    if resp["next_page"] is None:             # a real last page
        break
    page = resp["next_page"]
df = pd.DataFrame(out)
print("Reviews collected:", len(df), "of total_count", resp["total_count"])
print("Ratings missing:", df["rating"].isna().sum())
print("Field names seen:", ", ".join(sorted({k for r in out for k in r})))
print("Average rating (missing dropped):", round(df["rating"].mean(), 2))

mark("B19 both field names")
df["rating"] = df["rating"].fillna(df["stars"])
df["period"] = np.where(df["date"] >= "2024-06-01", "June 2024 onward", "Before June 2024")
print(df.groupby("period")["rating"].agg(
    reviews="size", average="mean", share_1_or_2=lambda r: (r <= 2).mean())
    .round({"average": 2, "share_1_or_2": 3}))
print("Average rating, all reviews:", round(df["rating"].mean(), 2))

# ======================= Consent =======================
mark("B20 tracked vs full record")
visits = pd.read_csv("data/consent_visits.csv")      # one row per visit
consent_rate = visits["consented"].mean()             # overall rate, 0.543
server = (visits.groupby("channel")                   # order system: every visit
          .agg(visits=("purchase", "size"), orders=("purchase", "sum")).reset_index())
t = (visits[visits["consented"]].groupby("channel")   # analytics: consenters only
     .agg(tracked_visits=("purchase", "size"), tracked_orders=("purchase", "sum"))
     .reset_index())
t["tracked_conversion"] = (100 * t["tracked_orders"] / t["tracked_visits"]).round(2)
t["est_orders"] = (t["tracked_orders"] / consent_rate).round().astype(int)
t = t.merge(server, on="channel")
t["true_conversion"] = (100 * t["orders"] / t["visits"]).round(2)
print(t[["channel", "tracked_conversion", "true_conversion", "est_orders", "orders"]]
      .rename(columns={"orders": "true_orders"}).to_string(index=False))

mark("CHECK overall consent")
print(round(consent_rate, 3), visits.dtypes.to_dict())

mark("B21 consent by channel")
print(visits.groupby("channel")[["consented", "returning"]].mean().round(3)
      .rename(columns={"consented": "consent_rate", "returning": "returning_share"}))

mark("B22 weighting")
rates = visits.groupby("returning")["consented"].mean().rename("rate")
w = visits[visits["consented"]].join(rates, on="returning")
w["w"] = 1 / w["rate"]                  # each tracked visitor stands for 1/rate visitors
w["wp"] = w["w"] * w["purchase"]
res = w.groupby("channel")[["wp", "w"]].sum()
res["weighted_conversion"] = (100 * res["wp"] / res["w"]).round(2)
res["weighted_orders"] = res["wp"].round().astype(int)
res = res.reset_index().merge(server, on="channel")
res["true_conversion"] = (100 * res["orders"] / res["visits"]).round(2)
print(res[["channel", "weighted_conversion", "true_conversion", "weighted_orders", "orders"]]
      .rename(columns={"orders": "true_orders"}).to_string(index=False))

mark("B22b consent rates by group")
print(rates.round(3))

mark("B23 cookies")
# visits are the 120-minute sessions, without suspected bots
visits_ev = sess[~sess["suspect_bot"]].sort_values(["user_id", "start"])
visits_ev["days_since"] = (visits_ev.groupby("user_id")["start"].diff()
                           .dt.total_seconds() / 86400)
new_cookie = visits_ev["days_since"].isna() | (visits_ev["days_since"] > 7)
visits_ev["cookie_id"] = (visits_ev["user_id"] + "-" +
                          new_cookie.groupby(visits_ev["user_id"]).cumsum().astype(str))
print("Unique visitors, permanent ID:", visits_ev["user_id"].nunique())
print("Unique visitors, 7-day cookie:", visits_ev["cookie_id"].nunique())
print("Share of visits by returning visitors, permanent ID:",
      round(visits_ev["days_since"].notna().mean(), 3))
print("Share of visits by returning visitors, 7-day cookie:",
      round(visits_ev["cookie_id"].duplicated().mean(), 3))

# ======================= Same Analysis in R: Python defaults behind Table 2.4's notes =======================
mark("B24 defaults")
cust_default = pd.read_csv("data/customers.csv")            # default missing-value markers
print("customers with tier None, default reading:",
      (cust_default["loyalty_tier"] == "None").sum())
share = orders_cust.groupby("region")["order_total"].sum()   # default drops missing regions
print("South's share, missing regions dropped:", round(100 * share["South"] / share.sum(), 1))
flat = ev_nobot.copy()                     # gaps down the whole table, not within each visitor
gap = flat["timestamp"].diff().dt.total_seconds() / 60
flat["session_id"] = (gap.isna() | (gap > 120)).cumsum().astype(str)
print(conv_by_device(flat))
