# translate_promotions.py
# Python translation of the bump, baseline, and post-promotion regression.
# Run from inside the promotions/ folder:  python3 translate_promotions.py
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sw = pd.read_csv("data/store_weeks.csv")
truth = pd.read_csv("data/true_decomposition.csv").set_index("quantity")["value"]

wide = sw.pivot_table(index=["week", "store"], columns="brand",
                      values=["units", "promo"]).reset_index()
wide.columns = ["_".join([c for c in col if c]).replace(" ", "_") for col in wide.columns]
wide["category"] = wide[[c for c in wide.columns if c.startswith("units_")]].sum(axis=1)
wide = wide.rename(columns={"promo_Cindervale": "focal_promo"})

def fit(df):
    f = ("units_Cindervale ~ focal_promo + post1 + post2 + post3 + post4 + post5"
         " + promo_Driftwood + promo_Alder_Hill + C(store)")
    cat = f.replace("units_Cindervale", "category")
    return smf.ols(f, df).fit().params, smf.ols(cat, df).fit().params

n_ev = int(wide["focal_promo"].sum())
lags = ["post1", "post2", "post3", "post4", "post5"]

# 1. Faithful: lags computed within each store, in week order
a = wide.sort_values(["store", "week"]).copy()
for k in range(1, 6):
    a[f"post{k}"] = a.groupby("store")["focal_promo"].shift(k).fillna(0)
fa, ca = fit(a)

# 2. As first written: shift() on the table as pivoted (sorted by week, then store)
b = wide.copy()
for k in range(1, 6):
    b[f"post{k}"] = b["focal_promo"].shift(k).fillna(0)
fb, cb = fit(b)

def summary(f, c):
    return {"lift per event": f["focal_promo"],
            "dip, five weeks": f[lags].sum(),
            "net per event": f["focal_promo"] + f[lags].sum(),
            "category net, all events": (c["focal_promo"] + c[lags].sum()) * n_ev}

out = pd.DataFrame({"python_faithful": summary(fa, ca), "python_unsorted_shift": summary(fb, cb)})
out.loc["net per event", "truth"] = truth["focal_net"] / n_ev
out.loc["category net, all events", "truth"] = truth["expansion"]
print(out.round(1))

# 3. Baselines for the bump
focal = sw[sw.brand == "Cindervale"].sort_values(["store", "week"]).copy()
g = focal.groupby("store")
after = sum(g["promo"].shift(k).fillna(0) for k in (1, 2, 3))
focal["keep"] = (focal["promo"] == 0) & (after == 0)
masked = focal["units"].where(focal["keep"])
focal["base_centered"] = masked.groupby(focal["store"]).transform(
    lambda x: x.rolling(9, center=True, min_periods=1).median())
focal["base_default"] = g["units"].transform(lambda x: x.rolling(9).median())
pw = focal["promo"] == 1
print("\nBump, centered median excluding promotion weeks:",
      round((focal["units"] - focal["base_centered"])[pw].sum()))
print("Bump, pandas default rolling(9).median():",
      round((focal["units"] - focal["base_default"])[pw].sum()),
      "  promotion weeks with no baseline:", int(focal.loc[pw, "base_default"].isna().sum()))
print("True gross bump:", truth["gross_bump"])
