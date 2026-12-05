# ch14_main.py
# Chapter 14, Do Promotions Pay? Main analysis in Python.
# Run from inside the promotions/ folder:  python3 python/ch14_main.py
# Reads data/store_weeks.csv, data/panel_purchases.csv, data/coupon_test.csv,
# data/true_decomposition.csv, data/true_elasticity_shares.csv and, for Figure 14.1 only,
# data/store1_cindervale_without_promotions.csv.
# Blocks between "# === doc" and "# === end" are the chapter's code blocks, in the chapter's
# order (a block that ends in a bare expression, whose display is a table in the chapter, is
# wrapped in print() here). Other lines are checks and the figure.
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# === doc: Table 14.2, the category
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sw = pd.read_csv("data/store_weeks.csv")
cat_table = sw.groupby("brand").agg(shelf_price=("price", "max"), promoted_weeks=("promo", "sum"))
cat_table["bags_regular_week"] = sw[sw["promo"] == 0].groupby("brand")["units"].mean()
cat_table["bags_promotion_week"] = sw[sw["promo"] == 1].groupby("brand")["units"].mean()
cat_table["share_of_bags"] = sw.groupby("brand")["units"].sum() / sw["units"].sum()
print((cat_table.round(3)).to_string())
# === end

# === doc: naive bump (first prompt)
sw = pd.read_csv("data/store_weeks.csv")
focal = sw[sw["brand"] == "Cindervale"].sort_values(["store", "week"])
base = focal[focal["promo"] == 0].groupby("store")["units"].mean()
ev = focal[focal["promo"] == 1].assign(baseline=lambda x: x["store"].map(base))
naive = pd.DataFrame({"events": [len(ev)], "promo_units": [ev["units"].sum()],
                      "baseline_units": [ev["baseline"].sum()],
                      "bump": [(ev["units"] - ev["baseline"]).sum()]})
print(naive.round(1).to_string(index=False))
# === end

# === doc: moving-median baseline
# leave out promotion weeks and the three weeks after each, then take a centered 9-week median
g = focal.groupby("store")["promo"]
after = sum(g.shift(k, fill_value=0) for k in (1, 2, 3))
clean = focal["units"].where((focal["promo"] == 0) & (after == 0))
base_mm = clean.groupby(focal["store"]).transform(
    lambda x: x.rolling(9, center=True, min_periods=1).median())
print("Bump with the moving-median baseline:", round((focal["units"] - base_mm)[focal["promo"] == 1].sum()))
# === end

# === doc: net gain (What Went Wrong box)
truth = pd.read_csv("data/true_decomposition.csv").set_index("quantity")["value"]
print("True net gain:", truth["focal_net"], " short of the bump by",
      f"{1 - truth['focal_net'] / naive['bump'][0]:.0%}")
# === end

# === doc: post-promotion regression
units = sw.pivot(index=["store", "week"], columns="brand", values="units").add_prefix("units_")
promo = sw.pivot(index=["store", "week"], columns="brand", values="promo").add_prefix("promo_")
wide = units.join(promo).reset_index()
wide.columns = wide.columns.str.replace(" ", "_")
wide = wide.rename(columns={"promo_Cindervale": "focal_promo"}).sort_values(["store", "week"])
for k in range(1, 6):
    wide[f"post{k}"] = wide.groupby("store")["focal_promo"].shift(k, fill_value=0)
rhs = ("focal_promo + post1 + post2 + post3 + post4 + post5"
       " + promo_Driftwood + promo_Alder_Hill + C(store)")
fit = smf.ols("units_Cindervale ~ " + rhs, data=wide).fit()
terms = ["focal_promo", "post1", "post2", "post3", "post4", "post5"]
print(fit.params[terms].round(1).to_string())
# === end

print("check: store_weeks rows:", len(sw), " rows after reshaping:", len(wide))

# === doc: Figure 14.2, store 1 after reshaping
print((wide.loc[(wide["store"] == 1) & wide["week"].between(2, 6),
         ["store", "week", "units_Cindervale", "focal_promo", "post1", "post2"]]).to_string())
# === end

# === doc: same regression, other outcomes (Table 14.3)
wide["category"] = wide[["units_Cindervale", "units_Driftwood",
                         "units_Alder_Hill", "units_Marlow_Select"]].sum(axis=1)
ys = ["units_Cindervale", "units_Driftwood", "units_Alder_Hill",
      "units_Marlow_Select", "category"]
eff = pd.DataFrame({y: smf.ols(y + " ~ " + rhs, data=wide).fit().params[terms] for y in ys})
print(pd.DataFrame({"promotion_week": eff.loc["focal_promo"], "five_weeks_after": eff.loc[terms[1:]].sum(),
                    "net": eff.sum()}).round(1).to_string())
# === end

# === doc: decomposition (Table 14.4)
n_ev = int(wide["focal_promo"].sum())
lags = terms[1:]
est = pd.Series({
    "gross_bump": eff.loc["focal_promo", "units_Cindervale"] * n_ev,
    "switching": -eff.loc["focal_promo", ys[1:4]].sum() * n_ev,
    "acceleration": -eff.loc[lags, "category"].sum() * n_ev,
    "expansion": eff["category"].sum() * n_ev,
    "focal_net": eff["units_Cindervale"].sum() * n_ev})
truth = pd.read_csv("data/true_decomposition.csv").set_index("quantity")["value"]
print(pd.DataFrame({"estimate": est.round(), "truth": truth[est.index],
                    "true_share": (truth[est.index] / truth["gross_bump"]).round(3)}).to_string())
# === end

# (text) the same regressions with lags built on rows sorted by week alone (no grouping by store)
bad = wide.sort_values(["week", "store"]).copy()
for k in range(1, 6):
    bad[f"post{k}"] = bad["focal_promo"].shift(k, fill_value=0)   # the row above belongs to another store
eff_bad = pd.DataFrame({y: smf.ols(y + " ~ " + rhs, data=bad).fit().params[terms] for y in ys})
print("Lags across stores: net gain per promotion", round(eff_bad["units_Cindervale"].sum(), 1),
      "(correct", round(eff["units_Cindervale"].sum(), 1), "; truth", round(truth["focal_net"] / n_ev, 1), ")",
      " category gain", round(eff_bad["category"].sum() * n_ev), "(truth", round(truth["expansion"]), ")")

# === doc: category numbers (What Went Wrong box)
retail_margin = pd.Series({"change_Cindervale": 2.29, "change_Driftwood": 2.19,
                           "change_AlderHill": 2.39, "change_MarlowSelect": 2.89})
change = truth[retail_margin.index]
print("Category change:", change.sum(), f"bags, {change.sum() / (sw['units'].sum() - change.sum()):.1%}")
print("Marlow Select:", change["change_MarlowSelect"], "bags, margin",
      round(2.89 * change["change_MarlowSelect"]))
print("Coffee profit change at regular margins:", round((retail_margin * change).sum()))
# === end

# === doc: household panel
p = pd.read_csv("data/panel_purchases.csv").sort_values(["household", "week"])
hg = p.groupby("household")
p["prev_brand"] = hg["brand"].shift(1)
p["weeks_since"] = p["week"] - hg["week"].shift(1)
p["weeks_to_next"] = hg["week"].shift(-1) - p["week"]
c = p[(p["brand"] == "Cindervale") & p["prev_brand"].notna()]
print(c.groupby("on_promo").agg(
    purchases=("bags", "size"),
    prev_other_brand=("prev_brand", lambda s: (s != "Cindervale").mean()),
    bags_per_trip=("bags", "mean"),
    weeks_since_last=("weeks_since", "mean"),
    weeks_to_next=("weeks_to_next", "mean")).round(3).to_string())
# === end

# === doc: Figure 14.3, as purchases
h1 = p.loc[p["household"] == 1, ["household", "week", "brand", "bags", "on_promo"]]
print((h1.head(4)).to_string())
# === end

# === doc: Figure 14.3, as household-weeks
hw1 = pd.DataFrame({"household": 1, "week": range(1, 9)}).merge(h1[["week", "bags", "brand"]],
                                                              on="week", how="left")
hw1["bought"] = hw1["bags"].notna().astype(int)
hw1["bags"] = hw1["bags"].fillna(0).astype(int)
print((hw1[["household", "week", "bought", "bags", "brand"]].fillna("")).to_string())
# === end

weeks = np.sort(sw["week"].unique())
hh_store = p[["household", "store"]].drop_duplicates()
print("households:", p["household"].nunique(), " purchase rows:", len(p),
      " household-weeks with a purchase:", len(p[["household", "week"]].drop_duplicates()))

hhw = hh_store.merge(pd.DataFrame({"week": weeks}), how="cross")
bought = p[["household", "week"]].drop_duplicates().assign(bought=1)
hhw = hhw.merge(bought, on=["household", "week"], how="left").fillna({"bought": 0})
cprom = focal[["store", "week", "promo"]].rename(columns={"promo": "cind_promo"})
hhw = hhw.merge(cprom, on=["store", "week"], how="left")
print("household-week rows:", len(hhw))
print(hhw.groupby("cind_promo")["bought"].agg(["size", "mean"]).round(3).to_string())

# === doc: Table 14.5, two decompositions
shares = pd.read_csv("data/true_elasticity_shares.csv")
units_view = truth[["switching", "acceleration", "expansion"]] / truth["gross_bump"]
print(shares.round(3).to_string(index=False))
print(units_view.round(3).to_string())
# === end

# === doc: manufacturer's profit
mfr_margin, deal, fwd_weeks = 6.70 - 3.10, 2.50, 2
base_wk = focal.loc[focal["promo"] == 0, "units"].mean()
promo_units = focal.loc[focal["promo"] == 1, "units"].sum()
fwd_units = fwd_weeks * base_wk * n_ev
naive_mfr = mfr_margin * naive["bump"][0] - deal * promo_units
true_mfr = mfr_margin * truth["focal_net"] - deal * (promo_units + fwd_units)
print("Naive (bump x margin, deal on promotion-week bags):", round(naive_mfr))
print("True (net gain x margin, deal also on forward-bought bags):", round(true_mfr))
print("Forward-bought bags:", round(fwd_units), " baseline bags per store-week:", round(base_wk, 1))
# === end

# === doc: retailer's profit
retail_margin = pd.Series({"change_Cindervale": 2.29, "change_Driftwood": 2.19,
                           "change_AlderHill": 2.39, "change_MarlowSelect": 2.89})
category_change = (retail_margin * truth[retail_margin.index]).sum()
fwd_gain = (4.79 - 2.29) * fwd_units
ret_true = category_change + (2.54 - 2.29) * promo_units + fwd_gain
print("Brand team's claim (bump x Cindervale margin):", round(2.29 * naive["bump"][0]))
print("True change in retailer profit:", round(ret_true))
print("  of which forward buying:", round(fwd_gain))
print("  of which category margin change:", round(category_change))
# === end

# === doc: Table 14.6, who gains
other = ["change_Driftwood", "change_AlderHill", "change_MarlowSelect"]
gains = pd.DataFrame({
    "manufacturer": [mfr_margin * truth["focal_net"], np.nan, np.nan, -deal * promo_units, -deal * fwd_units],
    "retailer": [2.29 * truth["focal_net"], (retail_margin[other] * truth[other]).sum(),
                 2.89 * truth["change_MarlowSelect"], (2.54 - 2.29) * promo_units, fwd_gain]},
    index=["extra Cindervale bags", "other brands", "of which Marlow Select",
           "deal on promotion-week bags", "deal on forward-bought bags"])
gains.loc["total"] = gains.drop("of which Marlow Select").sum()
print((np.sign(gains) * np.floor(gains.abs() + 0.5)   # whole dollars, halves rounded away from zero
       ).to_string())
# === end

# === doc: coupon test
d = pd.read_csv("data/coupon_test.csv")
margin, face, handling = 3.60, 1.50, 0.12
cost = d["redeemed"].sum() * (face + handling)
coupon_bags = d.loc[d["redeemed"] == 1, "bags"].sum()
print("Redemptions:", d["redeemed"].sum(), " bags bought with a coupon:", coupon_bags)
print("Naive profit:", round(coupon_bags * margin - cost))
s, h = d.loc[d["sent"] == 1, "bags"], d.loc[d["sent"] == 0, "bags"]
lift = s.mean() - h.mean()
se = np.sqrt(s.var() / len(s) + h.var() / len(h))
extra = lift * len(s)
print(f"Extra bags per member sent: {lift:.4f} "
      f"(95% interval {lift - 1.96 * se:.4f} to {lift + 1.96 * se:.4f})")
print("Extra bags:", round(extra), " profit:", round(extra * margin - cost))
print("Share of coupon bags that were extra:", round(extra / coupon_bags, 3))
# === end

# === doc: coupon by group (Table 14.7)
m = d.pivot_table(index="segment", columns="sent", values="bags", aggfunc="mean")
seg = pd.DataFrame({"members": d.groupby("segment").size(),
                    "lift": m[1] - m[0],
                    "redeem_rate": d[d["sent"] == 1].groupby("segment")["redeemed"].mean()})
seg["profit_per_coupon"] = seg["lift"] * margin - seg["redeem_rate"] * (face + handling)
# true values, known because the test is simulated: extra bags and redemption rate per coupon sent
true_lift = pd.Series({"loyal": 0.033, "nonbuyer": 0.022, "occasional": 0.110})
true_redeem = pd.Series({"loyal": 0.493, "nonbuyer": 0.035, "occasional": 0.1875})
seg["true_profit_per_coupon"] = true_lift * margin - true_redeem * (face + handling)
print(seg.round(3).to_string())
# === end

# === doc: deal dependence
cb = p[p["brand"] == "Cindervale"].assign(deal_bags=lambda x: x["bags"] * x["on_promo"])
hh = cb.groupby("household")[["deal_bags", "bags"]].sum()
print("Share of Cindervale buyers who bought only on promotion:",
      round((hh["deal_bags"] == hh["bags"]).mean(), 3))
print("Share of Cindervale bags bought on promotion:",
      round(hh["deal_bags"].sum() / hh["bags"].sum(), 3))
# === end

# ------------------------------------------------------- Figure 14.1
os.makedirs("figures", exist_ok=True)
s1 = focal[focal["store"] == 1].merge(
    pd.read_csv("data/store1_cindervale_without_promotions.csv"), on="week")
pw = s1.loc[s1["promo"] == 1, "week"]
fig, ax = plt.subplots(figsize=(10, 5))
for w in pw:
    ax.axvline(w, color="0.85", linewidth=1)
ax.plot(s1["week"], s1["units"], color="black", linewidth=1.5, label="Observed")
ax.plot(s1["week"], s1["units_without_promotions"], color="#c8102e", linewidth=1.5,
        linestyle="--", label="Without promotions (simulation truth)")
ax.set_xlabel("Week", fontsize=16)
ax.set_ylabel("Cindervale bags sold, store 1", fontsize=16)
ax.tick_params(labelsize=14)
ax.set_xlim(0, 105)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=15)
ax.spines[["top", "right"]].set_visible(False)
fig.patch.set_facecolor("white")
fig.tight_layout()
fig.savefig("figures/fig14_1_bump_and_dip_py.png", dpi=160, facecolor="white")
print("\nFigure saved.")
