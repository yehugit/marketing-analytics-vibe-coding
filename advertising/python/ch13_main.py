# Chapter 13: Is the Advertising Working? -- main analysis in Python.
# Run from the chapter folder:  python3 python/ch13_main.py
# Mossgrove Coffee is fictional; all data are simulated.
# Blocks between "# === doc" and "# === end" are the chapter's code blocks, in the chapter's order
# (a block that ends in a bare expression is wrapped in print() here). Other lines are
# figures and checks that back numbers in the prose.
import os


# === doc: imports, campaign_roi() and Mossgrove's plan (the chapter's first block)
import itertools
from math import factorial

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.optimize import brentq, curve_fit
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.api import VAR

def campaign_roi(impressions, price_per_k, ctr, cvr, profit_per_order):
    cost = impressions / 1000 * price_per_k
    orders = impressions * ctr * cvr
    profit = orders * profit_per_order
    return (profit - cost) / cost

roi = campaign_roi(2_000_000, 6.00, 0.009, 0.035, 22)
print(f"Cost ${2_000_000 / 1000 * 6:,.0f}, orders {2_000_000 * 0.009 * 0.035:.0f}, return {100 * roi:.1f}%")
# === end


from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs("figures", exist_ok=True)
pd.set_option("display.width", 120)
MARGIN = 0.35
plt.rcParams.update({"font.size": 14, "axes.labelsize": 16, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 14})


def save_figure(fig, name):
    # About 1,600 pixels wide, white background, no transparency
    from PIL import Image
    path = f"figures/{name}_py.png"
    fig.tight_layout()
    fig.savefig(path, dpi=1600 / fig.get_size_inches()[0], facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").save(path)


def section(title):
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)

# === doc: Monte Carlo
rng = np.random.default_rng(3034)
n = 10_000
ctr_draw = rng.beta(9 * 20, 991 * 20, n)   # mean 0.009, sd about 0.0007
cvr_draw = rng.beta(35 * 2, 965 * 2, n)    # mean 0.035, sd about 0.0041
roi_draw = campaign_roi(2_000_000, 6.00, ctr_draw, cvr_draw, 22)
print(f"Mean return {100 * roi_draw.mean():.1f}%; 5th to 95th percentile "
      f"{100 * np.quantile(roi_draw, 0.05):.1f}% to {100 * np.quantile(roi_draw, 0.95):.1f}%")
print(f"Probability the campaign loses money: {100 * (roi_draw < 0).mean():.1f}%")
print(f"sd of ctr draws {ctr_draw.std(ddof=1):.5f}, sd of cvr draws {cvr_draw.std(ddof=1):.5f}")
# === end

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="white")
ax.hist(100 * roi_draw, bins=50, color="0.8", edgecolor="white")
ax.axvline(0, linestyle="--", color="black", linewidth=1.5)
ax.set_xlabel("Return on the campaign (percent)")
ax.set_ylabel("Number of draws")
save_figure(fig, "fig13_2_roi_simulation")

# === doc: break-even values
def gap_ctr(ctr):
    return campaign_roi(2_000_000, 6.00, ctr, 0.035, 22) - 0

def gap_price(price):
    return campaign_roi(2_000_000, price, 0.009, 0.035, 22) - 0.25

be_ctr = brentq(gap_ctr, 0, 0.05, xtol=1e-12)
max_price = brentq(gap_price, 0.01, 50, xtol=1e-12)
print(f"Break-even click-through rate: {100 * be_ctr:.4f}%")
print(f"Highest price per thousand for a 25% return: ${max_price:.4f}")
# === end

# === doc: a target no campaign reaches (the error is caught and printed)
def gap_absurd(ctr):
    return campaign_roi(2_000_000, 6.00, ctr, 0.035, 22) - 200

try:
    brentq(gap_absurd, 0, 1)
except ValueError as err:
    print(f"{type(err).__name__}: {err}")
# === end

# === doc: the widened search
root = brentq(gap_absurd, 0, 10)
print(f"Solution for a 20,000% return: ctr = {100 * root:.1f}%")
# === end

# === doc: ad stock and the three schedules
def adstock(spend, lam):
    spend = np.asarray(spend, dtype=float)
    stock = np.zeros(len(spend))
    stock[0] = spend[0]
    for t in range(1, len(spend)):
        stock[t] = spend[t] + lam * stock[t - 1]
    return stock

weeks = np.arange(1, 21)
schedules = pd.DataFrame({"blitz": np.where(weeks <= 5, 4.0, 0.0),
                          "pulsing": np.where(np.isin(weeks, [1, 5, 9, 13, 17]), 4.0, 0.0),
                          "even": np.ones(20)})
for lam in (0.5, 0.9):
    stock = schedules.apply(adstock, lam=lam)
    print(f"Carryover rate {lam}")
    print(pd.DataFrame({"total_spend": schedules.sum(), "total_adstock": stock.sum(),
                        "peak": stock.max(), "week_20": stock.iloc[19],
                        "weeks_above": (stock >= 1.5).sum(),
                        "still_to_come": stock.iloc[19] * lam / (1 - lam)}).T.round(2))
    if lam == 0.5:
        print()
# === end


stock05 = schedules.apply(adstock, lam=0.5)
fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="white")
for col, ls, lab in zip(schedules.columns, ["-", "--", ":"], ["Blitz", "Pulsing", "Even"]):
    ax.plot(weeks, stock05[col], linestyle=ls, color="black", linewidth=2, label=lab)
ax.set_xticks([1, 4, 8, 12, 16, 20])
ax.set_xlabel("Week")
ax.set_ylabel("Ad stock ($ million)")
ax.legend(frameon=False)
save_figure(fig, "fig13_3_schedules")


# === doc: regional response test
mk = pd.read_csv("data/response_test.csv")

def s_curve(x, a, c, d):
    return a * x**c / (d**c + x**c)

lin = smf.ols("lift ~ spend", data=mk).fit()
est, _ = curve_fit(s_curve, mk["spend"], mk["lift"], p0=[80, 2, 15])
slope = lin.params["spend"]
print(f"Linear fit: sales lift per $1 of spend = {slope:.3f}; profit per $1 = {0.35 * slope - 1:.3f}")
truth = [90, 2.2, 14]                                  # the curve that generated the test data
print(pd.DataFrame({"estimate": est, "truth": truth}, index=["a", "c", "d"]).round(2))
grid = np.round(np.arange(0, 40.05, 0.1), 1)
r_true = lambda x: s_curve(x, *truth)
best_hat = grid[np.argmax(0.35 * s_curve(grid, *est) - grid)]
best_true = grid[np.argmax(0.35 * r_true(grid) - grid)]
print(f"Best spend per market-month: estimated {best_hat:.1f}, true {best_true:.1f} (thousand $)")
print(f"True monthly profit per market at: 0 -> 0.00, estimated best -> "
      f"{0.35 * r_true(best_hat) - best_hat:.2f}, true best -> {0.35 * r_true(best_true) - best_true:.2f}, "
      f"40 -> {0.35 * r_true(40) - 40:.2f}")
print(f"Average return per $1 at 40: {r_true(40) / 40:.2f} of sales; marginal return at 40: "
      f"{(r_true(40.01) - r_true(40)) / 0.01:.2f} of sales")
# === end

def judged_gap(p):
    c, d = p
    f = lambda x: 90 * x**c / (d**c + x**c)
    return (f(10) - 25) ** 2 + (f(20) - 60) ** 2
cal = minimize(judged_gap, x0=[2, 15], method="Nelder-Mead").x
print(f"Calibrated from judgments: shape c = {cal[0]:.2f}, half-saturation d = {cal[1]:.1f}")

fig, ax = plt.subplots(figsize=(8, 5.4), facecolor="white")
ax.scatter(mk["spend"], mk["lift"], facecolors="none", edgecolors="black")
ax.plot(grid, s_curve(grid, *est), color="black", linestyle="-", label="Fitted S-curve")
ax.plot(grid, lin.params["Intercept"] + slope * grid, color="black", linestyle="--", label="Straight line")
ax.plot(grid, grid / MARGIN, color="black", linestyle=":", label="Break-even (sales = spend / margin)")
ax.set_xlabel("Spend per market-month (thousand $)")
ax.set_ylabel("Sales lift (thousand $)")
ax.legend(frameon=False, loc="upper left")
save_figure(fig, "fig13_4_response")

# === doc: grid search without the season
mossgrove = pd.read_csv("data/mossgrove_weekly.csv")
LAMBDAS = np.round(np.arange(0, 0.951, 0.01), 2)

def fit_grid(data, formula):
    sse = [smf.ols(formula, data.assign(adstock=adstock(data["spend"], lam))).fit().ssr
           for lam in LAMBDAS]
    best = LAMBDAS[np.argmin(sse)]
    return best, smf.ols(formula, data.assign(adstock=adstock(data["spend"], best))).fit(), sse

def coef_table(model):
    return pd.DataFrame({"Estimate": model.params, "Std. Error": model.bse,
                         "t value": model.tvalues, "P>|t|": model.pvalues}).round(3)

def report(lam, model):
    b = model.params["adstock"]
    per_dollar = b / (1 - lam)                  # long-run sales per ad dollar
    return pd.Series({"lambda": lam, "beta": b, "sales_per_dollar": per_dollar,
                      "roi": per_dollar * 0.35 - 1})

lam_n, naive, _ = fit_grid(mossgrove, "sales ~ adstock")
print(coef_table(naive))
print()
print(pd.DataFrame({"without_holiday": report(lam_n, naive)}).T.round(3))
# === end

w = pd.to_datetime(mossgrove["week"])
print("check: rows:", len(mossgrove), " in date order:", w.is_monotonic_increasing,
      " all gaps 7 days:", bool((w.diff().dropna() == pd.Timedelta(days=7)).all()))
print("check: correlation of spend with holiday:", round(mossgrove["spend"].corr(mossgrove["holiday"]), 2))

# === doc: residuals by season
mossgrove["naive_resid"] = naive.resid
print(mossgrove.groupby("holiday")["naive_resid"].mean().round().astype(int).to_string())
# === end

# === doc: projected profit of an extra $120,000 (What Went Wrong box)
lam_h, with_h, _ = fit_grid(mossgrove, "sales ~ adstock + holiday")
for lab, (lam, model) in {"without the season": (lam_n, naive), "with the season": (lam_h, with_h)}.items():
    print(f"Profit from an extra $120,000, model {lab}: {120_000 * report(lam, model)['roi']:+,.0f}")
print(f"Truth (carryover 0.6, $1.00 of sales per $1 of ad stock): {120_000 * (0.35 / (1 - 0.6) - 1):+,.0f}")
# === end

# === doc: corrected model
lam_c, correct, sse_c = fit_grid(mossgrove, "sales ~ adstock + holiday")
print(coef_table(correct))
print()
print(pd.DataFrame({"with_holiday": report(lam_c, correct)}).T.round(3))
# === end

newest_first = mossgrove.iloc[::-1].reset_index(drop=True)
lam_r, rev_model, _ = fit_grid(newest_first, "sales ~ adstock + holiday")
print("Rows newest first:", report(lam_r, rev_model).round(3).to_dict())

fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="white")
ax.plot(LAMBDAS, np.array(sse_c) / 1e9, color="black", linewidth=2)
ax.axvline(lam_c, linestyle="--", color="black")
ax.set_xlabel("Carryover rate (lambda)")
ax.set_ylabel("Sum of squared errors (billions)")
save_figure(fig, "fig13_5_sse_by_lambda")

# === doc: position auction
names = np.array(["Mossgrove", "Rival A", "Rival B", "Rival C", "Rival D"])
quality = np.array([7, 7, 8, 5, 6])
slot_ctr = np.array([0.080, 0.050, 0.025])     # clicks per search, slots 1-3
reserve = 0.05

def run_gsp(bids):
    rank_score = bids * quality
    o = np.argsort(-rank_score, kind="stable")
    out = pd.DataFrame({"advertiser": names[o], "bid": bids[o], "quality": quality[o],
                        "ad_rank": rank_score[o]})
    next_rank = np.append(out["ad_rank"].to_numpy()[1:], 0)
    won = np.arange(len(out)) < len(slot_ctr)
    out["slot"] = np.where(won, np.arange(1, len(out) + 1), np.nan)
    out["price"] = np.where(won, np.maximum(next_rank / out["quality"], reserve) + 0.01, np.nan)
    out["ctr"] = np.where(won, np.append(slot_ctr, [0] * (len(out) - 3)), 0)
    return out

def mossgrove_profit(res, value=1.05):         # profit per 1,000 searches
    r = res[res["advertiser"] == "Mossgrove"].iloc[0]
    return 0.0 if pd.isna(r["slot"]) else 1000 * r["ctr"] * (value - r["price"])

bids = np.array([1.05, 1.20, 0.85, 0.65, 0.45])   # Mossgrove bids its value
res = run_gsp(bids)
print(res.round({"ad_rank": 2, "price": 2}).astype({"slot": "Int64"}).to_string(index=False))
print(f"Mossgrove profit per 1,000 searches, bidding its value $1.05: ${mossgrove_profit(res):.2f}")
rows = []
for b in [0.60, 0.70, 0.90, 0.95, 1.05, 1.25, 1.40]:
    r = run_gsp(np.r_[b, bids[1:]])
    rows.append({"bid": b, "slot": int(r.loc[r["advertiser"] == "Mossgrove", "slot"].iloc[0]),
                 "profit": round(mossgrove_profit(r), 2)})
print(pd.DataFrame(rows).to_string(index=False))
# === end

# lowest and highest bids that keep slot 3
slots = {}
for b in np.round(np.arange(0.30, 1.601, 0.01), 2):
    bb = bids.copy(); bb[0] = b
    r = run_gsp(bb)
    slots[b] = r.loc[r["advertiser"] == "Mossgrove", ["slot", "price"]].iloc[0].tolist()
third = [b for b, s in slots.items() if s[0] == 3]
print("Bids giving slot 3:", min(third), "to", max(third), " price", slots[third[0]][1])
q9 = quality.copy(); q9[0] = 9
b70 = bids.copy(); b70[0] = 0.70
quality_chapter = quality
for q in (quality_chapter, q9):
    quality = q                                 # run_gsp() reads the global quality scores
    r = run_gsp(b70)
    m = r[r["advertiser"] == "Mossgrove"].iloc[0]
    print(f"Bid $0.70, quality {q[0]}: slot {m['slot']:.0f} at ${m['price']:.2f} per click")
quality = quality_chapter

# === doc: display inventory (Table 13.1)
inv = pd.DataFrame({
    "source": ["Open exchange", "Curated marketplace", "Private deal with a publisher"],
    "price_cpm": [1.80, 3.20, 6.50], "viewable": [0.45, 0.65, 0.80],
    "invalid": [0.15, 0.05, 0.02], "in_audience": [0.30, 0.45, 0.60]})
inv["cost_viewable_human"] = inv["price_cpm"] / (inv["viewable"] * (1 - inv["invalid"]))
inv["cost_effective"] = inv["cost_viewable_human"] / inv["in_audience"]
print(inv.round(2).to_string())   # the chapter shows inv.round(2)
# === end

# === doc: the 2-vs-2 test and its repeats (What Went Wrong box)
small = pd.read_csv("data/geo_small_test.csv")
geo = pd.read_csv("data/geo_full_test.csv")

def scaled_difference(d):
    t, c = d[d["treated"]], d[~d["treated"]]
    return (t["test"].sum() - c["test"].sum() * t["pre"].sum() / c["pre"].sum()) / t["extra"].sum()

print(f"The team's test (2 vs 2 markets): ${scaled_difference(small):.2f} of sales per $1")
# the same four markets, 4,000 new random assignments, true return $1.20
rng = np.random.default_rng(1314)
four = [4, 11, 22, 30]                         # their rows in the 40-market file
reps = []
for _ in range(4000):
    treated = np.isin(geo.index, rng.choice(four, 2, replace=False))
    extra = np.where(treated, geo["size"] * 0.06 * 6, 0.0)
    test = geo["size"] * 6 * geo["drift"] + 1.20 * extra + rng.normal(0, 0.03 * geo["size"] * 6)
    d = pd.DataFrame({"pre": geo["pre"], "test": test, "extra": extra, "treated": treated})
    reps.append(scaled_difference(d.iloc[four]))
reps = np.array(reps)
print(f"Across 4,000 repeats: middle 90% {np.quantile(reps, 0.05):.2f} to {np.quantile(reps, 0.95):.2f}; "
      f"share above break-even {100 * (reps > 1 / 0.35).mean():.1f}%")
# === end

# === doc: full geographic test and 2,000 repeats
geo = pd.read_csv("data/geo_full_test.csv")
gbr = smf.wls("test ~ pre + extra", data=geo, weights=1 / geo["pre"]).fit()
ci = gbr.conf_int().loc["extra"]
print(f"Full test (20 vs 20 matched markets): ${gbr.params['extra']:.2f} per $1, "
      f"95% interval {ci.iloc[0]:.2f} to {ci.iloc[1]:.2f}")

rng = np.random.default_rng(1313)
rep_full = []
for _ in range(2000):
    treated = np.zeros(len(geo), dtype=bool)
    for pair_id, pair in geo.groupby("pair"):
        treated[rng.choice(pair.index)] = True
    extra = np.where(treated, geo["size"] * 0.06 * 6, 0.0)   # 6 weeks at $60 per $1,000 of weekly sales
    test = geo["size"] * 6 * geo["drift"] + 1.20 * extra + rng.normal(0, 0.03 * geo["size"] * 6)
    d = pd.DataFrame({"pre": geo["pre"], "test": test, "extra": extra})
    rep_full.append(smf.wls("test ~ pre + extra", data=d, weights=1 / d["pre"]).fit().params["extra"])
rep_full = np.array(rep_full)
print(f"Across 2,000 repeats of the full design: middle 90% {np.quantile(rep_full, 0.05):.2f} to "
      f"{np.quantile(rep_full, 0.95):.2f}; share above break-even {100 * (rep_full > 1 / 0.35).mean():.1f}%")
# === end

rep_small = reps
print("check: repeats above break-even: 2-vs-2", int((rep_small > 1 / MARGIN).sum()), "of 4,000;",
      "full design", int((rep_full > 1 / MARGIN).sum()), "of 2,000")
TRUE_RETURN = 1.20
fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="white")
ax.hist(rep_full, bins=40, color="0.75", edgecolor="white")
ax.axvline(TRUE_RETURN, color="black", linestyle="-", linewidth=2)
ax.axvline(1 / MARGIN, color="black", linestyle="--", linewidth=2)
ax.set_xlabel("Estimated \\$ of sales per \\$1 of video spending")
ax.set_ylabel("Number of repeats")
ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
ax.text(TRUE_RETURN, ax.get_ylim()[1] * 0.97, " true $1.20", va="top", fontsize=12)
ax.text(1 / MARGIN, ax.get_ylim()[1] * 0.97, "break-even $2.86 ", va="top", ha="right", fontsize=12)
save_figure(fig, "fig13_7_geo")

# === doc: four visitors (Figure 13.8)
touch = pd.read_csv("data/touch_data.csv")
print(touch[touch["visitor"].isin([1, 5, 15, 16])])
# === end

print("check: visitors", len(touch), "orders", touch["ordered"].sum())

# === doc: attribution (Table 13.2)
ch = ["display", "social", "email", "generic_search", "branded_search"]
effect = pd.Series([0.012, 0.006, 0.004, 0.010, 0.0], index=ch)   # true orders per visitor reached
stage = {"display": 1, "social": 1, "email": 2, "generic_search": 3, "branded_search": 4}
buyers = touch.loc[touch["ordered"] == 1, ch].to_numpy()

def rule_credit(rule, rng):
    out = pd.Series(0.0, index=ch)
    for row in buyers:
        touched = [c for c, x in zip(ch, row) if x == 1]
        if not touched:
            continue
        u = rng.random(len(touched))                       # breaks ties in the order at random
        touched = [c for _, _, c in sorted(zip([stage[c] for c in touched], u, touched))]
        m = len(touched)
        wts = {"last": [0] * (m - 1) + [1], "first": [1] + [0] * (m - 1), "linear": [1 / m] * m,
               "position": [1] if m == 1 else [0.5, 0.5] if m == 2
               else [0.4] + [0.2 / (m - 2)] * (m - 2) + [0.4]}[rule]
        for c, wt in zip(touched, wts):
            out[c] += wt
    return out

rng = np.random.default_rng(1317)
rules = {r: rule_credit(r, rng) for r in ["last", "first", "linear", "position"]}

# Shapley value: v(S) = conversion rate of visitors exposed to exactly the channels in S
key = touch[ch].astype(str).agg("".join, axis=1)
rate = touch.groupby(key)["ordered"].mean()
def v(S):
    return rate.get("".join("1" if c in S else "0" for c in ch), np.nan)

shap = pd.Series(0.0, index=ch)
for k, cnt in key.value_counts().items():
    T = [c for c, bit in zip(ch, k) if bit == "1"]
    m = len(T)
    for j in T:
        others = [c for c in T if c != j]
        for s in range(m):
            for S in itertools.combinations(others, s):
                wgt = factorial(s) * factorial(m - s - 1) / factorial(m)
                a, b = v(set(S) | {j}), v(set(S))
                if not (np.isnan(a) or np.isnan(b)):
                    shap[j] += cnt * wgt * (a - b)

print(pd.DataFrame({"true_incremental": touch[ch].sum() * effect, **rules, "shapley": shap}).round().astype(int))
# === end

tab = pd.DataFrame({"true_incremental": touch[ch].sum() * effect, **rules, "shapley": shap}).round().astype(int)
print("check: column totals:", tab.sum().to_dict())
share = lambda x: (100 * x / x.sum()).round(1)
print(pd.DataFrame({"true": share(touch[ch].sum() * effect), "last_click": share(rules["last"]),
                    "shapley": share(shap)}))
stage_chapter = stage
stage = {"display": 1, "social": 1, "generic_search": 2, "branded_search": 3, "email": 4}   # email last
print("check: last click with email last:",
      rule_credit("last", np.random.default_rng(99)).round().astype(int).to_dict())
stage = stage_chapter

# === doc: the budget shift (What Went Wrong box)
per_visitor = rules["last"]["branded_search"] / touch["branded_search"].sum()
print(f"Last click: {per_visitor:.3f} orders per visitor reached by branded search; "
      f"moving $60,000 'gains' {60_000 / 0.90 * per_visitor:,.0f} orders")
lost = 60_000 / 0.30 * effect["display"]
print(f"Truth: the move loses {lost:,.0f} display orders, about ${60 * lost:,.0f} of sales")
# === end

# === doc: prices by medium with a default of zero
agency = pd.read_csv("data/media_plan_agency.csv")
conditions = [agency["medium"] == "Social feed",
              agency["medium"] == "Short video",
              agency["medium"] == "Podcast"]
agency["price_per_k"] = np.select(conditions, [1.00, 2.00, 1.50], default=0)
agency["cost"] = agency["exposures_k"] * agency["price_per_k"]
agency["running_total"] = agency["cost"].cumsum()
print(agency.groupby("medium").agg(days=("date", "size"), exposures_k=("exposures_k", "sum"),
                                   cost=("cost", "sum")))
print(f"Total cost: {agency['cost'].sum():,.0f}")
# === end

# === doc: prices in a table, joined
prices = pd.read_csv("data/media_prices.csv")
plan = pd.read_csv("data/media_plan_agency.csv")
joined = plan.merge(prices, on="medium", how="left")
joined["cost"] = joined["exposures_k"] * joined["price_per_k"]
print("Rows with no matching price:", joined["price_per_k"].isna().sum())
print("Total cost:", joined["cost"].sum())
print("Total cost, missing values not skipped:", joined["cost"].sum(skipna=False))
# === end

fixed = plan.assign(medium=plan["medium"].replace("Short Video", "Short video"))
fixed = fixed.merge(prices, on="medium", how="left")
print("Rows with no matching price after the fix:", fixed["price_per_k"].isna().sum())
print(f"Corrected plan total: {(fixed['exposures_k'] * fixed['price_per_k']).sum():,.0f}")


# ---- Same Analysis in R section: two Python versions an assistant might write ----

# === doc: two other Python versions (Table 13.3)
def fit_version(make_stock, intercept=True):
    fits = []
    for lam in LAMBDAS:
        x = make_stock(mossgrove["spend"].to_numpy(dtype=float), lam)
        if intercept:
            m = smf.ols("sales ~ adstock + holiday", data=mossgrove.assign(adstock=x)).fit()
        else:                                    # array interface, no constant added
            m = sm.OLS(mossgrove["sales"], np.column_stack([x, mossgrove["holiday"]])).fit()
        fits.append((m.ssr, lam, m.params.iloc[1] if intercept else m.params.iloc[0]))
    _, lam, b = min(fits)
    return pd.Series({"lambda": lam, "beta": b, "sales_per_dollar": b / (1 - lam),
                      "roi": 0.35 * b / (1 - lam) - 1})

ewm_stock = lambda spend, lam: pd.Series(spend).ewm(alpha=1 - lam).mean().to_numpy()
print(pd.DataFrame({"sm.OLS without add_constant()": fit_version(adstock, intercept=False),
                    "ad stock from ewm()": fit_version(ewm_stock)}).T.round(3))
# === end

# === doc: three ways to compute ad stock on a tiny case
s = np.array([100.0, 100.0, 0, 0])
print("loop:               ", adstock(s, 0.5))
print("ewm default:        ", pd.Series(s).ewm(alpha=0.5).mean().to_numpy().round(2))
print("ewm adjust=False:   ", pd.Series(s).ewm(alpha=0.5, adjust=False).mean().to_numpy())
# === end
