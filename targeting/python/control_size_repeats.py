# control_size_repeats.py -- how much of the achievable incremental profit does the
# uplift model recover when the test holds out 20 percent versus 50 percent of
# customers? Redraws the October test mailing 40 times (same customers, same
# purchase histories), refits the propensity and uplift models each time, and
# scores each targeting rule against the true incremental response.
# Run from the chapter folder: python3 python/control_size_repeats.py
# The true values come from data/truth_customers_reader.csv.
# Writes data/control_size_repeats.csv. Plain ASCII.
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

orders = pd.read_csv("data/orders.csv", parse_dates=["order_date"])
lines = pd.read_csv("data/order_lines.csv")
products = pd.read_csv("data/products.csv")
truth = pd.read_csv("data/truth_customers_reader.csv")
analysis_date = pd.Timestamp("2025-09-30")
n_reps = int(os.environ.get("N_REPS", "40"))

cat_share = (lines.merge(products[["product_id", "category"]], on="product_id")
             .merge(orders[["order_id", "customer_id"]], on="order_id")
             .assign(pasta=lambda d: d["category"] == "Pasta and Sauces",
                     cookware=lambda d: d["category"] == "Cookware")
             .groupby("customer_id")
             .agg(share_pasta=("pasta", "mean"), share_cookware=("cookware", "mean"))
             .reset_index())
base = (orders.groupby("customer_id")
        .agg(last_order=("order_date", "max"), first_order=("order_date", "min"),
             n_orders=("order_id", "size"), spend=("order_total", "sum"))
        .reset_index())
base["recency_days"] = (analysis_date - base["last_order"]).dt.days
base["tenure_years"] = (analysis_date - base["first_order"]).dt.days / 365.25
base["orders_per_year"] = base["n_orders"] / base["tenure_years"]
base["avg_order"] = base["spend"] / base["n_orders"]
base["lrec"] = np.log1p(base["recency_days"])
base["lfreq"] = np.log(base["orders_per_year"])
base = (base.merge(cat_share, on="customer_id", how="left")
        .merge(truth[["customer_id", "p_base", "p_lift"]], on="customer_id")
        .sort_values("customer_id").reset_index(drop=True))

propensity = ("ordered ~ recency_days + tenure_years + orders_per_year + n_orders"
              " + avg_order + share_pasta + share_cookware")
interaction = "ordered ~ (lrec + lfreq + I(lrec**2)) * mailed"
PROFIT, COST = 18, 1


def value(sel, d):
    # true incremental profit of mailing the selected customers
    return d.loc[sel, "p_lift"].sum() * PROFIT - sel.sum() * COST


def top30(score):
    return np.asarray(pd.Series(score).rank(method="first", ascending=False) <= 0.3 * len(score))


def score_rules(d):
    # d holds mailed, ordered, and half ("build" or "eval") for one redrawn test
    b = d[d["half"] == "build"]
    logit = smf.logit(propensity, data=b[b["mailed"] == 1]).fit(disp=0)
    m_int = smf.logit(interaction, data=b).fit(disp=0)
    up = np.asarray(m_int.predict(d.assign(mailed=1)) - m_int.predict(d.assign(mailed=0)))
    prop = np.asarray(logit.predict(d))
    return {"top30_propensity": value(top30(prop), d),
            "top30_interaction": value(top30(up), d),
            "interaction_above": value(up > COST / PROFIT, d)}


def redraw(seed, hold_share):
    # a new random mailing, new orders from the true probabilities, a new build/eval split
    rng = np.random.default_rng(seed)
    d = base.copy()
    d["mailed"] = rng.binomial(1, 1 - hold_share, len(d))
    d["ordered"] = rng.binomial(1, np.minimum(d["p_base"] + d["mailed"] * d["p_lift"], 0.95))
    d["half"] = "eval"
    for g in (0, 1):                     # half of each group builds the models
        idx = d.index[d["mailed"] == g]
        d.loc[rng.permutation(idx)[: len(idx) // 2], "half"] = "build"
    return d


if __name__ == "__main__":
    rows = [dict(hold_share=h, mail_seed=k, **score_rules(redraw(k, h)))
            for h in (0.2, 0.5) for k in range(1, n_reps + 1)]
    res = pd.DataFrame(rows)
    res.to_csv("data/control_size_repeats.csv", index=False)
    print("True best rule earns", round(value(base["p_lift"] > COST / PROFIT, base)))
    for h in (0.2, 0.5):
        r = res[res["hold_share"] == h]
        cols = ["top30_propensity", "top30_interaction", "interaction_above"]
        print(f"\nHeld out: {h * 100:.0f} percent, {len(r)} redrawn tests")
        print(r[cols].agg(["mean", "median", "std",
                           lambda x: x.quantile(0.1), lambda x: x.quantile(0.9)])
              .set_axis(["mean", "median", "sd", "p10", "p90"]).round(0))
        print("Share of tests where the uplift model's top 30 percent beats the propensity"
              " top 30 percent:", round((r["top30_interaction"] > r["top30_propensity"]).mean(), 2))
