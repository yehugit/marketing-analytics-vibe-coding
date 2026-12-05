# Chapter 7: the same analyses in Python.
# Run from inside the ch07 folder:  python3 ch07_translation.py
# Needs: pandas, numpy, scipy, numpy-financial, lifetimes
import warnings
import numpy as np
import pandas as pd
import numpy_financial as npf
from lifetimes import BetaGeoFitter
from lifetimes.utils import summary_data_from_transaction_data

warnings.filterwarnings("ignore")

# ---- 1. Book club CLV from the retention-by-tenure curve ----
my = pd.read_csv("data/club_member_years.csv")
nxt = my[["member_id", "tenure"]].assign(tenure=lambda d: d.tenure - 1, back=1)
bt = (my[my.year <= 2024].merge(nxt, on=["member_id", "tenure"], how="left")
      .groupby("tenure").agg(members=("member_id", "size"),
                             renewed=("back", "count")))
rate = (bt.renewed / bt.members)
tail = bt.loc[6:9, "renewed"].sum() / bt.loc[6:9, "members"].sum()
horizon = 60
r_by_t = list(rate.loc[1:9]) + [tail] * (horizon - 1 - 9)
S = np.concatenate([[1.0], np.cumprod(r_by_t)])[:horizon]
t = np.arange(1, horizon + 1)
margin = np.where(t == 1, 25.0, 70.0)
cash = margin * S              # expected margin in membership year t

# R's convention: receipts at the start of each year, year 1 undiscounted
clv_direct = np.sum(cash / 1.10 ** (t - 1))
# numpy_financial.npv already treats the first amount as time zero
clv_npf = npf.npv(0.10, cash)
# a translation written with the spreadsheet rule in mind adds (1 + i) again
clv_npf_adjusted = npf.npv(0.10, cash) * 1.10
print(f"Club CLV, direct sum:            {clv_direct:.2f}")
print(f"Club CLV, npf.npv:               {clv_npf:.2f}")
print(f"Club CLV, npf.npv times 1.10:    {clv_npf_adjusted:.2f}")

# ---- 2. BG/NBD on the R calibration summary ----
cal = pd.read_csv("data/shop_calibration_summary.csv")
bgf = BetaGeoFitter(penalizer_coef=0.0)
# note: cal.T would be the transpose of the table in pandas, not column T
bgf.fit(cal.x, cal.t_x, cal["T"])
p1 = bgf.params_
print("lifetimes on R summary:", {k: round(v, 3) for k, v in p1.items()})
pred1 = bgf.conditional_expected_number_of_purchases_up_to_time(52, cal.x, cal.t_x, cal["T"])
print(f"Holdout predicted (R summary): {pred1.sum():.0f}; actual {cal.hold_purchases.sum()}")

# ---- 3. BG/NBD with lifetimes' own summary function ----
tx = pd.read_csv("data/shop_transactions.csv", parse_dates=["date"])
start = pd.Timestamp("2023-01-02")
cal_end_date = start + pd.Timedelta(weeks=78)
txc = tx[tx.date < cal_end_date]
summ = summary_data_from_transaction_data(
    txc, "customer_id", "date", freq="W",
    observation_period_end=cal_end_date - pd.Timedelta(days=1))
print(f"Repeat purchases counted: R {cal.x.sum()}, lifetimes {int(summ.frequency.sum())}")
bgf2 = BetaGeoFitter(penalizer_coef=0.0)
bgf2.fit(summ.frequency, summ.recency, summ["T"])
p2 = bgf2.params_
print("lifetimes on its own summary:", {k: round(v, 3) for k, v in p2.items()})
pred2 = bgf2.conditional_expected_number_of_purchases_up_to_time(
    52, summ.frequency, summ.recency, summ["T"])
print(f"Holdout predicted (lifetimes summary): {pred2.sum():.0f}")

# ---- 4. Same summary at daily resolution ----
summ_d = summary_data_from_transaction_data(
    txc, "customer_id", "date", freq="D",
    observation_period_end=cal_end_date - pd.Timedelta(days=1))
print(f"Repeat purchases counted with freq='D': {int(summ_d.frequency.sum())}")

out = pd.DataFrame({
    "quantity": ["club_clv_direct", "club_clv_npf", "club_clv_npf_x1.10",
                 "r_Rsummary", "alpha_Rsummary", "a_Rsummary", "b_Rsummary",
                 "holdout_pred_Rsummary",
                 "r_weekly", "alpha_weekly", "a_weekly", "b_weekly",
                 "holdout_pred_weekly", "repeat_purchases_weekly",
                 "repeat_purchases_daily"],
    "value": [clv_direct, clv_npf, clv_npf_adjusted,
              p1["r"], p1["alpha"], p1["a"], p1["b"], pred1.sum(),
              p2["r"], p2["alpha"], p2["a"], p2["b"], pred2.sum(),
              summ.frequency.sum(), summ_d.frequency.sum()]})
out.to_csv("data/python_results.csv", index=False)
