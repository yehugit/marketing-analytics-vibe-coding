# Chapter 13: long-run effects of advertising (section "Short-Run Bumps and Long-Run Shifts").
# Run from the chapter folder:  python3 python/ch13_longrun.py
# Blocks between "# === doc" and "# === end" are printed in the chapter, in order.
# Needs the imports of the chapter's first block plus adfuller and VAR (added to that block).
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.api import VAR
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 120, "display.max_columns", None)


def section(t):
    print("\n" + "#" * 8, t, "#" * 8)


section("Block lr1: the level regression")
# === doc lr1
mm = pd.read_csv("data/mossgrove_monthly.csv")       # seasonally adjusted, $ thousands a month
mm["log_sales"] = np.log(mm["sales"])
mm["log_ads"] = np.log(mm["ad_spend"])
level = smf.ols("log_sales ~ log_ads", data=mm).fit()
print(mm.iloc[[0, 59, 119]].round(2).to_string(index=False))
print(f"Elasticity of sales with respect to advertising: {level.params['log_ads']:.2f} "
      f"(standard error {level.bse['log_ads']:.2f}), R-squared {level.rsquared:.2f}")
# === end

section("Block lr2: growth rates")
# === doc lr2
mm["sales_growth"] = mm["log_sales"].diff()           # change in log = growth rate for the month
mm["ad_growth"] = mm["log_ads"].diff()
print(f"Correlation of the levels: {mm['log_sales'].corr(mm['log_ads']):.2f};"
      f" of the monthly growth rates: {mm['sales_growth'].corr(mm['ad_growth']):.2f}")
# === end

section("Block lr2b: unit root tests")
# === doc lr2b
for col in ["log_sales", "log_ads", "sales_growth", "ad_growth"]:
    p = adfuller(mm[col].dropna(), regression="ct" if col.startswith("log") else "c",
                 autolag="AIC")[1]
    print(f"{col:13s} unit root test p-value: {p:.3f}")
# === end

section("Block lr3: vector autoregression and Granger tests")
# === doc lr3
growth = mm[["ad_growth", "sales_growth"]].dropna()
var = VAR(growth).fit(maxlags=6, ic="bic")            # number of past months chosen by BIC
print("Months of past values used:", var.k_ar)
print(var.params.round(3))
for caused, causing in [("sales_growth", "ad_growth"), ("ad_growth", "sales_growth")]:
    p = var.test_causality(caused, [causing]).pvalue
    print(f"Does {causing} help predict {caused}? p-value {p:.4f}")
# === end

section("Block lr4: impulse response")
# === doc lr4
irf = var.irf(36)
cum = 10 * irf.cum_effects                             # responses to a 10% rise in ad spending
lo, hi = irf.cum_errband_mc(orth=False, repl=1000, signif=0.10, seed=1)
truth = pd.read_csv("data/longrun_truth.csv")
months = [0, 1, 2, 3, 6, 12, 24, 36]
print(pd.DataFrame({"months after": months,
                    "ads (%)": cum[months, 0, 0],
                    "sales (%)": cum[months, 1, 0],
                    "sales, 5th pct": 10 * lo[months, 1, 0],
                    "sales, 95th pct": 10 * hi[months, 1, 0],
                    "true sales (%)": truth.loc[months, "sales_pct"].values}).round(2).to_string(index=False))
# === end

section("Block lr5: what a sustained budget increase pays")
# === doc lr5
last = mm.iloc[-12:][["sales", "ad_spend"]].mean()      # average month of 2025, $ thousands
margin = 0.35
extra_ads = last["ad_spend"] * cum[36, 0, 0] / 100      # ads settle about 10% higher
for name, sales_pct in [("level regression", level.params["log_ads"] * cum[36, 0, 0]),
                        ("vector autoregression", cum[36, 1, 0])]:
    extra_sales = last["sales"] * sales_pct / 100
    print(f"{name:22s}: extra ads {extra_ads:5.1f}, extra sales {extra_sales:6.1f}, "
          f"profit after margin {margin * extra_sales - extra_ads:6.1f} ($ thousands a month)")
# === end

# ---- prose numbers ----
print("\n(prose) 90% band at 36:", round(10 * lo[36, 1, 0], 2), round(10 * hi[36, 1, 0], 2))
print("(prose) long-run elasticity est:", round(cum[36, 1, 0] / cum[36, 0, 0], 3),
      " true:", round(truth.sales_pct.iloc[-1] / truth.ads_pct.iloc[-1], 3))
print("(prose) ad/sales ratio range:", round((mm.ad_spend / mm.sales).min(), 3), round((mm.ad_spend / mm.sales).max(), 3))
print("(prose) sales growth over decade:", round(mm.sales.iloc[-1] / mm.sales.iloc[0], 2),
      " ads:", round(mm.ad_spend.iloc[-1] / mm.ad_spend.iloc[0], 2))
print("(prose) annualized sales growth:", round(100 * (np.exp(12 * mm.sales_growth.mean()) - 1), 1))
lr_true_profit = margin * last["sales"] * truth.sales_pct.iloc[-1] / 100 - last["ad_spend"] * truth.ads_pct.iloc[-1] / 100
print("(prose) true profit per month:", round(lr_true_profit, 1), "true extra ads", round(last['ad_spend'] * truth.ads_pct.iloc[-1] / 100, 1))

# ---- Figure 13.6 ----
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))   # sized for a 7x10 page
t = pd.PeriodIndex(mm["month"], freq="M").to_timestamp()
axes[0].plot(t, 100 * mm["sales"] / mm["sales"].iloc[0], color="#1f5f8b", label="Sales")
axes[0].plot(t, 100 * mm["ad_spend"] / mm["ad_spend"].iloc[0], color="#c0612b", ls="--", label="Ad spending")
axes[0].set_ylabel("Index, January 2016 = 100", fontsize=8.5); axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("Both series grow over the decade", fontsize=9)
axes[0].xaxis.set_major_locator(mdates.YearLocator(2)); axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
h = np.arange(37)
axes[1].fill_between(h, 10 * lo[:, 1, 0], 10 * hi[:, 1, 0], color="#1f5f8b", alpha=0.18, label="90% band")
axes[1].plot(h, cum[:, 1, 0], color="#1f5f8b", label="Estimated")
axes[1].plot(h, truth["sales_pct"], color="black", ls=":", label="True")
axes[1].axhline(level.params["log_ads"] * 10, color="#c0612b", ls="--", lw=1)
axes[1].text(36, level.params["log_ads"] * 10 - 0.6, "Level regression's answer", ha="right", fontsize=8, color="#c0612b")
axes[1].set_xlabel("Months after a 10% rise in ad spending", fontsize=8.5); axes[1].set_ylabel("Change in sales (%)", fontsize=8.5)
axes[1].set_title("Response of sales: a small, lasting step", fontsize=9)
axes[1].legend(frameon=False, loc="center right", fontsize=8)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig("figures/fig13_6_longrun_py.png", dpi=300, facecolor="white")
print("saved figure")
