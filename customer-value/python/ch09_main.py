# Chapter 9 (customer-value): main analysis in Python.
# Run from inside the customer-value folder:  python3 python/ch09_main.py
# Needs: pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib.
# The script is split into cells. A cell marked "show" is a code block shown
# in the chapter (in reading order, with the id of the doc block it replaces);
# a cell marked "hidden" computes other numbers quoted in the text, the
# figures, and the checks for exercises.
import os
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 120)
os.makedirs("figures", exist_ok=True)

# book figures: about 1600 px wide, large labels, white background, no title
plt.rcParams.update({"font.size": 15, "axes.labelsize": 17, "xtick.labelsize": 15,
                     "ytick.labelsize": 15, "legend.fontsize": 15,
                     "legend.title_fontsize": 16, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.spines.top": False,
                     "axes.spines.right": False})


def save_fig(fig, path):
    """Save at 1600 px wide on an opaque white background."""
    from PIL import Image
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").save(path)

# %% show: The time value of money, two present value functions
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1
from sklearn.metrics import roc_auc_score

def pv_end(cf, i):     # each amount at the end of its year
    t = np.arange(1, len(cf) + 1)
    return np.sum(np.asarray(cf) / (1 + i) ** t)

def pv_start(cf, i):   # each amount at the start of its year
    t = np.arange(len(cf))
    return np.sum(np.asarray(cf) / (1 + i) ** t)

# %% show: The time value of money, test
# test: three payments of $100 at 10 percent
cf = [100, 100, 100]
print(f"Three payments of $100 at 10%: end-of-year {pv_end(cf, 0.10):.2f}, "
      f"start-of-year {pv_start(cf, 0.10):.2f}")

# %% show: Valuing a customer with a retention rate
def margin(t):                     # $25 in the first year, $70 after that
    return np.where(t == 1, 25.0, 70.0)

def clv_from_survival(S, i=0.10):  # start-of-year receipts
    t = np.arange(1, len(S) + 1)
    return np.sum(margin(t) * np.asarray(S) / (1 + i) ** (t - 1))

def surv_const(r, n=60):           # survival curve at a constant retention rate
    return r ** np.arange(n)

# %% hidden: hand checks from the text
print(f"Check: one year -> {clv_from_survival([1]):.2f}; two years -> "
      f"{clv_from_survival([1, 1]):.2f}")
print(f"Closed form, m = 100, r = 0.80, i = 0.10: {100 * 1.10 / (1.10 - 0.80):.2f}")

# %% show: Sensitivity analysis
rows = [(r, i, clv_from_survival(surv_const(r), i))
        for r in [0.60, 0.70, 0.80, 0.90] for i in [0.05, 0.10, 0.15]]
grid = pd.DataFrame(rows, columns=["r", "i", "clv"])
print(grid.pivot(index="r", columns="i", values="clv").round(2))

# %% show: Table 9.1, the cohort table
my = pd.read_csv("data/club_member_years.csv")
tri = pd.crosstab(my.join_year, my.tenure).iloc[:, :4]   # members paying, by cohort and year
print(tri.where(tri > 0, "").to_string())               # blank: not yet observable

# %% show: The first answer (planted error)
my = pd.read_csv("data/club_member_years.csv")
active24 = set(my.loc[my.year == 2024, "member_id"])
active25 = set(my.loc[my.year == 2025, "member_id"])
renewed = len(active24 & active25)
naive_r = renewed / len(active24)
print(f"Members active in 2024: {len(active24)}; of them renewed for 2025: {renewed}")
print(f"Dashboard retention rate: {naive_r:.3f}")
print(f"Lifetime value of a new member at that rate: "
      f"${clv_from_survival(surv_const(naive_r)):.2f}")

# %% show: What Went Wrong box, the true value
S_true = 0.25 * surv_const(0.95) + 0.75 * surv_const(0.35)   # loyal and casual members
clv_true = clv_from_survival(S_true)
clv_naive = clv_from_survival(surv_const(naive_r))
print(f"True lifetime value of a new member: ${clv_true:.2f}; "
      f"the dashboard value is {100 * (clv_naive / clv_true - 1):.0f}% too high")

# %% hidden: Table 9.1, cohort table and right censoring
tri = pd.crosstab(my.join_year, my.tenure)
print(tri.iloc[:, :4])
print(my[my.member_id == 12805])
y1 = tri.loc[tri.index != 2025, 1].sum()
print(f"Retention, year 1 to 2: {tri[2].sum()} / {y1} = {tri[2].sum() / y1:.3f}")
print(f"Members: {my.member_id.nunique()}; member-years: {len(my)}")

# %% show: Retention by tenure
# the same member one tenure later, if they paid again
nxt = my[["member_id", "tenure"]].assign(tenure=my.tenure - 1, back=1)
by_tenure = (my[my.year <= 2024]
             .merge(nxt, on=["member_id", "tenure"], how="left")
             .groupby("tenure")
             .agg(members=("member_id", "size"), renewed=("back", "count"))
             .reset_index())
by_tenure["retention"] = (by_tenure.renewed / by_tenure.members).round(3)
print(by_tenure.to_string(index=False))

# %% show: Table 9.2, four retention assumptions
rt = by_tenure.renewed / by_tenure.members                # unrounded rates, tenures 1 to 9
tail = by_tenure.renewed[5:9].sum() / by_tenure.members[5:9].sum()   # tenures 6 to 9 pooled
S_tenure = np.r_[1.0, np.cumprod(np.r_[rt, np.full(60 - 10, tail)])]
print(f"Pooled rate for tenures 6 to 9: {tail:.3f}")
print(pd.Series({"Dashboard rate, constant": clv_naive,
                 "First-renewal rate, constant": clv_from_survival(surv_const(rt[0])),
                 "Retention by tenure": clv_from_survival(S_tenure),
                 "Truth": clv_true}).round(2).to_string())

# %% hidden: Table 9.2 and Figure 9.1
# survival curve from the tenure rates (tenures 6-9 pooled and held after
# tenure 9), the first-renewal rate held constant, and the truth
bt9 = by_tenure[by_tenure.tenure <= 9]
r_tail = bt9[bt9.tenure >= 6].renewed.sum() / bt9[bt9.tenure >= 6].members.sum()
r_by_t = np.r_[(bt9.renewed / bt9.members).values, np.full(60 - 10, r_tail)]
S_cohort = np.r_[1.0, np.cumprod(r_by_t)][:60]
clv_naive = clv_from_survival(surv_const(naive_r))
clv_cohort = clv_from_survival(S_cohort)
clv_first = clv_from_survival(surv_const(by_tenure.renewed[0] / by_tenure.members[0]))
S_true = 0.25 * surv_const(0.95) + 0.75 * surv_const(0.35)
clv_true = clv_from_survival(S_true)
print(f"Tail retention (tenures 6-9 pooled): {r_tail:.3f}")
print(pd.DataFrame({
    "retention assumption": ["Dashboard rate, constant", "First-renewal rate, constant",
                             "Retention by tenure", "Truth"],
    "clv": np.round([clv_naive, clv_first, clv_cohort, clv_true], 2)}).to_string(index=False))

true_t = [S_true[k] / S_true[k - 1] for k in range(1, 10)]
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(bt9.tenure, bt9.renewed / bt9.members, "o-", color="black", linewidth=2,
        markersize=8, label="Estimated")
ax.plot(range(1, 10), true_t, "--", color="black", linewidth=2, label="True")
ax.axhline(naive_r, linestyle=":", color="black", linewidth=2)
ax.text(7.5, naive_r + 0.02, "Dashboard rate", ha="center", fontsize=15)
ax.set_xticks(range(1, 10))
ax.set_xlabel("Membership year (tenure)")
ax.set_ylabel("Share who renew for the next year")
ax.legend(frameon=False, loc="lower right")
save_fig(fig, "figures/fig9_1_retention_by_tenure_py.png")

# %% show: How precise is the estimate?
horizon = 60
# each member's member-years and renewals at each tenure, 2024 and earlier
d = my[my.year <= 2024].merge(nxt, on=["member_id", "tenure"], how="left")
ids = my.member_id.unique()
M = pd.crosstab(d.member_id, d.tenure).reindex(ids, fill_value=0).to_numpy()
R = (pd.crosstab(d.member_id, d.tenure, values=d.back, aggfunc="sum")
     .fillna(0).reindex(ids, fill_value=0).to_numpy())
rng = np.random.default_rng(7072)          # same draws on every run
boot = []
for _ in range(500):
    # draw members with replacement; w counts how often each member is drawn
    w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
    m, r = w @ M, w @ R                    # member-years and renewals by tenure
    tail = r[5:9].sum() / m[5:9].sum()     # tenures 6 to 9 pooled, held after that
    S = np.r_[1.0, np.cumprod(np.r_[r[:9] / m[:9], np.full(horizon - 10, tail)])]
    boot.append(clv_from_survival(S))
print(f"Bootstrap lifetime value: mean {np.mean(boot):.2f}, "
      f"5th pct {np.percentile(boot, 5):.2f}, 95th pct {np.percentile(boot, 95):.2f}")

# %% show: Wrenfield's churn data, the leaky model (planted error)
# print each warning as one line, without the file it came from
warnings.showwarning = lambda msg, cat, *rest: print(f"{cat.__name__}: {msg}")

s24 = pd.read_csv("data/churn_2024.csv")
s25 = pd.read_csv("data/churn_2025.csv")
test = s25[s25.offer == 0]                 # next year's members, no offer

def report(label, p, y):
    cut = np.quantile(p, 0.9)              # the riskiest tenth
    lift = y[p >= cut].mean() / y.mean()
    print(f"{label:38s} AUC {roc_auc_score(y, p):.3f}   top-decile lift {lift:.2f}")

# every column in the file
f_leak = ("churned ~ I(tenure == 1) + I(tenure == 2) + I(np.maximum(tenure - 2, 0))"
          " + books_12m + months_since_purchase + autorenew + discount_join"
          " + service_contacts + logins_q4 + days_since_last_login")
m_leak = smf.logit(f_leak, data=s24).fit(disp=0)
report("Leaky model, 2024 training data", m_leak.predict(s24), s24.churned)
report("Leaky model, 2025 pull (Mar 2026)", m_leak.predict(test), test.churned)

# %% show: What Went Wrong box, login recency on the pull date
login = s24.groupby("churned").days_since_last_login.median()
print(f"Median days since the last login on the pull date: stayed {login[0]:.0f}, left {login[1]:.0f}")

# %% show: What Went Wrong box, the leaky model as deployed
# on Dec 31 the field holds the days since the last login as of Dec 31
deploy = test.assign(days_since_last_login=test.days_since_login_dec31)
report("Leaky model, as deployed on Dec 31", m_leak.predict(deploy), test.churned)

# %% hidden: numbers in the What Went Wrong box
p_leak = m_leak.predict(s24)
print("Leaky fit converged:", m_leak.mle_retvals["converged"],
      "; fitted probabilities exactly 0:", int((p_leak == 0).sum()),
      ", exactly 1:", int((p_leak == 1).sum()))
print("Median days since last login, 2024 pull: stayed",
      s24.days_since_last_login[s24.churned == 0].median(), " left",
      s24.days_since_last_login[s24.churned == 1].median())
print(f"Churn rate, 2024: {s24.churned.mean():.3f}; 2025 test: {test.churned.mean():.3f}")

# %% show: The repaired model
f_clean = ("churned ~ I(tenure == 1) + I(tenure == 2) + I(np.maximum(tenure - 2, 0))"
           " + books_12m + months_since_purchase + autorenew + discount_join"
           " + service_contacts + logins_q4")
m_clean = smf.logit(f_clean, data=s24).fit(disp=0)

# %% show: The repaired model, accuracy
# accuracy on the training year and on next year's members with no offer
report("Clean model, 2024 training data", m_clean.predict(s24), s24.churned)
report("Clean model, 2025 members", m_clean.predict(test), test.churned)

# %% show: Estimates against the truth
truth = pd.read_csv("data/churn_truth.csv").set_index("parameter")["value"]
cmp = pd.DataFrame({
    "term": ["intercept", "first renewal", "second renewal", "per year after 2",
             "per book", "per month since purchase", "auto-renew",
             "joined on discount", "per service contact", "per Q4 login"],
    "estimate": m_clean.params.round(3).values,
    "true": truth[["intercept", "tenure1", "tenure2", "tenure_trend", "books_12m",
                   "months_since", "autorenew", "discount_join",
                   "service_contact", "logins_q4"]].values})
print(cmp.to_string(index=False))

# %% show: From churn probabilities to lifetime value, value if renewed
s26 = pd.read_csv("data/churn_2026_decision.csv")      # members active at the end of 2026
member_margin, disc, years_ahead, credit = 70, 0.10, 40, 20

def value_if_renew(d, prob_fun):
    v = np.full(len(d), float(member_margin))
    S = np.ones(len(d))
    for k in range(1, years_ahead + 1):
        dk = d.assign(tenure=d.tenure + k)     # k years on, other fields as today
        S = S * (1 - prob_fun(dk))
        v = v + member_margin * S / (1 + disc) ** k
    return v

# %% show: True churn probabilities
def p_true(d):   # churn probability from the true coefficients in churn_truth.csv
    z = (truth["intercept"] + truth["tenure1"] * (d.tenure == 1)
         + truth["tenure2"] * (d.tenure == 2) + truth["tenure_trend"] * np.maximum(d.tenure - 2, 0)
         + truth["books_12m"] * d.books_12m + truth["months_since"] * d.months_since_purchase
         + truth["autorenew"] * d.autorenew + truth["discount_join"] * d.discount_join
         + truth["service_contact"] * d.service_contacts + truth["logins_q4"] * d.logins_q4)
    return (1 / (1 + np.exp(-z))).values

# %% hidden: true probabilities, calibration, honest login recency
print(f"AUC of the true probabilities, 2025 members: "
      f"{roc_auc_score(test.churned, p_true(test)):.3f}")
pt = m_clean.predict(test)
dec = pd.qcut(pt.rank(method="first"), 10, labels=False) + 1
print(pd.DataFrame({"predicted": pt, "actual": test.churned, "decile": dec})
      .groupby("decile").mean().round(3).T)
m_clean2 = smf.logit(f_clean + " + days_since_login_dec31", data=s24).fit(disp=0)
report("Clean + Dec 31 login recency, 2025", m_clean2.predict(test), test.churned)

# %% show: From churn probabilities to lifetime value, three ways
# each member's value today: renewal probability times value if renewed
tr26 = pd.read_csv("data/churn_2026_truth.csv")       # true churn probabilities

def p_model(d):
    return m_clean.predict(d).values

s26["p_risk"] = p_model(s26)
s26["v_hat"] = value_if_renew(s26, p_model)
s26["v_true"] = value_if_renew(s26, p_true)    # p_true: churn from the true coefficients
s26["clv_hat"] = (1 - s26.p_risk) * s26.v_hat
s26["clv_true"] = (1 - tr26.p0_true) * s26.v_true

# 1. one value at the average retention rate
r_bar = 1 - s26.p_risk.mean()
print(f"Mean predicted churn {1 - r_bar:.3f}; value at the average retention rate "
      f"${r_bar * member_margin / (1 - r_bar / (1 + disc)):.2f}")
# 2. each member at its own rate, held constant, then averaged
def clv_const(p):
    return (1 - p) * member_margin / (1 - (1 - p) / (1 + disc))
print(f"Average of member values, each at its own rate held constant: "
      f"${clv_const(s26.p_risk).mean():.2f}")
# 3. each member with rates that change with tenure
print(f"Average of member values, rates rising with tenure: "
      f"estimated ${s26.clv_hat.mean():.2f}, true ${s26.clv_true.mean():.2f}")
# share of value held by the fifth of members with the highest estimated value
top20 = s26.clv_hat >= s26.clv_hat.quantile(0.8)
print(f"Share of total value held by the top fifth of members: "
      f"{100 * s26.clv_true[top20].sum() / s26.clv_true.sum():.1f}%")

# %% show: The 2025 retention test
# share who left, by whether the member was offered the credit
ate = s25.groupby("offer").agg(n=("churned", "size"), churn=("churned", "mean"))
print(ate.round(3))

# %% show: What Went Wrong box, whom the risk rule picked
risk_top = s26.p_risk.rank(ascending=False, method="first") <= 2400
print(f"Disengaged members: {100 * (tr26.type[risk_top] == 'disengaged').mean():.0f}% "
      f"of the riskiest 2,400, {100 * (tr26.type == 'disengaged').mean():.0f}% of all members")

# %% show: Whom to save, uplift model
f_up = ("churned ~ (I(tenure == 1) + I(tenure == 2) + I(np.maximum(tenure - 2, 0))"
        " + books_12m + months_since_purchase + autorenew + discount_join"
        " + service_contacts + logins_q4) * offer")
m_up = smf.logit(f_up, data=s25).fit(disp=0)
s26["p0_hat"] = m_up.predict(s26.assign(offer=0)).values
s26["p1_hat"] = m_up.predict(s26.assign(offer=1)).values
s26["gain_hat"] = (s26.p0_hat - s26.p1_hat) * s26.v_hat - (1 - s26.p1_hat) * credit

# %% show: Whom to save, six targeting rules
# true gain of an offer for each member
def gain(p0, p1, v):
    return (p0 - p1) * v - (1 - p1) * credit
s26["gain_true"] = gain(tr26.p0_true, tr26.p1_true, s26.v_true)

budget = round(0.2 * len(s26))                     # 2,400 offers
def pick_top(score):
    return score.rank(ascending=False, method="first") <= budget
policies = {
    "Nobody": pd.Series(False, index=s26.index),
    "Everybody": pd.Series(True, index=s26.index),
    "Top 20% by churn risk": pick_top(s26.p_risk),
    "Top 20% by expected gain": pick_top(s26.gain_hat),
    "Everyone with expected gain > 0": s26.gain_hat > 0,
    "Best possible (true gain > 0)": s26.gain_true > 0}
# score each rule against the true probabilities with and without the offer
res = pd.DataFrame([
    {"policy": name, "offers": int(t.sum()),
     "true_profit": round(s26.gain_true[t].sum()),
     "saved": round((tr26.p0_true - tr26.p1_true)[t].sum()),
     "credits_paid": round((1 - tr26.p1_true)[t].sum() * credit)}
    for name, t in policies.items()])
print(res.to_string(index=False))

# %% hidden: who the risk rule picked
risk_pick = policies["Top 20% by churn risk"]
print("Disengaged share among the riskiest 2,400:",
      round((tr26.type[risk_pick] == "disengaged").mean(), 2),
      "; overall:", round((tr26.type == "disengaged").mean(), 2))

# %% show: Whom to save, results by member type
s26["type"] = tr26.type
s26["uplift_true"] = tr26.p0_true - tr26.p1_true
s26["uplift_hat"] = s26.p0_hat - s26.p1_hat
# averages by member type, true and estimated side by side
by_type = s26.groupby("type").agg(
    members=("type", "size"), risk=("p_risk", "mean"),
    uplift_true=("uplift_true", "mean"), uplift_hat=("uplift_hat", "mean"),
    gain_true=("gain_true", "mean"), gain_hat=("gain_hat", "mean"))
print(by_type.round(3))

# %% hidden: Figure 9.2, true profit of an offer against predicted churn risk
fig, ax = plt.subplots(figsize=(6.4, 4.4))
# light, middle and dark so the three groups stay apart in black and white
for tp, col in [("disengaged", "#f4a261"), ("other", "#8a8a8a"), ("price_sensitive", "#123b6d")]:
    g = s26[s26.type == tp]
    ax.scatter(g.p_risk, g.gain_true, s=6, alpha=0.35, color=col, label=tp.replace("_", " "))
ax.axhline(0, color="black", linewidth=1.2)
ax.set_xlabel("Predicted probability of not renewing")
ax.set_ylabel("True profit from the offer ($)")
leg = ax.legend(title="Member type", title_fontsize=13, frameon=False, markerscale=4,
                ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
for h in leg.legend_handles:
    h.set_alpha(1)
save_fig(fig, "figures/fig9_2_risk_vs_gain_py.png")

# %% show: Winning a rival's customers, projection
leave, join, m, i, years, n = 0.30, 0.15, 70, 0.10, 20, 1000

def project(N1, M1):           # N: members with Wrenfield, M: with the rival
    N, M = np.zeros(years), np.zeros(years)
    N[0], M[0] = N1, M1
    for t in range(1, years):
        N[t] = (1 - leave) * N[t - 1] + join * M[t - 1]
        M[t] = leave * N[t - 1] + (1 - join) * M[t - 1]
    return N

N_pay = project(n, 0)
N_none = project(join * n, (1 - join) * n)

# %% show: Winning a rival's customers, values and break-even
# value of each scenario: $70 a member-year, start-of-year receipts, 10 percent
v_pay = pv_start(m * N_pay, i)
v_none = pv_start(m * N_none, i)
break_even = (v_pay - v_none) / n          # per targeted member
print("Members with Wrenfield, years 1-3 if it pays:   ",
      ", ".join(f"{v:g}" for v in N_pay[:3].round(1)))
print("Members with Wrenfield, years 1-3 if it doesn't:",
      ", ".join(f"{v:g}" for v in N_none[:3].round(1)))
print(f"Long-run members either way: {n * join / (leave + join):.1f}")
print(f"Value of the group if it pays (before incentive): ${v_pay:.2f}")
print(f"Value if it does not pay: ${v_none:.2f}")
print(f"Break-even incentive per targeted member: ${break_even:.2f}")
print(f"Value per switcher, ignoring what happens without the offer: ${v_pay / n:.2f}")

# %% show: Who has left? (planted error)
tx = pd.read_csv("data/shop_transactions.csv", parse_dates=["date"])
tx["week"] = (tx.date - pd.Timestamp("2023-01-02")).dt.days / 7   # weeks from Jan 2, 2023
cal_end, hold_end = 78, 130
last = tx[tx.week < cal_end].groupby("customer_id").week.max()
lapsed = last < cal_end - 26               # no purchase in the last 26 weeks
print(f"Lapsed (no purchase in last 26 weeks): {lapsed.sum()} of {len(last)} "
      f"({100 * lapsed.mean():.1f}%)")

# %% show: What Went Wrong box, the lapsed customers
alive = pd.read_csv("data/shop_alive_at_cal_end.csv").set_index("customer_id").alive_at_cal_end
bought = tx[(tx.week >= cal_end) & (tx.week < hold_end)].groupby("customer_id").size()
lost = last.index[lapsed]                                    # the customers labeled lost
again = bought.reindex(lost, fill_value=0)
print(f"Labeled lost but still active: {100 * alive[lost].mean():.1f}%; bought again in the "
      f"next 52 weeks: {100 * (again > 0).mean():.1f}% ({(again > 0).sum()} customers)")
print(f"Their purchases in the next 52 weeks: {again.sum()} of {bought.sum()} "
      f"({100 * again.sum() / bought.sum():.1f}%)")

# %% show: Fitting the model
# each customer's calibration summary, in weeks from the first purchase
cal = (tx[tx.week < cal_end].groupby("customer_id").week
       .agg(first="min", last="max", n="size").reset_index())
cal["x"] = cal.n - 1                       # repeat purchases
cal["t_x"] = cal["last"] - cal["first"]    # first to last purchase
cal["T"] = cal_end - cal["first"]          # first purchase to the end of week 78

def bgnbd_ll(par, x, t_x, T):
    r, alpha, a, b = np.exp(par)           # search on the log scale
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = betaln(a, b + x) - betaln(a, b)
    A3 = -(r + x) * np.log(alpha + T)
    A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12))
                  - (r + x) * np.log(alpha + t_x), -np.inf)
    return np.sum(A1 + A2 + np.logaddexp(A3, A4))

data = (cal.x.values, cal.t_x.values, cal["T"].values)
fit = minimize(lambda p: -bgnbd_ll(p, *data), x0=[0, np.log(5), 0, 0],
               method="L-BFGS-B", bounds=[(-5, 6)] * 4)

# %% show: Fitting the model, estimates next to the truth
# parameters back from the log scale, next to the true values
est = pd.Series(np.exp(fit.x), index=["r", "alpha", "a", "b"])
true_par = pd.Series({"r": 0.80, "alpha": 8.0, "a": 0.90, "b": 4.0})
print(pd.DataFrame({"estimate": est, "truth": true_par}).T.to_string(float_format="%.3f"))

# %% hidden: fit details and the assistant's first version (raw parameters, no bounds)
print(f"Log-likelihood: {-fit.fun:.4f}; repeat purchases: {cal.x.sum()}; "
      f"b = {est.b:.5f}")
print(f"Purchase rate {est.r / est.alpha:.3f} a week; dropout {est.a / (est.a + est.b):.3f} per purchase")
def bgnbd_ll_raw(p, x, t_x, T):
    return bgnbd_ll(np.log(np.asarray(p, dtype=float)), x, t_x, T)
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    first = minimize(lambda p: -bgnbd_ll_raw(p, *data), x0=[1, 1, 1, 1])
print("First version (no bounds):", np.round(first.x, 1), "log-likelihood", -first.fun,
      "|", len(wlist), "warnings, e.g.", str(wlist[0].message) if wlist else "")

# %% show: Checking predictions on the holdout period
# probability a customer is still active at the end of the calibration period
def p_alive(p, x, t_x, T):
    r, alpha, a, b = p
    odds = (a / (b + x - 1)) * ((alpha + T) / (alpha + t_x)) ** (r + x)
    return np.where(x == 0, 1.0, 1 / (1 + odds))

# expected purchases in the next t weeks, given the customer's history
def cond_exp(p, t, x, t_x, T):
    r, alpha, a, b = p
    hyp = hyp2f1(r + x, b + x, a + b + x - 1, t / (alpha + T + t))
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp)
    den = 1 + (x > 0) * (a / (b + x - 1)) * ((alpha + T) / (alpha + t_x)) ** (r + x)
    return num / den

hold = tx[(tx.week >= cal_end) & (tx.week < hold_end)].groupby("customer_id").size()
cal["hold_purchases"] = cal.customer_id.map(hold).fillna(0).astype(int)
cal["p_alive"] = p_alive(est, cal.x, cal.t_x, cal["T"])
cal["pred_hold"] = cond_exp(est, hold_end - cal_end, cal.x, cal.t_x, cal["T"])

# predicted and actual holdout purchases by calibration frequency (7 or more grouped)
by_x = (cal.assign(x_group=cal.x.clip(upper=7)).groupby("x_group")
        .agg(customers=("x", "size"), predicted=("pred_hold", "mean"),
             actual=("hold_purchases", "mean")))
print(by_x.round(3))

# %% hidden: holdout total, Figure 9.3, the lapsed customers against the truth
print(f"Holdout purchases: predicted {cal.pred_hold.sum():.0f}, actual {cal.hold_purchases.sum()}")
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(by_x.index, by_x.actual, "o-", color="black", linewidth=2, markersize=8,
        label="Actual")
ax.plot(by_x.index, by_x.predicted, "--", color="black", linewidth=2, label="Predicted")
ax.set_xticks(range(8), [str(k) for k in range(7)] + ["7+"])
ax.set_xlabel("Repeat purchases in the 78-week calibration period")
ax.set_ylabel("Purchases per customer,\nnext 52 weeks")
ax.legend(frameon=False, loc="upper left")
save_fig(fig, "figures/fig9_3_holdout_py.png")

alive = pd.read_csv("data/shop_alive_at_cal_end.csv")
cal = cal.merge(alive, on="customer_id", how="left")
cal["lapsed"] = cal["last"] < cal_end - 26
lap = cal[cal.lapsed]
print(f"Of the lapsed: still active (truth) {100 * lap.alive_at_cal_end.mean():.1f}%; "
      f"bought again in holdout {100 * (lap.hold_purchases > 0).mean():.1f}% "
      f"({(lap.hold_purchases > 0).sum()} customers)")
print(f"Holdout purchases by lapsed customers: {lap.hold_purchases.sum()} of "
      f"{cal.hold_purchases.sum()} ({100 * lap.hold_purchases.sum() / cal.hold_purchases.sum():.1f}%)")
print(f"Lapsed customers: mean P(alive) {lap.p_alive.mean():.2f}; predicted holdout "
      f"purchases {lap.pred_hold.sum():.0f}, actual {lap.hold_purchases.sum()}")

# %% show: Who is still active?
# four repeat purchases: shortest and longest time from first to last purchase
ex = cal[cal.x == 4].sort_values("t_x", kind="stable").iloc[[0, -1]]
print(ex[["customer_id", "x", "t_x", "T", "p_alive", "pred_hold", "hold_purchases"]]
      .round({"t_x": 1, "T": 1, "p_alive": 4, "pred_hold": 4}).to_string(index=False))

# %% hidden: base value, exercise checks, translation table
# What is the customer base worth? three-year value at $12 a purchase
cum = np.column_stack([cond_exp(est, t, cal.x, cal.t_x, cal["T"]) for t in (52, 104, 156)])
yearly = np.column_stack([cum[:, 0], cum[:, 1] - cum[:, 0], cum[:, 2] - cum[:, 1]])
value = yearly @ (12 / 1.10 ** np.arange(1, 4))
print(f"Three-year value of the customer base: ${value.sum():.2f}; of which lapsed "
      f"customers: ${value[cal.lapsed].sum():.2f} ({100 * value[cal.lapsed].sum() / value.sum():.1f}%)")

# Exercise checks (planted errors): year 1 discounted too; 2025 left in the rates
t60 = np.arange(1, 61)
print(f"Exercise: discounting year 1 as well -> ${np.sum(margin(t60) * S_cohort / 1.10 ** t60):.2f}")
bt25 = (my[my.year <= 2025].merge(nxt, on=["member_id", "tenure"], how="left")
        .groupby("tenure").agg(members=("member_id", "size"), renewed=("back", "count"))).loc[1:9]
tail25 = bt25.loc[6:9, "renewed"].sum() / bt25.loc[6:9, "members"].sum()
S25 = np.r_[1.0, np.cumprod(np.r_[(bt25.renewed / bt25.members).values,
                                  np.full(50, tail25)])][:60]
print(f"Exercise: retention with 2025 left in -> ${clv_from_survival(S25):.2f}")

# Same Analysis in R: the Python side of Table 9.3
m400 = smf.logit(f_clean, data=s24.iloc[:400]).fit(disp=0)
print(f"First-renewal coefficient: all members {m_clean.params.iloc[1]:.3f}, "
      f"first 400 members {m400.params.iloc[1]:.3f}")
print("Churn coefficients, full precision:", m_clean.params.values.tolist())
# library defaults (numpy_financial, lifetimes, scikit-learn) are in
# ch07_translation.py and churn_translation.py

# %% show: Same Analysis in R, the Python side of Table 9.3
import numpy_financial as npf
import statsmodels.api as sm
from lifetimes import BetaGeoFitter
from lifetimes.utils import summary_data_from_transaction_data
from sklearn.linear_model import LogisticRegression

# club value: the chapter's sum, and npf.npv with the spreadsheet adjustment
cash = margin(np.arange(1, 61)) * S_tenure
print(f"Club value: chapter ${clv_from_survival(S_tenure):.2f}, "
      f"npf.npv times 1.10 ${npf.npv(0.10, cash) * 1.10:.2f}")
# BG/NBD: lifetimes builds its own weekly summary of the first 78 weeks
summ = summary_data_from_transaction_data(tx[tx.week < cal_end], "customer_id", "date",
                                          freq="W", observation_period_end="2024-06-30")
bgf = BetaGeoFitter().fit(summ.frequency, summ.recency, summ["T"])
lt_pred = bgf.conditional_expected_number_of_purchases_up_to_time(
    52, summ.frequency, summ.recency, summ["T"])
print("Repeat purchases: chapter", cal.x.sum(), " lifetimes", int(summ.frequency.sum()))
print("lifetimes r, alpha, a, b:", bgf.params_.round(3).tolist())
print(f"Holdout purchases predicted: chapter {cal.pred_hold.sum():.0f}, lifetimes {lt_pred.sum():.0f}")

# churn model: statsmodels against scikit-learn's default settings
def features(d):   # the repaired model's terms as columns
    return pd.DataFrame({
        "first_renewal": (d.tenure == 1).astype(int), "second_renewal": (d.tenure == 2).astype(int),
        "years_after_2": np.maximum(d.tenure - 2, 0), "books_12m": d.books_12m,
        "months_since": d.months_since_purchase, "autorenew": d.autorenew,
        "discount_join": d.discount_join, "service_contacts": d.service_contacts,
        "logins_q4": d.logins_q4})

X, y, Xt, yt = features(s24), s24.churned, features(test), test.churned
for n in [len(X), 400]:
    b_sm = sm.Logit(y.iloc[:n], sm.add_constant(X.iloc[:n])).fit(disp=0).params["first_renewal"]
    b_sk = LogisticRegression().fit(X.iloc[:n], y.iloc[:n]).coef_[0][0]
    print(f"First-renewal coefficient, {n} members: statsmodels {b_sm:.3f}, "
          f"scikit-learn default {b_sk:.3f}")

# %% show: Same Analysis in R, scikit-learn fits
sk_default = LogisticRegression().fit(X, y)
sk_none = LogisticRegression(C=np.inf, max_iter=2000).fit(X, y)

# %% show: Same Analysis in R, accuracy of each fit
sm_fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0)    # the fit that matches R
# accuracy of each fit on the 2025 members with no offer
for nm, m in [("statsmodels", None), ("sklearn_default", sk_default), ("sklearn_no_penalty", sk_none)]:
    p = sm_fit.predict(sm.add_constant(Xt)) if m is None else m.predict_proba(Xt)[:, 1]
    cut = np.quantile(p, 0.9)
    print(f"{nm:20s} AUC {roc_auc_score(yt, p):.3f}  top-decile lift {yt[p >= cut].mean() / yt.mean():.2f}")
# the slip: column 0 is the probability of staying, not of leaving
p_wrong = sk_none.predict_proba(Xt)[:, 0]
print(f"column 0 by mistake    AUC {roc_auc_score(yt, p_wrong):.3f}")
