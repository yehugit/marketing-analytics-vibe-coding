# Chapter 21: Marketing Mix Modeling: Putting It All Together -- main analysis in Python.
# Run from the chapter folder:  python3 python/ch21_main.py   (about 10 minutes)
# Larchmont Roasters is fictional; all data are simulated.
# Each "BLOCK" below is a code block shown in the chapter, in reading order;
# run one after another they reproduce every printed output in the chapter.
# The true curves (data/truth_params.csv) are reader data: the chapter prints the truth
# it compares each model against. In real work they are never known.

# ===== BLOCK 1: first rows of the file =====================================
import numpy as np
import pandas as pd
from scipy.optimize import minimize

d = pd.read_csv("data/larchmont_weekly.csv")
print(d.head(4).to_string(index=False))

# ===== BLOCK 2: the curves and the model ===================================
channels = ["tv", "search", "social", "display"]

def adstock(x, lam):                     # this week's spending plus a share of last week's stock
    stock = np.zeros(len(x)); stock[0] = x[0]
    for t in range(1, len(x)):
        stock[t] = x[t] + lam * stock[t - 1]
    return stock

def hill(x, K):                          # saturation: half the maximum at spending K
    return x / (x + K)

def components(p, a, season=True):
    # p: intercept, sine, cosine, holiday, price, TV carryover (logit scale),
    #    then log b and log K for each channel
    lam = 1 / (1 + np.exp(-p[5])); b = np.exp(p[6::2]); K = np.exp(p[7::2])
    woy = (a["week"] - 1) % 52 + 1
    seas = 0
    if season:                           # smooth yearly cycle
        seas = p[1] * np.sin(2 * np.pi * woy / 52) + p[2] * np.cos(2 * np.pi * woy / 52)
    base = p[0] + seas + p[3] * a["holiday"] + p[4] * a["price"]
    x = [adstock(a["tv"], lam), a["search"], a["social"], a["display"]]
    return base, [b[k] * hill(x[k], K[k]) for k in range(4)]

# ===== BLOCK 3: fit without season terms ===================================
a = {c: d[c].to_numpy() for c in d.columns}       # the same data as plain arrays (faster)

def sse(p, a, season=True):
    base, ch = components(p, a, season)
    return np.sum((a["sales"] - base - sum(ch)) ** 2)

def mmm_bounds(a):                       # each K between 1/4 and 4 times average spending
    m = [adstock(a["tv"], 0.6).mean()] + [a[c].mean() for c in channels[1:]]
    return [(None, None)] * 5 + [(np.log(0.01 / 0.99), np.log(0.95 / 0.05))] + \
        [bk for mk in m for bk in [(0, np.log(3000)), (np.log(0.25 * mk), np.log(4 * mk))]]

def fit_mmm(a, season=True, penalty=lambda p: 0, sigma=35, starts=5, seed=1):
    p0 = np.r_[a["sales"].mean(), 0, 0, 100, -50, 0, np.log([300, 150, 100, 60, 150, 80, 100, 80])]
    rng = np.random.default_rng(seed); best = None
    for s in range(starts):              # several starting points; keep the best
        start = p0 + np.r_[np.zeros(5), rng.normal(0, 0.5, 9)] * (s > 0)
        f = minimize(lambda p: sse(p, a, season) / (2 * sigma ** 2) + penalty(p), start,
                     method="L-BFGS-B", bounds=mmm_bounds(a), options={"maxiter": 5000})
        if best is None or f.fun < best.fun:
            best = f
    return best

def summarize_fit(p, a, season=True):
    _, ch = components(p, a, season)
    out = pd.DataFrame({"channel": channels, "contribution": [c.sum() for c in ch],
                        "spend": [a[c].sum() for c in channels]})
    out["per_dollar"] = out["contribution"] / out["spend"]
    return out

def show_fit(p, season=True):
    r2 = 1 - sse(p, a, season) / np.sum((a["sales"] - a["sales"].mean()) ** 2)
    print(f"R-squared {r2:.3f}")
    print(summarize_fit(p, a, season).round({"contribution": 0, "spend": 1, "per_dollar": 2})
          .astype({"contribution": int}).to_string(index=False))

f_noseason = fit_mmm(a, season=False)
print("Model without season terms,", end=" ")
show_fit(f_noseason.x, season=False)

# ===== BLOCK 3b (What Went Wrong box): the true curves and the $30,000 move ==
# The true curves (known here, never in practice) and weekly sales from a steady weekly spend x
tp = pd.read_csv("data/truth_params.csv")
tp = dict(zip(tp["param"], tp["value"]))
p_true = np.r_[np.zeros(5), np.log(tp["lam_tv"] / (1 - tp["lam_tv"])),
               np.log([tp[f"{s}_{c}"] for c in channels for s in ["b", "K"]])]
def weekly_hill(x, p):                   # TV adstock settles at x / (1 - carryover)
    lam = 1 / (1 + np.exp(-p[5])); b = np.exp(p[6::2]); K = np.exp(p[7::2])
    return b * hill(x / np.r_[1 - lam, 1, 1, 1], K)
_, ch_true = components(p_true, a)
print("True sales per dollar: " + ", ".join(f"{k} {c.sum() / a[k].sum():.2f}" for c, k in zip(ch_true, channels)))

avg = d[channels].mean().to_numpy()
move = avg + np.array([0, 30, 0, -30])            # $30,000 a week from display to search
for name, p in [("model without season terms", f_noseason.x), ("true curves", p_true)]:
    gain = weekly_hill(move, p).sum() - weekly_hill(avg, p).sum()
    print(f"Extra sales a year, {name}: {52 * gain:.0f} ($ thousands)")

# ===== BLOCK 4: fit with season terms ======================================
f_full = fit_mmm(a, season=True)
print("Model with season terms,", end=" ")
show_fit(f_full.x)
p = f_full.x
print(f"TV carryover {1 / (1 + np.exp(-p[5])):.2f}; price effect {p[4]:.1f} per dollar; "
      f"holiday {p[3]:.0f}")

# ===== BLOCK 5: residual bootstrap =========================================
rng = np.random.default_rng(2123)
p_full = f_full.x
base, ch = components(p_full, a)
fitted = base + sum(ch)
res = a["sales"] - fitted                         # residuals of the season model
boot = []
for i in range(100):
    ab = dict(a, sales=fitted + rng.choice(res, size=len(res), replace=True))
    f = minimize(lambda p: sse(p, ab) / (2 * 35 ** 2), p_full, method="L-BFGS-B",
                 bounds=mmm_bounds(a))
    boot.append(summarize_fit(f.x, ab)["per_dollar"].to_numpy())
boot = pd.DataFrame(boot, columns=channels)
spend = d[["social", "display"]].sum()
boot["social_plus_display"] = (boot["social"] * spend["social"] +
                              boot["display"] * spend["display"]) / spend.sum()
print("Sales per dollar across 100 bootstrap refits (5th, 50th, 95th percentiles)")
pct = {0.05: "5%", 0.5: "50%", 0.95: "95%"}
print(boot.quantile([0.05, 0.5, 0.95]).T.round(2).rename(columns=pct))
print("Correlation of social and display estimates across refits:",
      round(boot["social"].corr(boot["display"]), 2))

# ===== BLOCK 5b (What Went Wrong box): true weekly sales of display and social
w_true = weekly_hill(avg, p_true)
print(f"True weekly sales at average spending: display {w_true[3]:.1f}, social {w_true[2]:.1f} ($ thousands)")

# ===== BLOCK 6: experiment priors and the posterior mode ===================
geo = pd.read_csv("data/geo_experiments.csv")
sigma = np.sqrt(sse(f_full.x, a) / (len(d) - 14))  # residual spread of the season model

def geo_term(p):                         # minus the log prior
    lam = 1 / (1 + np.exp(-p[5])); b = np.exp(p[6::2]); K = np.exp(p[7::2])
    s_hat = b[1] * hill(geo["avg_weekly_spend"][0], K[1])   # search at its average spending
    o_hat = b[2] * hill(geo["avg_weekly_spend"][1], K[2])   # social at its average spending
    return (0.5 * ((s_hat - geo["estimate"][0]) / geo["std_error"][0]) ** 2 +
            0.5 * ((o_hat - geo["estimate"][1]) / geo["std_error"][1]) ** 2 +
            0.5 * ((lam - 0.5) / 0.2) ** 2)

p_bayes = fit_mmm(a, penalty=geo_term, sigma=sigma).x  # the posterior mode

# ===== BLOCK 7: Metropolis sampling ========================================
obj = lambda p: sse(p, a) / (2 * sigma ** 2) + geo_term(p)   # minus the log posterior

def num_hessian(f, p, h=1e-3):           # curvature of f at p, by finite differences
    n = len(p); H = np.zeros((n, n)); E = np.eye(n) * h
    for i in range(n):
        for j in range(n):
            H[i, j] = (f(p + E[i] + E[j]) - f(p + E[i] - E[j])
                       - f(p - E[i] + E[j]) + f(p - E[i] - E[j])) / (4 * h * h)
    return H

H = num_hessian(obj, p_bayes)
w, U = np.linalg.eigh((H + H.T) / 2)
V = U @ np.diag(1 / np.maximum(w, 1e-2)) @ U.T
L = np.linalg.cholesky(0.01 * V)                   # size and shape of each step
lower = np.array([-np.inf if b[0] is None else b[0] for b in mmm_bounds(a)])
upper = np.array([np.inf if b[1] is None else b[1] for b in mmm_bounds(a)])
rng = np.random.default_rng(2124)
n_iter = 200000
cur = p_bayes.copy(); cur_val = obj(cur)
keep = np.empty((n_iter, len(cur))); acc = 0
for it in range(n_iter):
    prop = cur + L @ rng.standard_normal(len(cur))
    if np.all((prop >= lower) & (prop <= upper)):  # proposals outside the bounds are rejected
        pv = obj(prop)
        if np.log(rng.uniform()) < cur_val - pv:
            cur, cur_val = prop, pv; acc += 1
    keep[it] = cur
draws = keep[n_iter // 3::50]                     # drop the first third, keep every 50th
pd_draws = pd.DataFrame([summarize_fit(q, a)["per_dollar"] for q in draws])
pd_draws.columns = channels
pd_draws["social_plus_display"] = (pd_draws["social"] * spend["social"] +
                                  pd_draws["display"] * spend["display"]) / spend.sum()
print("Posterior 90% intervals, sales per dollar (5th, 50th, 95th percentiles)")
print(pd_draws.quantile([0.05, 0.5, 0.95]).T.round(2).rename(columns=pct))

# ===== BLOCK 8: square-root curves and marginal returns ====================
# Square-root response curves with the same season, holiday, and price terms
def sales_sqrt(p, a):
    woy = (a["week"] - 1) % 52 + 1
    base = p[0] + p[1] * np.sin(2 * np.pi * woy / 52) + p[2] * np.cos(2 * np.pi * woy / 52) + \
        p[3] * a["holiday"] + p[4] * a["price"]
    x = [adstock(a["tv"], 1 / (1 + np.exp(-p[5]))), a["search"], a["social"], a["display"]]
    return base + sum(p[6 + k] * np.sqrt(x[k]) for k in range(4))
fit_sqrt = minimize(lambda p: np.sum((a["sales"] - sales_sqrt(p, a)) ** 2),
                    np.r_[a["sales"].mean(), 0, 0, 100, -50, 0, 10, 10, 10, 10], method="BFGS",
                    options={"maxiter": 5000})
p_sqrt = fit_sqrt.x
sst = np.sum((a["sales"] - a["sales"].mean()) ** 2)
print(f"R-squared: square-root model {1 - fit_sqrt.fun / sst:.3f}, "
      f"calibrated model {1 - sse(p_bayes, a) / sst:.3f}")

# Weekly sales from a steady weekly spend x under the square-root curves
def weekly_sqrt(x):
    lam = 1 / (1 + np.exp(-p_sqrt[5]))
    return p_sqrt[6:10] * np.sqrt(np.maximum(x, 0) / np.r_[1 - lam, 1, 1, 1])

# Extra weekly sales from one more dollar in each channel at spending x (today's average by default)
def marginal(f, x=avg, h=0.01):
    e = np.eye(4) * h
    return np.array([(f(x + e[k])[k] - f(x - e[k])[k]) / (2 * h) for k in range(4)])
m = pd.DataFrame([marginal(weekly_sqrt), marginal(lambda x: weekly_hill(x, p_bayes)),
                  marginal(lambda x: weekly_hill(x, p_true))],
                 index=["square-root model", "calibrated model", "true"], columns=channels)
print("Marginal sales per dollar at current spending")
print(m.round(2))

# Best split of the fixed weekly budget under sales curve g, within limits lo and hi
budget = avg.sum()
def allocate(g, lo=np.zeros(4), hi=np.full(4, budget)):
    r = minimize(lambda x: -g(x), avg, method="SLSQP", bounds=list(zip(lo, hi)),
                 constraints=[{"type": "eq", "fun": lambda x: x.sum() - budget}],
                 options={"ftol": 1e-10, "maxiter": 1000})
    return r.x
sqrt_sales = lambda x: weekly_sqrt(x).sum()
true_sales = lambda x: weekly_hill(x, p_true).sum()
plan_sqrt, plan_best = allocate(sqrt_sales), allocate(true_sales)
plans = {"current": (avg, true_sales), "square-root, no limits": (plan_sqrt, sqrt_sales),
         "best possible (true curves)": (plan_best, true_sales)}
rows = [np.r_[x, g(x) - g(avg), true_sales(x) - true_sales(avg)] for x, g in plans.values()]
print("\nWeekly plans and change in weekly sales ($ thousands)")
print(pd.DataFrame(rows, index=list(plans), columns=channels + ["predicted", "true"]).round(1) + 0)

# ===== BLOCK 8b (What Went Wrong box): where the square-root plan goes ======
print(f"Lowest weekly display spending: {d['display'].min():.1f}")
print(f"Weeks with search at or above the plan's {plan_sqrt[1]:.1f}: {(d['search'] >= plan_sqrt[1]).sum()} of {len(d)}")
print(f"True marginal return of search at that level: {marginal(lambda x: weekly_hill(x, p_true), plan_sqrt)[1]:.2f}")

# ===== BLOCK 9: the in-range plan and its posterior gain ===================
margin = 0.45
lo, hi = 0.5 * avg, np.minimum(1.5 * avg, d[channels].max().to_numpy())
f = lambda x: weekly_hill(x, p_bayes).sum()
opt = minimize(lambda x: -f(x), avg, method="SLSQP",    # limits and budget as hard rules
               bounds=list(zip(lo, hi)),
               constraints=[{"type": "eq", "fun": lambda x: x.sum() - budget}],
               options={"ftol": 1e-10, "maxiter": 1000})
plan_safe = opt.x
print("In-range plan: " + ", ".join(f"{c} {v:.1f}" for c, v in zip(channels, plan_safe)) +
      f"; predicted gain {f(plan_safe) - f(avg):.1f}, "
      f"true gain {true_sales(plan_safe) - true_sales(avg):.1f}")
gain = np.array([weekly_hill(plan_safe, q).sum() - weekly_hill(avg, q).sum() for q in draws])
g5, g50, g95 = np.quantile(gain, [0.05, 0.5, 0.95])
print(f"In-range plan, posterior gain in weekly sales: median {g50:.1f}, "
      f"90% interval {g5:.1f} to {g95:.1f}; P(gain > 0) = {np.mean(gain > 0):.2f}")
print(f"Annual profit gain (x52 x margin): median {52 * margin * g50:.0f}, "
      f"90% interval {52 * margin * g5:.0f} to {52 * margin * g95:.0f} ($ thousands)")

# ===== BLOCK 9b: check the optimizer's plan ================================
print("Converged:", opt.success, "-", opt.message)
print(pd.DataFrame({"spend": plan_safe, "lower": lo, "upper": hi,
                    "marginal_return": marginal(lambda x: weekly_hill(x, p_bayes), plan_safe)},
                   index=channels).round({"spend": 2, "lower": 2, "upper": 2,
                                          "marginal_return": 3}))

# ===== BLOCK 10: attraction model of competitive response ==================
base = np.array([0, 0.1, -0.2])                   # Larchmont, Rival A, Rival B
adv = np.array([209, 240, 150])                   # weekly advertising, $ thousands
price = np.array([12, 11.5, 10.5])
category = 1700 / 0.30                            # weekly category sales, $ thousands
margin = 0.45

def share(adv, price):
    att = np.exp(base) * adv ** 0.5 * price ** -2.0
    return att / att.sum()

def show(label, adv):
    s = share(adv, price)
    profit = margin * s[0] * category - adv[0]
    print(f"{label:<38s} share {100 * s[0]:5.1f}%  sales {s[0] * category:6.0f}  "
          f"profit after advertising {profit:6.0f}")
    return profit

p0 = show("Today", adv)
p1 = show("Larchmont +30%, rivals hold", adv * np.array([1.3, 1, 1]))
p2 = show("Larchmont +30%, Rival A matches", adv * np.array([1.3, 1.3, 1]))
p3 = show("Larchmont +30%, both rivals match", adv * np.array([1.3, 1.3, 1.3]))
print(f"Profit change per week: rivals hold {p1 - p0:+.0f}; one matches {p2 - p0:+.0f}; "
      f"both match {p3 - p0:+.0f}")

# ===== Numbers used in the text (not shown as blocks) =======================
print("\n----- numbers for the text -----")
print(f"Sales mean {d.sales.mean():.1f}, min {d.sales.min():.1f}, max {d.sales.max():.1f}; "
      f"zero TV weeks {(d.tv == 0).sum()}; corr(search, sales) {d.search.corr(d.sales):.2f}, "
      f"corr(tv, sales) {d.tv.corr(d.sales):.2f}, corr(social, display) {d.social.corr(d.display):.2f}")
sf_ns = summarize_fit(f_noseason.x, a, False)
print(f"No-season search contribution {sf_ns.contribution[1]:.0f} on spend {sf_ns.spend[1]:.1f}")
print(f"Average spend {np.round(avg, 1)}; total {budget:.1f}; highest week {d[channels].max().to_numpy()}")
print(f"Square-root model R-squared {1 - fit_sqrt.fun / np.sum((d['sales'] - d['sales'].mean()) ** 2):.3f} "
      f"(converged {fit_sqrt.success}); calibrated model R-squared "
      f"{1 - sse(p_bayes, a) / np.sum((d['sales'] - d['sales'].mean()) ** 2):.3f}")
for name, x, g in [("Square-root, no limits", plan_sqrt, lambda x: weekly_sqrt(x).sum()),
                   ("Calibrated, in range", plan_safe, f), ("Best possible (truth)", plan_best, true_sales)]:
    print(f"{name:<24s} plan {np.round(x, 1)} | predicted {g(x) - g(avg):+.1f}, true {true_sales(x) - true_sales(avg):+.1f} "
          f"sales/week; true profit {margin * (true_sales(x) - true_sales(avg)):+.1f}/week")
print(f"Shift in the in-range plan: {np.sum(np.abs(plan_safe - avg)) / 2:.1f} ($ thousands a week)")
print(f"Search weeks at or above the square-root plan's level ({plan_sqrt[1]:.1f}): {(d['search'] >= plan_sqrt[1]).sum()}; "
      f"lowest display week {d['display'].min()}")
print(f"True marginal return of search at the square-root plan: {marginal(lambda x: weekly_hill(x, p_true), plan_sqrt)[1]:.2f}")
print(f"Posterior mode per dollar: {np.round(summarize_fit(p_bayes, a)['per_dollar'].to_numpy(), 2)}; "
      f"residual sd {sigma:.1f}; Metropolis acceptance {acc / n_iter:.2f}")
print(f"Bootstrap: share of refits where social < display {np.mean(boot['social'] < boot['display']):.2f}")
# Opening case: move $30,000 a week from display to search, judged by the model without season terms
plan_open = avg + np.array([0, 30, 0, -30])
pred = weekly_hill(plan_open, f_noseason.x).sum() - weekly_hill(avg, f_noseason.x).sum()
tru = true_sales(plan_open) - true_sales(avg)
print(f"Opening case: model without season predicts {pred:+.1f} sales/week ({52 * pred:+.0f}/year); "
      f"truth {tru:+.1f} ({52 * tru:+.0f}/year)")
# Truth: contributions per dollar and the cost of cutting display
_, ch_true = components(p_true, a)
print("True sales per dollar:", np.round([c.sum() / a[k].sum() for c, k in zip(ch_true, channels)], 2))
print(f"True weekly sales from display at average spend {weekly_hill(avg, p_true)[3]:.1f}; "
      f"from social {weekly_hill(avg, p_true)[2]:.1f}")
# Season model (unbounded defaults), for the translation section's comparison
r_def = minimize(lambda p: sse(p, a), np.r_[a["sales"].mean(), 0, 0, 100, -50, 0, np.log([300, 150, 100, 60, 150, 80, 100, 80])])
print("Season model, minimize defaults: per dollar", np.round(summarize_fit(r_def.x, a)["per_dollar"].to_numpy(), 2),
      "carryover", round(1 / (1 + np.exp(-r_def.x[5])), 2), "K", np.round(np.exp(r_def.x[7::2]), 1), "converged", r_def.success)

# ===== Figures (not shown as blocks) ========================================
# Figures 21.2 and 21.3 of the text: white background, large labels, 1600 pixels wide
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
plt.rcParams.update({"font.size": 15, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "savefig.transparent": False})
dates = pd.to_datetime(d["date"])
fig, ax1 = plt.subplots(figsize=(8, 4.4))
ax1.plot(dates, d["sales"], color="0.2", lw=1.8, label="Sales (left axis)")
ax1.set_ylabel("Weekly sales ($ thousands)")
ax2 = ax1.twinx()
ax2.plot(dates, d["search"], color="#2b6cb0", lw=1.8, label="Search spending (right axis)")
ax2.set_ylabel("Search spending ($ thousands)", color="#2b6cb0")
ax2.tick_params(axis="y", colors="#2b6cb0")
ax2.set_ylim(0, d["search"].max() * 1.05); ax1.set_ylim(0, d["sales"].max() * 1.05)
ax1.xaxis.set_major_locator(mdates.YearLocator()); ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax1.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
ax1.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig("figures/fig21_1_search_follows_demand_py.png", dpi=200); plt.close(fig)

x0 = avg[1]; xs = np.linspace(1, 150, 300)
bb = np.exp(p_bayes[6::2]); KK = np.exp(p_bayes[7::2])
fig, ax = plt.subplots(figsize=(8, 6.2))
ax.axhline(0, color="0.8", lw=1)
for v in [x0, plan_sqrt[1]]:
    ax.axvline(v, color="0.55", ls=":", lw=1.4)
ax.plot(xs, p_sqrt[7] * (np.sqrt(xs) - np.sqrt(x0)), color="#c05621", ls="--", lw=2.4,
        label="Square-root curve (not calibrated)")
ax.plot(xs, bb[1] * (hill(xs, KK[1]) - hill(x0, KK[1])), color="0.45", lw=2.4,
        label="Calibrated saturation curve")
ax.plot(xs, tp["b_search"] * (hill(xs, tp["K_search"]) - hill(x0, tp["K_search"])), color="black",
        ls=":", lw=2.6, label="True curve")
ax.text(x0 - 1.5, 135, "average\nspending", ha="right", va="top", fontsize=13, color="0.3")
ax.text(plan_sqrt[1] - 1.5, 135, "square-root\nplan", ha="right", va="top", fontsize=13, color="0.3")
ax.set_ylim(-175, 150)
ax.plot(d["search"], np.full(len(d), -168), "|", color="0.3", alpha=0.5, ms=12)
ax.set_xlabel("Weekly search spending ($ thousands); ticks mark observed weeks")
ax.set_ylabel("Change in weekly sales from search\n($ thousands, vs. average spending)")
for s_ in ["top", "right"]:
    ax.spines[s_].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, frameon=False, fontsize=13)
fig.tight_layout(); fig.savefig("figures/fig21_2_search_curves_py.png", dpi=200); plt.close(fig)
from PIL import Image                               # flatten to plain RGB on white
for fn in ["figures/fig21_1_search_follows_demand_py.png", "figures/fig21_2_search_curves_py.png"]:
    im = Image.open(fn).convert("RGBA"); bg = Image.new("RGB", im.size, "white")
    bg.paste(im, mask=im.split()[3]); bg.save(fn)

boot.to_csv("data/bootstrap_python.csv", index=False)
np.savez("data/fits_python.npz", noseason=f_noseason.x, full=f_full.x, bayes=p_bayes, sqrt=p_sqrt,
         plan_sqrt=plan_sqrt, plan_safe=plan_safe, plan_best=plan_best, gain=gain, draws=draws, sigma=sigma)
print("Figures and fits written")
