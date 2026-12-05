# Chapter 11 (How Will It Spread?): the chapter's main analysis in Python.
# Run from inside the diffusion folder: python3 python/ch11_main.py
# Writes figures/fig11_1_nine_month_forecast_py.png, figures/fig11_2_estimates_by_months_py.png,
# figures/fig11_3_seeding_py.png, data/estimates_by_months.csv and data/seeding_results.csv.
# Code between "# >>> doc block" and "# <<<" is printed in the chapter, in order (the last
# block is the Python side of "Same Analysis in R"); everything else computes numbers
# quoted in the prose, the figures and the CSV files.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# >>> doc block 1
import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import curve_fit

sales = pd.read_csv("data/copperline_monthly.csv")

def bass_F(t, p, q):
    return (1 - np.exp(-(p + q) * t)) / (1 + (q / p) * np.exp(-(p + q) * t))

def bass_n(t, m, p, q):
    return m * (bass_F(t, p, q) - bass_F(t - 1, p, q))

d = sales[sales.month <= 9]
start = [2 * d.cumulative.max(), 0.01, 0.2]   # m at twice the adopters so far
lower = [d.cumulative.max(), 1e-6, 1e-6]      # m at least the adopters so far
upper = [1e7, 1, 3]
est9, cov9 = curve_fit(bass_n, d.month, d.adopters, p0=start, bounds=(lower, upper))
# <<<
print("Running total equals the sum of monthly adopters:",
      (sales.cumulative == sales.adopters.cumsum()).all())

# >>> doc block 2
se9 = np.sqrt(np.diag(cov9))
print("Nine months of data")
print(pd.DataFrame({"estimate": est9, "std_error": se9}, index=["m", "p", "q"]).round(4))
m, p, q = est9
print(f"Implied peak month: {np.log(q / p) / (p + q):.1f}")
# estimate plus or minus 1.96 standard errors
print(f"Naive 95% interval for m: {m - 1.96 * se9[0]:.0f} to {m + 1.96 * se9[0]:.0f}")
# <<<

# >>> doc block 3
rows = []
for n in [9, 10, 11, 12, 13, 14, 15, 18, 24, 36, 48]:
    d = sales[sales.month <= n]
    e, _ = curve_fit(bass_n, d.month, d.adopters, p0=[2 * d.cumulative.max(), 0.01, 0.2],
                     bounds=([d.cumulative.max(), 1e-6, 1e-6], [1e7, 1, 3]))
    rows.append({"months": n, "m": round(e[0]), "p": round(e[1], 4), "q": round(e[2], 3),
                 "peak_month": round(np.log(e[2] / e[1]) / (e[1] + e[2]), 1)})
print(pd.DataFrame(rows).to_string(index=False))
# <<<

# hidden: the same fits with an upper-bound flag, for Figure 11.2 and the CSV
def peak_month(p, q):
    return np.log(q / p) / (p + q)

by_n = pd.DataFrame(rows)
by_n["at_upper_bound"] = by_n.m > 0.999 * 1e7
by_n.rename(columns={"peak_month": "peak"}).to_csv("data/estimates_by_months.csv", index=False)

# >>> doc block 4
truth = pd.read_csv("data/copperline_truth.csv").iloc[0]  # m = 180,000, p = 0.004, q = 0.18

# the nine-month fit as a function of how many months to use;
# None if it stops with an error or m ends at its upper bound
def fit_first(n_months, data):
    d = data[data.month <= n_months]
    start = [2 * d.cumulative.max(), 0.01, 0.2]
    lower = [d.cumulative.max(), 1e-6, 1e-6]
    upper = [1e7, 1, 3]
    x, y = d.month.to_numpy(float), d.adopters.to_numpy(float)
    try:
        est, _ = curve_fit(bass_n, x, y, p0=start, bounds=(lower, upper), max_nfev=1000)
    except (RuntimeError, ValueError):
        return None
    return None if est[0] > 0.999 * upper[0] else est

rng = np.random.default_rng(2202)
t = np.arange(1, 49)
expected = bass_n(t, truth.m, truth.p, truth.q)
reps = []
for r in range(300):
    a = np.round(expected * np.exp(rng.normal(0, 0.08, 48)))   # about 8 percent noise
    launch = pd.DataFrame({"month": t, "adopters": a, "cumulative": np.cumsum(a)})
    row = {}
    for n in [9, 18, 36]:
        f = fit_first(n, launch)
        row[f"m_{n}"] = np.nan if f is None else f[0]
    reps.append(row)
ratio = pd.DataFrame(reps) / truth.m
# share converged, and estimated m over true m among the fits that converged
summ = pd.DataFrame({"converged": ratio.notna().mean(),
                     "median_ratio": ratio.median(),
                     "p10_ratio": ratio.quantile(0.10),
                     "p90_ratio": ratio.quantile(0.90)}).T
print("Estimated m divided by true m, across 300 simulated launches")
print(summ.round(2))
# <<<

# >>> doc block 5
p_analog, q_analog = 0.0045, 0.17     # the smoke detector's coefficients
d9 = sales[sales.month <= 9]          # first nine months
# <<<

# >>> doc block 6
# only m is estimated; p and q are held at the analogy's values
est_m, _ = curve_fit(lambda t, m: bass_n(t, m, p_analog, q_analog),
                     d9.month, d9.adopters, p0=[100000])
# <<<

# >>> doc block 7
m_hat = est_m[0]
peak_analog = np.log(q_analog / p_analog) / (p_analog + q_analog)
print(f"Analogy forecast from 9 months: m = {m_hat:.0f} (true {truth.m:.0f}), "
      f"peak month {peak_analog:.1f} (true {truth.peak_month:.1f})")
# <<<

# >>> doc block 8
for qq in np.array([0.75, 1, 1.25]) * q_analog:
    f, _ = curve_fit(lambda t, m: bass_n(t, m, p_analog, qq), d9.month, d9.adopters, p0=[100000])
    print(f"  q = {qq:.3f} -> m = {f[0]:.0f}, peak month {np.log(qq / p_analog) / (p_analog + qq):.1f}")
# <<<

# >>> doc block 9
# month by month: remaining market times the hazard, times x(t)
def gbm_path(months, m, p, q, x):
    N, out = 0.0, np.zeros(months)
    for t in range(months):
        out[t] = (m - N) * (p + q * N / m) * x[t]
        N += out[t]
    return out

months = 48
x_base = np.ones(months)                           # flat price
x_cut = np.full(months, 1 + (-1.5) * (-0.03))      # weight -1.5, price change -3% a month
base = gbm_path(months, truth.m, truth.p, truth.q, x_base)
cut = gbm_path(months, truth.m, truth.p, truth.q, x_cut)
print("Generalized Bass, price falling 3 percent a month:")
print(f"  peak month {base.argmax() + 1} -> {cut.argmax() + 1}")
print(f"  adopters by month 24: {base[:24].sum():.0f} -> {cut[:24].sum():.0f}")
print(f"  adopters by month 48: {base.sum():.0f} -> {cut.sum():.0f}")
# <<<

# >>> doc block 10
users = pd.read_csv("data/stridewell_users.csv")
edges = pd.read_csv("data/stridewell_friendships.csv")
weeks = 20
nbrs = {i: [] for i in users.user_id}       # friends of each user, read in both directions
for a, b in zip(edges.V1, edges.V2):
    nbrs[a].append(b)
    nbrs[b].append(a)
nbrs = {i: np.array(f, dtype=int) for i, f in nbrs.items()}

def person_weeks(adopt):                     # one row per user per week, until adoption
    adopt_week = np.r_[np.nan, adopt.to_numpy(dtype=float)]   # position = user_id
    rows = []
    for w in range(1, weeks + 1):
        at_risk = [i for i in users.user_id if not adopt_week[i] < w]
        # exposed: any friend adopted in an earlier week
        fa = [bool((adopt_week[nbrs[i]] < w).any()) for i in at_risk]
        rows.append(pd.DataFrame({"user": at_risk, "week": w, "friend_adopted": fa,
                                  "adopted": (adopt_week[at_risk] == w).astype(int)}))
    return pd.concat(rows, ignore_index=True)

pw_b = person_weeks(users.adopt_week_b)
print(pw_b[pw_b.user == 111].to_string(index=False))    # the user traced in Figure 11.3
pw = person_weeks(users.adopt_week_a)                     # world A
fit = smf.logit("adopted ~ friend_adopted", data=pw).fit(disp=0)
b, se = fit.params["friend_adopted[T.True]"], fit.bse["friend_adopted[T.True]"]
print(f"World A: log-odds {b:.3f} (standard error {se:.3f}), odds ratio {np.exp(b):.2f}")
rate = 100 * pw.groupby("friend_adopted").adopted.mean()
print(f"Weekly adoption rate: {rate[True]:.2f}% with an adopting friend, {rate[False]:.2f}% without")
# <<<

# hidden: friendships read in one direction only (the trap), and other prose numbers
nbrs_both = nbrs
nbrs = {i: edges.V2[edges.V1 == i].to_numpy() for i in users.user_id}
pw_b_one = person_weeks(users.adopt_week_b)
nbrs_one, nbrs = nbrs, nbrs_both
print(f"users: {len(users)}  friendship rows: {len(edges)}")
print("mean friends per user, both directions:",
      round(np.mean([len(f) for f in nbrs.values()]), 2),
      " one direction:", round(np.mean([len(f) for f in nbrs_one.values()]), 2))
print("World B rows:", len(pw_b), " share of person-weeks exposed: both directions",
      round(pw_b.friend_adopted.mean(), 3), " one direction", round(pw_b_one.friend_adopted.mean(), 3))
print("World B naive estimate, one direction:",
      round(smf.logit("adopted ~ friend_adopted", data=pw_b_one).fit(disp=0)
            .params["friend_adopted[T.True]"], 3))

# >>> doc block 11
latent = pd.read_csv("data/stridewell_latent.csv")    # true enthusiasm, never seen by the app
rows = []
for world, adopt in [("A (no contagion)", users.adopt_week_a), ("B (contagion)", users.adopt_week_b)]:
    d = person_weeks(adopt)
    d["log_workouts"] = np.log1p(users.workouts_before.to_numpy()[d.user - 1])
    d["enthusiasm"] = latent.enthusiasm.to_numpy()[d.user - 1]
    for model, extra in [("No controls", ""), ("Workouts before launch", " + log_workouts"),
                         ("True enthusiasm", " + enthusiasm")]:
        f = smf.logit("adopted ~ friend_adopted" + extra, data=d).fit(disp=0)
        b, se = f.params["friend_adopted[T.True]"], f.bse["friend_adopted[T.True]"]
        rows.append({"world": world, "model": model, "log_odds": round(b, 3),
                     "se": round(se, 3), "odds_ratio": round(np.exp(b), 2)})
print(pd.DataFrame(rows).to_string(index=False))
# <<<

# >>> doc block 12
net = pd.read_csv("data/referral_network.csv")
g = nx.from_pandas_edgelist(net, "V1", "V2")
n = g.number_of_nodes()                                     # people are numbered 1 to n
deg = np.array([g.degree(i) for i in range(1, n + 1)])
btw_d = nx.betweenness_centrality(g, normalized=False)
btw = np.array([btw_d[i] for i in range(1, n + 1)])
adj = [np.array([], dtype=int)] + [np.array(list(g.neighbors(i)), dtype=int) for i in range(1, n + 1)]
n_seeds, pass_prob, organic, weeks_c, runs = 50, 0.05, 0.0015, 12, 200
rng = np.random.default_rng(1104)

# one 12-week campaign: each new adopter passes the offer to each friend once
def run_campaign(seeds):
    adopted = np.zeros(n + 1, dtype=bool)                   # position 0 unused
    adopted[seeds] = True
    newly = np.asarray(seeds, dtype=int)
    for w in range(weeks_c):
        tries = np.concatenate([adj[i] for i in newly]) if len(newly) else np.array([], dtype=int)
        hit = tries[rng.random(len(tries)) < pass_prob]
        org = np.flatnonzero(~adopted[1:] & (rng.random(n) < organic)) + 1   # no referral
        new_now = np.setdiff1d(np.union1d(hit, org), np.flatnonzero(adopted))
        adopted[new_now] = True
        newly = new_now
    return adopted

strategies = {"random": lambda: rng.choice(np.arange(1, n + 1), n_seeds, replace=False),
              "hubs": lambda: np.argsort(-deg, kind="stable")[:n_seeds] + 1,
              "bridges": lambda: np.argsort(-btw, kind="stable")[:n_seeds] + 1}
# the campaign with no seeds is run first so every strategy is compared with it
baseline = np.array([run_campaign([]).sum() for _ in range(runs)])
rows = []
for s, pick in strategies.items():
    r = []
    for _ in range(runs):
        seeds = pick()
        a = run_campaign(seeds)
        friend_lists = [adj[i] for i in seeds]
        # for each seed, count friends who adopted; then add up across seeds
        dash = sum(a[f].sum() for f in friend_lists)
        r.append({"total": a.sum(), "dashboard": dash,
                  "seed_friends": sum(len(f) for f in friend_lists),
                  "unique_friends": len(np.unique(np.concatenate(friend_lists)))})
    r = pd.DataFrame(r).mean()
    rows.append({"strategy": s, "mean_seed_friends": round(r.seed_friends),
                 "mean_unique_friends": round(r.unique_friends),
                 "dashboard_adopting_friends": round(r.dashboard),
                 "total_adopters": round(r.total)})
res = pd.DataFrame(rows)
print(res[["strategy", "mean_seed_friends", "dashboard_adopting_friends"]].to_string(index=False))
# <<<

# >>> doc block 13
print(res[["strategy", "mean_seed_friends", "mean_unique_friends"]].to_string(index=False))
print(f"Adopters with no seeds, average of {runs} campaigns: {baseline.mean():.0f}")
# <<<

# >>> doc block 14
# adopters the seeds added, over the campaign with no seeds
res["incremental_adopters"] = (res.total_adopters - baseline.mean()).round().astype(int)
# $20 per seed plus 50 cents per friend reached
res["seed_cost"] = (n_seeds * 20 + 0.5 * res.mean_seed_friends).round().astype(int)
res["cost_per_incremental"] = (res.seed_cost / res.incremental_adopters).round(2)
print(res[["strategy", "total_adopters", "incremental_adopters",
           "seed_cost", "cost_per_incremental"]].to_string(index=False))
# <<<
res.to_csv("data/seeding_results.csv", index=False)

# ---------------------------------------------------------------------------
# Figures 11.1, 11.2 and 11.4 (file fig11_3_seeding_py.png)
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 16, "axes.labelsize": 18, "legend.fontsize": 16,
                     "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False})
from PIL import Image
def save_white(fig, path):                # 1600 px wide, no transparency
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    Image.open(path).convert("RGB").save(path)

tt = np.arange(1, 49)
fig, ax = plt.subplots(figsize=(8, 5))
ax.grid(True, color="0.92")
ax.set_axisbelow(True)
ax.bar(sales.month, sales.adopters, color="0.8", width=0.9)
ax.plot(tt, bass_n(tt, *est9), color="black", lw=2.5, label="Forecast from 9 months")
ax.plot(tt, bass_n(tt, truth.m, truth.p, truth.q), color="black", lw=2.5, ls="--",
        label="True expected adoptions")
ax.axvline(9.5, color="black", ls=":", lw=1.5)
ax.set_xlabel("Month since launch")
ax.set_ylabel("New adopters")
ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
save_white(fig, "figures/fig11_1_nine_month_forecast_py.png")

ok = by_n[~by_n.at_upper_bound]
fig, ax = plt.subplots(figsize=(8, 5))
ax.grid(True, color="0.92")
ax.set_axisbelow(True)
ax.plot(ok.months, ok.m / 1000, color="black", marker="o", ms=8, lw=2.5)
ax.axhline(truth.m / 1000, color="black", ls="--", lw=1.5)
ax.set_xlabel("Months of data used")
ax.set_ylabel("Market potential (thousands)")
save_white(fig, "figures/fig11_2_estimates_by_months_py.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.grid(True, axis="y", color="0.92")
ax.set_axisbelow(True)
x = np.arange(len(res))
ax.bar(x - 0.2, res.dashboard_adopting_friends, 0.4, color="0.3",
       label="Dashboard: seeds' friends who adopted")
ax.bar(x + 0.2, res.incremental_adopters, 0.4, color="0.7", label="Incremental adopters")
ax.set_xticks(x)
ax.set_xticklabels(res.strategy)
ax.set_ylabel("Adopters")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)
save_white(fig, "figures/fig11_3_seeding_py.png")
print("figures written")

# ---------------------------------------------------------------------------
# Same Analysis in R, Table 11.3: Python with no starting values
# ---------------------------------------------------------------------------
# >>> doc block 15
for n in [18, 48]:          # no starting values: curve_fit starts every parameter at 1
    d = sales[sales.month <= n]
    try:
        with np.errstate(over="ignore"):    # the absurd start overflows; silence those warnings
            e, _ = curve_fit(bass_n, d.month, d.adopters)
        print(f"{n} months: m = {e[0]:.0f}, p = {e[1]:.4f}, q = {e[2]:.3f}, "
              f"peak month {np.log(e[2] / e[1]) / (e[1] + e[2]):.1f}")
    except RuntimeError as err:
        print(f"{n} months: failed: {err}")
# <<<
