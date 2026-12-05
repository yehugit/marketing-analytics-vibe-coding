# Chapter 12 (pricing): the chapter's main code in Python.
# Run from inside the pricing folder:  python3 python/ch12_main.py
# Needs pandas, numpy, scipy, statsmodels, linearmodels (pip install linearmodels).
# Blocks marked "doc" appear in the chapter; blocks marked "check" back numbers stated in the prose.
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import binom, norm
from statsmodels.tsa.stattools import acf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "savefig.transparent": False})

pints = pd.read_csv("data/cobbleford_weekly.csv")

print("== doc: semi-log model (planted error) ==")
fit = smf.ols("np.log(units) ~ price + temp_f", data=pints).fit()
print(fit.summary().tables[1])
print("check: coefficient times mean price:", round(fit.params["price"] * pints["price"].mean(), 2))

print("\n== doc: log-log with temperature ==")
fit_ll = smf.ols("np.log(units) ~ np.log(price) + temp_f", data=pints).fit()
print(fit_ll.summary().tables[1])

print("\n== doc: seasons ==")
pints["season"] = np.select([pints["temp_f"] >= 70, pints["temp_f"] < 45],
                            ["warm (70F+)", "cold (<45F)"], default="mild")
print(pints.groupby("season").agg(weeks=("units", "size"), avg_price=("price", "mean"),
                                  avg_units=("units", "mean")).round(2))
print("check: correlation of price and temperature:", round(pints["price"].corr(pints["temp_f"]), 2))

print("\n== figure: Figure 12.1, price and pints sold, colored by temperature ==")
fig, ax = plt.subplots(figsize=(8, 5.2))
sc = ax.scatter(pints["price"], pints["units"], c=pints["temp_f"], cmap="coolwarm", s=30)
fig.colorbar(sc, ax=ax, label="Temperature (F)")
ax.set_xlabel("Price per pint (dollars)"); ax.set_ylabel("Pints sold per week")
fig.tight_layout(); fig.savefig("figures/fig12_1_price_units_py.png", dpi=200); plt.close(fig)

print("\n== doc: Figure 12.2, four weeks (the doc shows the expression; its display is the table) ==")
print(pints.set_index("week").loc[[52, 131, 31, 76], ["date", "temp_f", "unit_cost", "price", "units"]])
def pair_ratio(w1, w2):
    a, b = pints.set_index("week").loc[w1], pints.set_index("week").loc[w2]
    return round(np.log(b["units"] / a["units"]) / np.log(b["price"] / a["price"]), 2)
print("same cost, weeks 52 and 131:", pair_ratio(52, 131), "; same weather, weeks 31 and 76:", pair_ratio(31, 76))

print("\n== doc: the opening analysis ==")
naive = smf.ols("np.log(units) ~ np.log(price)", data=pints).fit()
print(naive.summary().tables[1])
print("R-squared:", round(naive.rsquared, 3))

print("\n== doc: two steps ==")
# Step 1: how much of each week's price is explained by cost (and temperature)?
step1 = smf.ols("np.log(price) ~ np.log(unit_cost) + temp_f", data=pints).fit()
pints["log_price_from_cost"] = step1.fittedvalues
# Step 2: how do sales respond to the cost-driven part of price?
step2 = smf.ols("np.log(units) ~ log_price_from_cost + temp_f", data=pints).fit()
print("Step 1")
print(step1.summary().tables[1])
print("R-squared:", round(step1.rsquared, 2))
print("\nStep 2 (estimates only)")
print(step2.params.round(4))   # this regression's standard errors are not valid

print("\n== doc: one step, instrumental variables ==")
iv = IV2SLS.from_formula("np.log(units) ~ 1 + temp_f + [np.log(price) ~ np.log(unit_cost)]",
                         data=pints).fit(cov_type="robust", debiased=True)   # HC1: error spread may differ across weeks
print(iv.summary.tables[1])
e, se = iv.params["np.log(price)"], iv.std_errors["np.log(price)"]
print("95% interval for the elasticity:", round(e - 1.96 * se, 2), round(e + 1.96 * se, 2))
print("Week-to-week correlation of residuals:", round(acf(iv.resids, nlags=1)[1], 2))
nw = IV2SLS.from_formula("np.log(units) ~ 1 + temp_f + [np.log(price) ~ np.log(unit_cost)]",
                         data=pints).fit(cov_type="kernel", kernel="bartlett", bandwidth=4, debiased=True)
print("Standard error allowing correlation over 4 weeks:", round(nw.std_errors["np.log(price)"], 3))
print("check: second-stage OLS standard error (invalid):", round(step2.bse["log_price_from_cost"], 4))
print("check: best prices at the interval ends:",
      [round(pints["unit_cost"].mean() * x / (x + 1), 2) for x in (e - 1.96 * se, e + 1.96 * se)])

print("\n== doc: Table 12.2, recommended prices and true weekly profit ==")
# true curve: elasticity -2.5, 4,200 pints at $5.50 and 57F, 2.5 percent more per degree
c_bar = pints["unit_cost"].mean()
true_units = lambda p: 4200 * (p / 5.5) ** -2.5 * np.exp(0.025 * (pints["temp_f"].mean() - 57))
for lab, el in [("With temperature", fit_ll.params["np.log(price)"]),
                ("Cost-driven price changes", step2.params["log_price_from_cost"]), ("True value", -2.5)]:
    p_rec = round(c_bar * el / (el + 1), 2)            # markup rule, rounded to cents
    print(f"{lab:26s} {el:5.2f}  ${p_rec:.2f}  ${(p_rec - c_bar) * true_units(p_rec):,.0f}")
p_now = pints["price"].mean()
print(f"{'Current average price':26s}        ${p_now:.2f}  ${(p_now - c_bar) * true_units(p_now):,.0f}")
e_true = -2.5; t_bar = pints["temp_f"].mean()
p_up = 1.2 * p_now
print("check: +20% to", round(p_up, 2), "earns", round((p_up - c_bar) * true_units(p_up)), "; units change", round(100 * (true_units(p_up) / true_units(p_now) - 1), 1))
b_n = naive.params["np.log(price)"]
print("naive predicted units change", round(100 * (1.2 ** b_n - 1), 1), "revenue change", round(100 * (1.2 * 1.2 ** b_n - 1), 1))

print("\n== doc: grid of prices ==")
b = step2.params                                    # the cost-driven estimate
b0, b_price, b_temp = b["Intercept"], b["log_price_from_cost"], b["temp_f"]
c_bar = pints["unit_cost"].mean(); t_bar = pints["temp_f"].mean()
def profit(p):
    return (p - c_bar) * np.exp(b0 + b_price * np.log(p) + b_temp * t_bar)
grid = pd.DataFrame({"price": np.arange(4, 9.001, 0.25)})
grid["profit"] = profit(grid["price"]).round().astype(int)
near_top = grid[(grid["price"] >= 4.5) & (grid["price"] <= 6.5)]
print(near_top.to_string(index=False))
print("Best grid price:", grid.loc[grid["profit"].idxmax(), "price"])

print("\n== doc: optimizer ==")
best = minimize_scalar(lambda p: -profit(p), bounds=(3.5, 10), method="bounded")
print("Numerical search:", round(best.x, 3), " profit", round(-best.fun))
# markup rule: c times e / (e + 1)
print("Formula c*e/(e+1):", round(c_bar * b_price / (b_price + 1), 3))
print("check: profit 10% below / at / 10% above:", round(profit(0.9 * best.x)), round(-best.fun), round(profit(1.1 * best.x)),
      " shares lost:", round(100 * (1 - profit(0.9 * best.x) / -best.fun), 1), round(100 * (1 - profit(1.1 * best.x) / -best.fun), 1))
for cc in (3.00, 3.30):
    r = minimize_scalar(lambda p: -(p - cc) * np.exp(b0 + b_price * np.log(p) + b_temp * t_bar),
                        bounds=(3, 12), method="bounded")
    print("check: unit cost", cc, "-> best price", round(r.x, 2))

print("\n== doc: maker price test ==")
test = pd.read_csv("data/maker_price_test.csv")
test["at_or_above_100"] = (test["price"] >= 100).astype(int)
maker = smf.ols("units ~ price + at_or_above_100", data=test).fit()
print(maker.summary().tables[1])
line = smf.ols("units ~ price", data=test).fit()
print("R-squared, straight line / with the $100 term:", round(line.rsquared, 3), round(maker.rsquared, 3))

print("\n== doc: gradient search from $90 ==")
k = maker.params
def maker_profit(p):
    units = k["Intercept"] + k["price"] * p + k["at_or_above_100"] * (p >= 100)
    return (p - 75) * max(units, 0)
opt = minimize(lambda x: -maker_profit(x[0]), x0=[90], method="SLSQP")
print("Gradient search from 90 ->", round(opt.x[0], 2), " profit", round(-opt.fun))

print("\n== doc: the same search from nine starts ==")
ends = [round(float(minimize(lambda x: -maker_profit(x[0]), x0=[s], method="SLSQP").x[0]), 2)
        for s in range(75, 156, 10)]
print("Ends from starts at 75, 85, ..., 155:", ends)

print("\n== doc: fine grid and bounded search ==")
g = pd.DataFrame({"price": np.round(np.arange(60, 160.001, 0.01), 2)})
g["profit"] = [maker_profit(p) for p in g["price"]]
top = g.loc[g["profit"].idxmax()]
print("Fine grid -> best", top["price"], " profit", round(top["profit"]))
o2 = minimize_scalar(lambda p: -maker_profit(p), bounds=(60, 160), method="bounded")
print("Bounded search on 60-160 ->", round(o2.x, 3), " profit", round(-o2.fun))

print("\n== check: what default BFGS does from $90 (used in the R translation section) ==")
o_bfgs = minimize(lambda x: -maker_profit(x[0]), x0=[90])
print("BFGS from 90 ->", round(o_bfgs.x[0], 2), " profit", round(-o_bfgs.fun), "|", o_bfgs.message)

print("\n== figure: Figure 12.3, weekly machine profit against price ==")
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.plot(g["price"], g["profit"], color="black", lw=2)
ax.axvline(100, ls="--", color="grey", lw=1)
ax.plot([99.99, 117.71], [maker_profit(99.99), maker_profit(117.71)], "o", color="black", ms=9)
ax.set_xlabel("Machine price (dollars)"); ax.set_ylabel("Weekly machine profit (dollars)")
fig.tight_layout(); fig.savefig("figures/fig12_3_maker_profit_py.png", dpi=200); plt.close(fig)

print("\n== doc: tie-in pricing ==")
def maker_units(p):
    return max(k["Intercept"] + k["price"] * p + k["at_or_above_100"] * (p >= 100), 0)
def total_profit(p):
    return (p - 75 + 120) * maker_units(p)               # machine margin plus pod profit
print("Formula (a/b + c - k)/2:", round((k["Intercept"] / -k["price"] + 75 - 120) / 2, 2))
o3 = minimize_scalar(lambda p: -total_profit(p), bounds=(40, 160), method="bounded")
print("Search with pods:", round(o3.x, 2), " total profit", round(-o3.fun))
print("Price 99.99 with pods counted: units", round(maker_units(99.99)),
      " total profit", round(total_profit(99.99)))
p = o3.x
print("Price", round(p, 2), ": units", round(maker_units(p)),
      " machine margin per unit", round(p - 75, 2),
      " machine profit", round((p - 75) * maker_units(p)),
      " pod profit", round(120 * maker_units(p)))

print("\n== doc: boardwalk, rival held still ==")
cones = pd.read_csv("data/boardwalk_cones.csv")
fit_c = smf.ols("cones ~ price_cobbleford + price_rival", data=cones).fit()
co = fit_c.params; cost = 1.50
print(co.round(1))
# Cobbleford's weekly profit, given its own price and the rival's
def profitA(p, pb):
    return (p - cost) * (co["Intercept"] + co["price_cobbleford"] * p + co["price_rival"] * pb)
cut = minimize_scalar(lambda p: -profitA(p, 5.00), bounds=(2, 8), method="bounded")   # rival held at $5.00
print(f"Rival held at $5.00: best Cobbleford price ${cut.x:.2f}")
print(f"Weekly profit at $5.00 / $5.00: ${profitA(5, 5):.0f}")
print(f"Weekly profit after the cut, rival at $5.00: ${profitA(cut.x, 5):.0f}")

print("\n== doc: true equilibrium (What Went Wrong box) ==")
# true demand: 1,200 - 300 x own price + 200 x rival's price
true_A = lambda p, pb: (p - 1.50) * (1200 - 300 * p + 200 * pb)
p_true = (1200 + 300 * 1.50) / (2 * 300 - 200)
print(f"True equilibrium ${p_true:.3f}: weekly profit ${true_A(p_true, p_true):.0f}, "
      f"against ${true_A(5, 5):.0f} at $5.00 ({100 * (true_A(p_true, p_true) / true_A(5, 5) - 1):.0f}%)")

print("\n== doc: equilibrium ==")
# each stand's most profitable price given the other's, from the estimated demand
def best_response(p_other):
    return minimize_scalar(lambda p: -profitA(p, p_other), bounds=(2, 8), method="bounded").x
pa, pb = cut.x, 5.00                             # start: our cut, rival at $5.00
rows = [(0, pa, pb)]
for r in range(1, 9):
    pb = best_response(pa)                       # rival responds
    pa = best_response(pb)                       # we respond
    rows.append((r, pa, pb))
path = pd.DataFrame(rows, columns=["round", "cobbleford", "rival"])
print(path.iloc[[0, 1, 2, 3, 8]].round(3).to_string(index=False))
print(f"Equilibrium price (estimated demand): ${pa:.2f}")
print(f"Weekly profit at equilibrium: ${profitA(pa, pa):.0f}")
# closed form for linear demand: p = (a + b c) / (2b - d)
a_hat, b_hat, d_hat = co["Intercept"], -co["price_cobbleford"], co["price_rival"]
print(f"Closed-form equilibrium: ${(a_hat + b_hat * cost) / (2 * b_hat - d_hat):.3f}")

print("\n== figure: Figure 12.4, reaction functions ==")
others = np.linspace(3.5, 6, 51)
br = np.array([best_response(x) for x in others])
fig, ax = plt.subplots(figsize=(8, 6.6))
ax.plot(others, br, color="black", lw=2, label="Cobbleford's best response")
ax.plot(br, others, color="black", ls="--", lw=2, label="Rival's best response")
ax.plot(5, cut.x, "o", mfc="white", color="black", ms=11)
ax.annotate("the cut, rival at $5.00", (5.06, cut.x), fontsize=15, va="center")
ax.plot(pa, pa, "o", color="black", ms=11)
ax.annotate("equilibrium", (pa + 0.06, pa - 0.10), fontsize=15)
ax.set_xlim(3.5, 6); ax.set_ylim(3.5, 6)
ax.set_xlabel("Rival's price ($)"); ax.set_ylabel("Cobbleford's price ($)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False, fontsize=14)
fig.tight_layout(); fig.savefig("figures/fig12_4_reaction_py.png", dpi=200); plt.close(fig)
a_t, b_t, d_t = 1200, 300, 200
tp = lambda p, q: (p - cost) * (a_t - b_t * p + d_t * q)
p_eq = (a_t + b_t * cost) / (2 * b_t - d_t)
jm = minimize_scalar(lambda p: -tp(p, p), bounds=(2, 10), method="bounded")
print(f"check TRUE: status quo ${tp(5, 5):.0f}; equilibrium ${p_eq:.3f}, profit ${tp(p_eq, p_eq):.0f}; matched best ${jm.x:.2f}")

print("\n== doc: Harrowgate, protection from bookings ==")
hist = pd.read_csv("data/harrowgate_nights.csv")
full_sold = hist["full_sold"]
r_disc, r_full, rooms = 95, 210, 120
ratio = r_disc / r_full
def littlewood(mu, s):
    return norm.ppf(1 - ratio, mu, s)
y_naive = littlewood(full_sold.mean(), full_sold.std())
print(f"Nights sold out: {hist['sold_out'].sum()} of {len(hist)}")
print(f"Mean full-rate rooms sold: {full_sold.mean():.1f} (sd {full_sold.std():.1f})")
print(f"Fare ratio {ratio:.3f}; protection from bookings: {y_naive:.1f} rooms")

print("\n== doc: spiral down (What Went Wrong box) ==")
# true demand: full rate mean 55, sd 12; discount demand ample
y_sp = 50
for yr in range(1, 5):
    rg = np.random.default_rng(1300 + yr)
    full_d = np.maximum(0, np.round(rg.normal(55, 12, 365)))
    disc_d = np.maximum(0, np.round(rg.normal(110, 15, 365)))
    sold = np.minimum(full_d, rooms - np.minimum(disc_d, rooms - round(y_sp)))   # full-rate rooms sold
    y_sp = littlewood(sold.mean(), sold.std(ddof=1))
    print(f"Year {yr}: protection set from bookings = {y_sp:.0f}")

print("\n== doc: Figure 12.5, four nights (the doc shows the expression; its display is the table) ==")
print(hist.set_index("night").loc[[4, 9, 1, 2]])
print("check: open nights mean", round(full_sold[~hist["sold_out"]].mean(), 1), "max", full_sold.max(),
      "nights at max", (full_sold == full_sold.max()).sum())

print("\n== doc: censored estimate and revenue ==")
def negll(par):
    m, s = par[0], np.exp(par[1])
    open_ = ~hist["sold_out"]
    return -(norm.logpdf(full_sold[open_], m, s).sum() +
             norm.logsf(full_sold[~open_], m, s).sum())
est = minimize(negll, x0=[full_sold.mean(), np.log(full_sold.std())], method="Nelder-Mead")
mu_hat, sd_hat = est.x[0], np.exp(est.x[1])
y_cens = littlewood(mu_hat, sd_hat)
print(f"Censored estimate: mean {mu_hat:.1f}, sd {sd_hat:.1f}; protection {y_cens:.1f} rooms")
print(f"TRUE: mean 55, sd 12; protection {littlewood(55, 12):.1f} rooms")

# revenue per night under each protection level, on 20,000 nights of true demand
rng = np.random.default_rng(1299)
fd = np.maximum(0, np.round(rng.normal(55, 12, 20000)))     # full-rate demand
dd = np.maximum(0, np.round(rng.normal(110, 15, 20000)))    # discount demand, ample
def revenue(y):
    y = round(y)
    ds = np.minimum(dd, rooms - y)                           # discount rooms sold
    fs = np.minimum(fd, rooms - ds)                          # full-rate rooms sold
    return np.mean(r_disc * ds + r_full * fs)
levels = {"old rule (50)": 50, "from bookings": y_naive,
          "censored estimate": y_cens, "true demand": littlewood(55, 12)}
for lab, y in levels.items():
    print(f"{lab:18s} protect {round(y):3d}  revenue per night ${revenue(y):.0f}")
print(f"Gap from bookings vs censored, per year: ${365 * (revenue(y_cens) - revenue(y_naive)):.0f}")
print("check: gap per night", round(revenue(y_cens) - revenue(y_naive)), " censored vs true per night",
      round(revenue(littlewood(55, 12)) - revenue(y_cens)))

print("\n== doc: overbooking ==")
show_p, walk_cost = 0.92, 350
ob = pd.DataFrame({"extra": range(16)})
def exp_profit(k):
    booked = 120 + k
    shows = np.arange(booked + 1)
    pr = binom.pmf(shows, booked, show_p)          # chance of each number of arrivals
    return np.sum(pr * (210 * np.minimum(shows, 120) - walk_cost * np.maximum(shows - 120, 0)))
ob["exp_profit"] = ob["extra"].apply(exp_profit).round(2)
print(ob[ob["extra"].isin([0, 4, 6, 8, 10, 12])].to_string(index=False))
print("Best number of extra bookings:", ob.loc[ob["exp_profit"].idxmax(), "extra"])
print("check: gain from 9 extra bookings:", round(exp_profit(9) - exp_profit(0)))

print("\n== doc: learning while earning ==")
a, b, cost, sd_e = 500, 12, 10, 40               # true weekly demand q = a - b p + noise
true_best = (a / b + cost) / 2
def true_profit(p):
    return (p - cost) * (a - b * p)
print(f"TRUE best price ${true_best:.2f}, weekly profit ${true_profit(true_best):.0f}")
def best_guess(p, q):
    slope = np.polyfit(p, q, 1)[0] if np.ptp(p) > 0 else np.nan   # straight-line fit
    ah = q.mean() - slope * p.mean(); bh = -slope
    est = (ah / bh + cost) / 2 if np.isfinite(bh) and bh > 0 else 30
    return min(max(est, 15), 40), bh             # keep prices between $15 and $40
def run(explore, seed, weeks=104):
    rng = np.random.default_rng(seed)
    p = np.array([30.0, 31.0])                   # two opening weeks
    q = a - b * p + rng.normal(0, sd_e, 2)
    for t in range(3, weeks + 1):
        pt = best_guess(p, q)[0] + explore * (1 if t % 2 == 0 else -1)   # the only line that differs
        p = np.append(p, pt)
        q = np.append(q, a - b * pt + rng.normal(0, sd_e))
    g, bh = best_guess(p, q)
    return {"final_guess": g, "final_slope": bh,
            "regret": np.sum(true_profit(true_best) - true_profit(p)),
            "next_year": 52 * (true_profit(true_best) - true_profit(g))}
greedy = pd.DataFrame([run(0, 5000 + s) for s in range(1, 1001)])
varied = pd.DataFrame([run(2, 5000 + s) for s in range(1, 1001)])
def summ(m, lab):
    print(f"{lab:22s} median slope {m['final_slope'].median():.1f} (true 12); "
          f"best guess off by > $2 in {100 * (abs(m['final_guess'] - true_best) > 2).mean():.0f}% of runs; "
          f"median profit lost ${m['regret'].median():.0f}; mean loss next year at final guess ${m['next_year'].mean():.0f}")
summ(greedy, "Always the best guess:")
summ(varied, "Best guess +/- $2:")

print("\n== doc: segment prices ==")
seg = pd.DataFrame({"segment": ["new visitors", "returning customers"], "a": [320, 230], "b": [9, 4]})
# best price for linear demand: (a/b + cost) / 2
seg["best_price"] = (seg["a"] / seg["b"] + cost) / 2
seg["profit"] = (seg["best_price"] - cost) * (seg["a"] - seg["b"] * seg["best_price"])
# one price for both groups, searched numerically
single = minimize_scalar(lambda p: -np.sum((p - cost) * np.maximum(seg["a"] - seg["b"] * p, 0)),
                         bounds=(10, 60), method="bounded")
print(seg.round(2).to_string(index=False))
print(f"One price for everyone: ${single.x:.2f}, weekly profit ${-single.fun:.0f}; "
      f"separate prices: ${seg['profit'].sum():.0f} (+{100 * (seg['profit'].sum() / -single.fun - 1):.1f}%)")
