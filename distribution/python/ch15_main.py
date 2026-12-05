# Chapter 15. Where and How Should We Sell? Main analysis in Python.
# Run from the distribution folder:
#   python3 python/ch15_main.py
# Reads data/ and writes Figures 15.1 to 15.6 as figures/fig15_*_py.png.
# The pieces of code shown in the chapter are verbatim
# slices of this script; the section "Exercise checks" at the end reproduces
# numbers used in the exercises and in the section on the same analysis in R.
# Random starts use numpy's generator with fixed seeds (92 to 95), so counts of
# starts differ from the R translation, which draws its own starts.
# Plain ASCII only.
import time
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
import statsmodels.formula.api as smf
from statsmodels.tools.numdiff import approx_hess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image

pd.set_option("display.width", 200)


def banner(s):
    print("\n==== " + s + " ====")


def save_fig(fig, path):
    # about 1600 pixels wide, white background, no transparency
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").save(path)


commas = FuncFormatter(lambda v, _: format(int(round(v)), ","))


# =====================================================================
banner("Coverage")
cities = pd.read_csv("data/cities.csv")
pop = pd.read_csv("data/cities_source.csv")[["city", "state", "pop2020"]]
cov = cities.merge(pop, on=["city", "state"], how="left")
cov["per_million"] = cov["truckloads"] / cov["pop2020"] * 1e6
cols = ["city", "truckloads", "pop2020", "per_million"]
print("Largest by truckloads:")
print(cov.sort_values("truckloads", ascending=False, kind="stable")[cols].head(5)
      .to_string(index=False, float_format="%.3f"))
print("Lowest per million residents:")
print(cov.sort_values("per_million")[cols].head(4).to_string(index=False, float_format="%.3f"))
print("Overall: %.2f truckloads per million residents"
      % (cov["truckloads"].sum() / cov["pop2020"].sum() * 1e6))


# =====================================================================
banner("Great-circle distance")
def gc_miles(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = (np.sin((lat2 - lat1) * r / 2) ** 2 +
         np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2)
    return 2 * 3958.8 * np.arcsin(np.minimum(1, np.sqrt(a)))


print(round(gc_miles(40.6667, -73.9333, 34.0167, -118.4167), 3))


# =====================================================================
banner("One center")
lat, lon, w = cities["lat"].values, cities["lon"].values, cities["truckloads"].values
W = w.sum()


def total_dist(p, dist=gc_miles):          # truckloads times distance, summed over cities
    return (w * dist(p[0], p[1], lat, lon)).sum()


cog = np.array([(w * lat).sum(), (w * lon).sum()]) / W
one = minimize(total_dist, cog, method="Nelder-Mead")
GL, GN = np.meshgrid(np.round(np.arange(30, 44.001, 0.02), 2),
                     np.round(np.arange(-104, -87.999, 0.02), 2), indexing="ij")
tot = sum(w[i] * gc_miles(GL, GN, lat[i], lon[i]) for i in range(len(w)))
k = np.unravel_index(tot.argmin(), tot.shape)
print("Center of gravity: %.2f, %.2f  mean miles %.1f" % (cog[0], cog[1], total_dist(cog) / W))
print("Best single site: %.2f, %.2f  mean miles %.1f" % (one.x[0], one.x[1], one.fun / W))
print("Grid check:       %.2f, %.2f  mean miles %.1f" % (GL[k], GN[k], tot[k] / W))


# =====================================================================
banner("Two centers, flat formula")
def flat_miles(lat1, lon1, lat2, lon2):
    return 69 * np.sqrt((lat2 - lat1) ** 2 + (lon2 - lon1) ** 2)

def total_dist2(p, dist=gc_miles):         # each city served by the nearer site
    return (w * np.minimum(dist(p[0], p[1], lat, lon), dist(p[2], p[3], lat, lon))).sum()

def multistart2(dist, n=40, seed=92):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        st = [rng.uniform(28, 46), rng.uniform(-122, -75), rng.uniform(28, 46), rng.uniform(-122, -75)]
        o = minimize(total_dist2, st, args=(dist,), method="Nelder-Mead", options={"maxiter": 4000})
        out.append(list(o.x) + [o.fun / W])
    out = np.array(out)
    return out[out[:, 4].argsort()]                # best start first

def annual(mean_miles):
    return mean_miles * W * 52 * 3.00

one_f = minimize(total_dist, cog, args=(flat_miles,), method="Nelder-Mead")
two = multistart2(flat_miles)
savings = annual(one_f.fun / W) - annual(two[0, 4])
print("Two sites: %.2f,%.2f and %.2f,%.2f  mean %.1f" % tuple(two[0]))
print("Annual trucking, one center:  $%.2fM" % (annual(one_f.fun / W) / 1e6))
print("Annual trucking, two centers: $%.2fM" % (annual(two[0, 4]) / 1e6))
print("Savings from a second center: $%.2fM  fixed cost $5.60M" % (savings / 1e6))
print("Net gain: $%.2fM" % ((savings - 5.6e6) / 1e6))


banner("Flat formula against great circle (What Went Wrong box)")
r = flat_miles(one.x[0], one.x[1], lat, lon) / gc_miles(one.x[0], one.x[1], lat, lon)
print("Flat over true distance from the best site: median %.2f, largest %.2f" % (np.median(r), r.max()))
print("New York to Los Angeles: flat %.0f miles, great circle %.0f miles"
      % (flat_miles(40.6667, -73.9333, 34.0167, -118.4167), gc_miles(40.6667, -73.9333, 34.0167, -118.4167)))

# =====================================================================
banner("Two centers, great circle")
one_gc = minimize(total_dist, cog, args=(gc_miles,), method="Nelder-Mead")
two_gc = multistart2(gc_miles)
savings_gc = annual(one_gc.fun / W) - annual(two_gc[0, 4])
rows = [("One center, per year", annual(one_f.fun / W), annual(one_gc.fun / W)),
        ("Two centers, per year", annual(two[0, 4]), annual(two_gc[0, 4])),
        ("Savings from second center", savings, savings_gc),
        ("Net gain after $5.6M cost", savings - 5.6e6, savings_gc - 5.6e6)]
money = lambda x: ("-$%.2fM" if x < 0 else "$%.2fM") % (abs(x) / 1e6)
print("%-28s %12s %14s" % ("", "flat formula", "great circle"))
for name, f, g in rows:
    print("%-28s %12s %14s" % (name, money(f), money(g)))


# =====================================================================
banner("Three centers")
def total_dist3(p):
    d = np.column_stack([gc_miles(p[2 * j], p[2 * j + 1], lat, lon) for j in range(3)])
    return (w * d.min(axis=1)).sum()


rng = np.random.default_rng(93)
three = []
for _ in range(40):
    st = np.column_stack([rng.uniform(28, 46, 3), rng.uniform(-122, -75, 3)]).ravel()
    o = minimize(total_dist3, st, method="Nelder-Mead", options={"maxiter": 6000})
    three.append(list(o.x) + [o.fun / W])
three = np.array(three)
print("Three centers, mean miles from 40 starts (rounded, count):")
print(pd.Series(np.round(three[:, 6]).astype(int)).value_counts().sort_index().to_frame().T
      .to_string(index=False))


# =====================================================================
banner("Location facts used in the prose")
print("Center of gravity to best site: %.1f miles; extra miles per truckload %.3f"
      % (gc_miles(cog[0], cog[1], one.x[0], one.x[1]), total_dist(cog) / W - one.fun / W))
tulsa = cities.loc[cities["city"] == "Tulsa", ["lat", "lon"]].values[0]
print("Best site to Tulsa: %.0f miles" % gc_miles(one.x[0], one.x[1], *tulsa))
print("grid points: %d" % tot.size)
print("Flat-earth site: %.2f, %.2f  flat mean %.1f  true mean %.1f  distance from best %.0f miles"
      % (one_f.x[0], one_f.x[1], one_f.fun / W, total_dist(one_f.x) / W,
         gc_miles(one.x[0], one.x[1], one_f.x[0], one_f.x[1])))
r = flat_miles(one.x[0], one.x[1], lat, lon) / gc_miles(one.x[0], one.x[1], lat, lon)
print("Flat/true distance ratio from the best site: min %.2f  median %.2f  max %.2f"
      % (r.min(), np.median(r), r.max()))
print("Test pair New York-Los Angeles: flat %.0f" % flat_miles(40.6667, -73.9333, 34.0167, -118.4167))
print("Great-circle two sites: %.2f,%.2f and %.2f,%.2f  mean %.1f" % tuple(two_gc[0]))
print("Great-circle starts within a mile of the best: %d of 40; worst %.1f"
      % ((np.abs(two_gc[:, 4] - two_gc[0, 4]) < 1).sum(), two_gc[:, 4].max()))
print("Flat starts within a mile of the best: %d of 40" % (np.abs(two[:, 4] - two[0, 4]) < 1).sum())
lou = cities.loc[cities["city"] == "Louisville", ["lat", "lon"]].values[0]
s2 = two_gc[0]
print("Eastern site to Louisville: %.0f miles" % min(gc_miles(s2[0], s2[1], *lou), gc_miles(s2[2], s2[3], *lou)))
b3 = three[three[:, 6].argmin()]
print("Best three: %.2f,%.2f  %.2f,%.2f  %.2f,%.2f  mean %.1f" % tuple(b3))
print("Starts reaching the best three-center answer (within half a mile): %d of 40; distinct stops %d"
      % ((np.abs(three[:, 6] - b3[6]) < 0.5).sum(), len(np.unique(np.round(three[:, 6])))))
print("Worst stop is %.0f%% above the best" % (100 * (three[:, 6].max() / b3[6] - 1)))
print("Third center saves $%.2fM a year" % ((annual(two_gc[0, 4]) - annual(b3[6])) / 1e6))
print("Eastern site to Parkersburg WV (39.27, -81.56): %.0f miles"
      % min(gc_miles(b3[2 * j], b3[2 * j + 1], 39.2667, -81.5615) for j in range(3)))

# Figure 15.1
fig, ax = plt.subplots(figsize=(8, 4.9), facecolor="white")
ax.scatter(lon, lat, s=w * 22, facecolor="0.8", edgecolor="0.3", linewidth=0.6, label="City (size = truckloads)")
ax.scatter(cog[1], cog[0], marker="x", s=90, color="black", linewidth=2, label="Center of gravity")
ax.scatter(one.x[1], one.x[0], marker="^", s=110, color="black", label="Best single site")
ax.scatter(one_f.x[1], one_f.x[0], marker="s", s=80, color="0.45", label="Flat-earth site")
ax.scatter([two_gc[0, 1], two_gc[0, 3]], [two_gc[0, 0], two_gc[0, 2]], marker="*", s=220,
           color="black", label="Best pair of sites")
ax.set_xlabel("Longitude", fontsize=14)
ax.set_ylabel("Latitude", fontsize=14)
ax.tick_params(labelsize=12)
ax.set_aspect(1 / np.cos(np.radians(38)))
ax.legend(fontsize=11, loc="lower left", frameon=True)
fig.tight_layout()
save_fig(fig, "figures/fig15_1_sites_py.png")


# =====================================================================
banner("Store choice (Huff)")
trips_df = pd.read_csv("data/huff_trips.csv")
stores = pd.read_csv("data/huff_stores.csv")
trips = trips_df[stores["store"]].to_numpy()
tx, ty = trips_df["x"].to_numpy(), trips_df["y"].to_numpy()

def dist_mat(s):
    d = np.sqrt((tx[:, None] - s["x"].to_numpy()) ** 2 + (ty[:, None] - s["y"].to_numpy()) ** 2)
    return np.maximum(d, 0.5)

def huff(s, D, alpha, lam):
    u = alpha * np.log(s["sqft"].to_numpy()) - lam * np.log(D)
    u = u - u.max(axis=1, keepdims=True)
    e = np.exp(u)
    return e / e.sum(axis=1, keepdims=True)

D = dist_mat(stores)

def negll(par):
    P = huff(stores, D, par[0], par[1])   # shares for every tract and store
    return -(trips * np.log(P)).sum()

fit = minimize(negll, [1, 1], method="L-BFGS-B", bounds=[(0.01, 5), (0.01, 5)])
se = np.sqrt(np.diag(np.linalg.inv(approx_hess(fit.x, negll))))
print("Estimated alpha %.3f (se %.3f), lambda %.3f (se %.3f); true 1.0 and 2.0"
      % (fit.x[0], se[0], fit.x[1], se[1]))

banner("New store scenarios")
new = pd.DataFrame({"store": ["Own: Millbrook (new)"], "x": [11], "y": [14], "sqft": [35], "own": [True]})
stores2 = pd.concat([stores, new], ignore_index=True)
D2 = dist_mat(stores2)
spend = trips_df["hh"].to_numpy() * 1200

def revenue(s, Dm, alpha, lam):
    return (huff(s, Dm, alpha, lam) * spend[:, None]).sum(axis=0)

def scenario(alpha, lam):
    before = revenue(stores, D, alpha, lam)
    after = revenue(stores2, D2, alpha, lam)
    own_gain = after[stores2["own"]].sum() - before[stores["own"]].sum()
    newrev = after[-1]
    return [newrev / 1e6, own_gain / 1e6, (newrev - own_gain) / 1e6, 100 * (newrev - own_gain) / newrev]

res = pd.DataFrame([scenario(1, 1), scenario(*fit.x), scenario(1.0, 2.0)],
                   index=["lambda = 1 (default)", "estimated", "true"],
                   columns=["new_store_sales", "net_gain_to_chain", "taken_from_own_stores", "pct_cannibalized"])
res["pct_cannibalized"] = res["pct_cannibalized"].round().astype(int)
print("New store, $ millions per year")
print(res.round(2).to_string())

banner("Northgate sales lost (shown after the scenarios)")
ng = (stores["store"] == "Own: Northgate").to_numpy()
for label, (al, la) in {"decay 1 (default)": (1, 1), "true decay 2": (1.0, 2.0)}.items():
    lost = revenue(stores, D, al, la)[ng].sum() - revenue(stores2, D2, al, la)[:len(stores)][ng].sum()
    print("Northgate sales lost to Millbrook, %s: $%.2fM" % (label, lost / 1e6))

banner("Store choice facts used in the prose")
def lost(alpha, lam):
    return (revenue(stores, D, alpha, lam) - revenue(stores2, D2, alpha, lam)[:-1]) / 1e6


print("Sales lost by each existing store ($M):")
print(pd.DataFrame([lost(1, 1), lost(1.0, 2.0)], index=["default", "true"], columns=stores["store"]).round(2).T)
P2t = huff(stores2, D2, 1.0, 2.0)[:, -1]
P2d = huff(stores2, D2, 1, 1)[:, -1]
print("Tracts with at least 30%% share for the new store: true %d, default %d"
      % ((P2t >= 0.30).sum(), (P2d >= 0.30).sum()))

# Figure 15.2: share of each tract's spending captured by the new store
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), facecolor="white", layout="constrained")
for ax, P, title in ((axes[0], P2t, "True decay (2.0)"), (axes[1], P2d, "Default decay (1.0)")):
    z = np.zeros((24, 24))
    z[(ty - 0.5).astype(int), (tx - 0.5).astype(int)] = P
    im = ax.pcolormesh(np.arange(25), np.arange(25), z, cmap="Greys", vmin=0, vmax=1)
    own = stores2["own"].to_numpy()
    ax.scatter(stores2["x"][own], stores2["y"][own], marker="o", s=70, color="white", edgecolor="black", zorder=3)
    ax.scatter(stores2["x"][~own], stores2["y"][~own], marker="^", s=80, color="white", edgecolor="black", zorder=3)
    ax.annotate("new", (11, 14), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=12,
                color="black", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))
    ax.set_title(title, fontsize=13)
    ax.set_aspect("equal")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.tick_params(labelsize=11)
cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
cb.set_label("Share captured by the new store", fontsize=12)
cb.ax.tick_params(labelsize=11)
save_fig(fig, "figures/fig15_2_huff_py.png")


# =====================================================================
banner("Routing: nearest neighbor")
rt = pd.read_csv("data/route_stops.csv")
names = rt["city"].tolist()
D = gc_miles(rt["lat"].values[:, None], rt["lon"].values[:, None],
             rt["lat"].values[None, :], rt["lon"].values[None, :])   # miles between every pair

def tour_len(t, D):                        # length of the loop, back to the start
    return sum(D[t[i], t[(i + 1) % len(t)]] for i in range(len(t)))

def nearest_neighbor(D, start=0):
    t, left = [start], [j for j in range(len(D)) if j != start]
    while left:
        nxt = min(left, key=lambda j: D[t[-1], j])
        t.append(nxt)
        left.remove(nxt)
    return t

nn = nearest_neighbor(D)
print("Nearest neighbor: %.0f miles\n  %s" % (tour_len(nn, D), " > ".join(names[i] for i in nn)))
n = len(rt)


banner("Routing: 2-opt and exact")
def two_opt(t, D):                         # reverse a stretch whenever that shortens the loop
    t, improved = list(t), True
    while improved:
        improved = False
        for i in range(1, len(t) - 1):
            for k in range(i + 1, len(t)):
                a, b, c, d = t[i - 1], t[i], t[k], t[(k + 1) % len(t)]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
                    t[i:k + 1] = t[i:k + 1][::-1]
                    improved = True
    return t

def held_karp(D):                          # exact shortest loop, built up over subsets of cities
    m = len(D)
    C = {(1 << k, k): (D[0, k], 0) for k in range(1, m)}
    for bits in range(2, 1 << m, 2):       # every set of cities other than home, smaller sets first
        ks = [k for k in range(1, m) if bits >> k & 1]
        for k in ks if len(ks) > 1 else []:
            prev = bits & ~(1 << k)
            C[(bits, k)] = min((C[(prev, j)][0] + D[j, k], j) for j in ks if j != k)
    full = sum(1 << k for k in range(1, m))
    length, last = min((C[(full, k)][0] + D[k, 0], k) for k in range(1, m))
    tour, bits = [], full
    while last != 0:
        tour.append(last)
        bits, last = bits & ~(1 << last), C[(bits, last)][1]
    return length, [0] + tour[::-1]

nn2 = two_opt(nn, D)
ex_len, ex_tour = held_karp(D)
print("Nearest neighbor + 2-opt: %.0f miles\n  %s" % (tour_len(nn2, D), " > ".join(names[i] for i in nn2)))
print("Exact (Held-Karp): %.0f miles\n  %s" % (ex_len, " > ".join(names[i] for i in ex_tour)))
print("Nearest neighbor is %.1f%% longer than the shortest tour (%.0f miles)"
      % (100 * (tour_len(nn, D) / ex_len - 1), tour_len(nn, D) - ex_len))

banner("Routing facts used in the prose")
rng = np.random.default_rng(94)
ms = np.array([tour_len(two_opt([0] + list(rng.permutation(np.arange(1, n))), D), D) for _ in range(20)])
print("2-opt from 20 random tours: best %.0f  worst %.0f  reaching best %d of 20"
      % (ms.min(), ms.max(), (np.abs(ms - ex_len) < 0.5).sum()))
D49 = gc_miles(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
rng = np.random.default_rng(95)
len49 = np.array([tour_len(two_opt([0] + list(rng.permutation(np.arange(1, len(lat)))), D49), D49)
                  for _ in range(30)])
print("49 cities, 2-opt from 30 random tours: best %.0f  median %.0f  worst %.0f  distinct answers %d"
      % (len49.min(), np.median(len49), len49.max(), len(np.unique(np.round(len49)))))
t0 = time.time()
held_karp(D)
print("Held-Karp on 13 cities: %.1f seconds" % (time.time() - t0))

# Figure 15.3
label_pos = {"Louisville": (-5, 6, "right"), "Lexington": (5, 6, "left"), "Charlotte": (6, -14, "left"),
             "Atlanta": (0, -17, "center"), "Columbus": (7, -3, "left"), "Cleveland": (7, -3, "left"),
             "Indianapolis": (-7, -3, "right"), "New Orleans": (0, -18, "center"), "Memphis": (-6, 6, "right")}
fig, axes = plt.subplots(1, 2, figsize=(8, 5.2), facecolor="white", sharey=True, layout="constrained")
for ax, t, title in ((axes[0], nn, "Nearest neighbor (%s miles)" % format(round(tour_len(nn, D)), ",")),
                     (axes[1], ex_tour, "Shortest tour (%s miles)" % format(round(ex_len), ","))):
    tt = list(t) + [t[0]]
    ax.plot(rt["lon"].values[tt], rt["lat"].values[tt], color="black", linewidth=1.5)
    ax.scatter(rt["lon"], rt["lat"], s=30, color="black", zorder=3)
    for i, nm in enumerate(names):
        dx, dy, ha = label_pos.get(nm, (0, 8, "center"))
        ax.annotate(nm, (rt["lon"][i], rt["lat"][i]), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=10)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Longitude", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.set_xlim(-93.5, -76)
    ax.set_ylim(28.8, 43.3)
    ax.set_aspect(1 / np.cos(np.radians(36)))
axes[0].set_ylabel("Latitude", fontsize=13)
save_fig(fig, "figures/fig15_3_tours_py.png")
Dr = D


# =====================================================================
banner("Table 15.1: four account-months")
calls = pd.read_csv("data/call_history.csv")
print(calls[((calls["account"] == "Harbor Grill Group") & calls["month"].isin([6, 12])) |
      ((calls["account"] == "Tallow and Rye") & calls["month"].isin([13, 14]))])

banner("Response curves")
hist = pd.read_csv("data/call_history.csv")
accts = list(dict.fromkeys(hist["account"]))      # account names in file order

def resp(k, low, high, shape, half):
    return low + (high - low) * k ** shape / (half + k ** shape)

def fit_one(d):
    start = [d["margin"].min(), d["margin"].max() * 1.05, 1.5, 5]
    p, _ = curve_fit(resp, d["calls"], d["margin"], p0=start,
                     bounds=([0, 0, 0.3, 0.05], [1e6, 1e6, 5, 500]))
    return p

est = pd.DataFrame([fit_one(hist[hist["account"] == a]) for a in accts],
                   index=accts, columns=["low", "high", "shape", "half"])
print(est.round(2).to_string())

# =====================================================================
banner("Call allocation: by average margin per call")
g = hist.groupby("account", sort=False)
avg_per_call = g["margin"].sum() / g["calls"].sum()   # total margin over total calls
share = avg_per_call / avg_per_call.sum()             # calls in proportion to margin per call
plan_avg = np.minimum(10, np.floor(share.to_numpy() * 40)).astype(int)
while plan_avg.sum() < 40:                            # hand out the remaining calls
    gap = np.where(plan_avg < 10, share.to_numpy() * 40 - plan_avg, -np.inf)
    plan_avg[gap.argmax()] += 1

banner("Call allocation: four plans scored")
truth = pd.read_csv("data/accounts_truth.csv").set_index("account")
ks = np.arange(11.0)
pred = pd.DataFrame({a: resp(ks, *est.loc[a]) for a in accts})                  # fitted margin, 0..10 calls
tru = pd.DataFrame({a: resp(ks, *truth.loc[a, ["low", "high", "shape", "half"]]) for a in accts})  # true

def best_plan(tab, budget, kmax=10):
    # dynamic programming: best margin for the first j accounts at every budget
    tab = np.asarray(tab)
    m = tab.shape[1]
    V = np.zeros(budget + 1)
    choice = np.zeros((m, budget + 1), int)
    for j in range(m):
        newV = np.full(budget + 1, -np.inf)
        for b in range(budget + 1):
            for k in range(min(kmax, b) + 1):
                v = tab[k, j] + V[b - k]
                if v > newV[b]:
                    newV[b], choice[j, b] = v, k
        V = newV
    plan, b = [0] * m, budget
    for j in range(m - 1, -1, -1):
        plan[j] = int(choice[j, b])
        b -= plan[j]
    return plan

def value(plan, tab):                                  # total margin of a plan
    tab = np.asarray(tab)
    return sum(tab[plan[j], j] for j in range(len(plan)))

plan_est = best_plan(pred, 40)
plan_true = best_plan(tru, 40)
base = value([0] * 10, tru)
plans = {"even": [4] * 10, "by_average": list(plan_avg), "marginal": plan_est, "true_best": plan_true}
print(pd.DataFrame({"account": accts, "avg_per_call": avg_per_call.round().astype(int).values, **plans})
      .to_string(index=False))
for nm, p in plans.items():
    print("%-10s calls %2d  true margin $%s  margin from calls $%s"
          % (nm, sum(p), format(round(value(p, tru)), ","), format(round(value(p, tru) - base), ",")))

banner("Response facts used in the prose")
for a in ["Pinecrest Hotel", "Union Hospital Cafeteria"]:
    print("%s: largest gap fitted vs true, 0-8 calls $%.0f; 0-10 calls $%.0f; true range 0-8 $%.0f"
          % (a, (pred[a] - tru[a]).abs()[:9].max(), (pred[a] - tru[a]).abs().max(),
             tru[a][8] - tru[a][0]))
print("Tallow and Rye margin at 8 calls: fitted $%.0f, true $%.0f"
      % (pred["Tallow and Rye"][8], tru["Tallow and Rye"][8]))

# Figure 15.4
pick = ["Harbor Grill Group", "Tallow and Rye", "Bayside Catering"]
fig, axes = plt.subplots(1, 3, figsize=(8, 3.6), facecolor="white")
for ax, a in zip(axes, pick):
    ax.plot(ks, tru[a], "-o", color="black", markersize=4, linewidth=1.8, label="True")
    ax.plot(ks, pred[a], "--o", color="0.5", markersize=4, linewidth=1.8, label="Estimated")
    ax.set_title(a, fontsize=12)
    ax.set_xlabel("Calls per month", fontsize=12)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.yaxis.set_major_formatter(commas)
    ax.tick_params(labelsize=10)
axes[0].set_ylabel("Monthly gross margin ($)", fontsize=12)
axes[0].legend(fontsize=10, loc="lower right")
fig.tight_layout()
save_fig(fig, "figures/fig15_4_response_py.png")


banner("Allocation facts used in the prose")
def marginal_check(tab, plan):
    tab = np.asarray(tab)
    last = [tab[p, j] - tab[p - 1, j] if p > 0 else np.nan for j, p in enumerate(plan)]
    nxt = [tab[p + 1, j] - tab[p, j] if p < 10 else np.nan for j, p in enumerate(plan)]
    return pd.DataFrame({"account": accts, "calls": plan, "last_call": np.round(last),
                         "next_call": np.round(nxt)})


print(marginal_check(pred, plan_est).to_string(index=False))


def greedy_plan(tab, budget, kmax=10):
    tab = np.asarray(tab)
    plan = [0] * tab.shape[1]
    for _ in range(budget):
        gain = [tab[p + 1, j] - tab[p, j] if p < kmax else -np.inf for j, p in enumerate(plan)]
        plan[int(np.argmax(gain))] += 1
    return plan


plan_g = greedy_plan(pred, 40)
print("Greedy plan:", plan_g, " predicted margin from calls $%s  true $%s"
      % (format(round(value(plan_g, pred) - value([0] * 10, pred)), ","),
         format(round(value(plan_g, tru) - base), ",")))
print("Lantern Noodle Bar predicted marginal calls 1-6:", np.round(np.diff(pred["Lantern Noodle Bar"])[:6]))
print("Difference marginal vs average plan per year: $%s"
      % format(round(12 * (value(plan_est, tru) - value(list(plan_avg), tru))), ","))


# =====================================================================
banner("Territories")
u = pd.read_csv("data/counties.csv")
K = 4
pos = {(c, r): i for i, (c, r) in enumerate(zip(u["col"], u["row"]))}
nb = [[pos[(c + dc, r + dr)] for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (c + dc, r + dr) in pos]
      for c, r in zip(u["col"], u["row"])]          # neighbors of each county on the grid

def connected(ids):                                 # True if the counties form one piece
    ids = set(ids)
    seen = frontier = {min(ids)} if ids else set()
    while frontier:
        frontier = {j for i in frontier for j in nb[i] if j in ids and j not in seen}
        seen = seen | frontier
    return len(seen) == len(ids)

def loads(a):                                       # hours in each territory
    return np.array([u["hours"][a == k].sum() for k in range(1, K + 1)])

def summary(a):
    rows = {"T%d" % k: [(a == k).sum(), u["hours"][a == k].sum(), u["potential"][a == k].sum() / 1e3,
                        int(connected(np.flatnonzero(a == k)))] for k in range(1, K + 1)}
    return pd.DataFrame(rows, index=["counties", "hours", "potential", "contiguous"]).round(0).astype(int)

a0 = u["block"].to_numpy()                          # the four location-based blocks
a = a0.copy()
while True:
    hi = loads(a).argmax() + 1                      # the heaviest territory
    best, best_range = None, np.ptp(loads(a))
    for i in np.flatnonzero(a == hi):                     # counties in the heaviest territory
        for k in set(a[nb[i]]) - {hi}:                    # neighboring territories
            b = a.copy()
            b[i] = k
            if not connected(np.flatnonzero(b == hi)):    # keep the territory in one piece
                continue
            if np.ptp(loads(b)) < best_range - 1e-9:      # keep the move that narrows the range most
                best, best_range = b, np.ptp(loads(b))
    if best is None:
        break
    a = best
print("After balancing workload with contiguous moves")
print(summary(a).to_string())
print("\nWorkload range: blocks %.0f hours, balanced %.0f hours (total %.0f, %.0f per rep if equal)"
      % (np.ptp(loads(a0)), np.ptp(loads(a)), u["hours"].sum(), u["hours"].sum() / K))

banner("Territory facts used in the prose")
print("Location-based blocks")
print(summary(a0).to_string())

# Figure 15.5: territories by location only and after balancing, hours in each county
shades = np.array([0.93, 0.80, 0.67, 0.54])
fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), facecolor="white", layout="constrained")
for ax, asg, title in ((axes[0], a0, "Location only"), (axes[1], a, "Balanced workload")):
    z = np.zeros((10, 12))
    z[u["row"] - 1, u["col"] - 1] = shades[asg - 1]
    ax.imshow(z, cmap="gray", vmin=0, vmax=1, origin="lower", extent=(0.5, 12.5, 0.5, 10.5))
    for c, r_, h in zip(u["col"], u["row"], u["hours"]):
        ax.text(c, r_, "%d" % round(h), ha="center", va="center", fontsize=7.5)
    ax.set_title(title, fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
save_fig(fig, "figures/fig15_5_territories_py.png")
old = pd.read_csv("data/territories.csv")
print("Balanced assignment identical to R's:", bool((old["balanced"].to_numpy() == a).all()))


# =====================================================================
banner("Sales force size")
acc = pd.read_csv("data/salesforce_accounts.csv")
lift, half = acc["lift"].to_numpy(), acc["half"].to_numpy()
n_acc, max_calls = len(acc), 12

def gain(k, j):
    return lift[j] * k / (half[j] + k)          # concave response to calls

def alloc_margin(budget):
    k = np.zeros(n_acc, int)
    total = 0.0
    nextgain = gain(1, np.arange(n_acc)) - gain(0, np.arange(n_acc))
    for _ in range(budget):
        j = nextgain.argmax()
        if nextgain[j] <= 0:
            break
        total += nextgain[j]
        k[j] += 1
        nextgain[j] = -np.inf if k[j] >= max_calls else gain(k[j] + 1, j) - gain(k[j], j)
    return total

size = pd.DataFrame({"reps": range(25)})
size["margin_from_calls"] = [alloc_margin(r * 80) for r in size["reps"]]
size["marginal_rep"] = size["margin_from_calls"].diff()
size["average_per_rep"] = size["margin_from_calls"] / size["reps"]
size["profit"] = size["margin_from_calls"] - 14000 * size["reps"]
print(size[size["reps"].isin([6, 7, 8, 9, 10, 11, 12, 24])].round().astype(int).to_string(index=False))
old = pd.read_csv("data/salesforce_size.csv")
print("Max abs difference from R's table: %.6f" % (size["margin_from_calls"] - old["margin_from_calls"]).abs().max())


# =====================================================================
banner("Quota timing: totals (What Went Wrong box)")
d = pd.read_csv("data/quota_orders.csv")
qe = d[d["quarter_end"]].groupby("year")["orders"].sum()
tot = d.groupby("year")[["orders", "discounts"]].sum()
print("Quarter-end months: year 1 $%.2fM, year 2 $%.2fM, change %+.1f%%"
      % (qe[1] / 1e6, qe[2] / 1e6, 100 * (qe[2] / qe[1] - 1)))
print("All orders: change %+.1f%%; extra discounts $%.2fM"
      % (100 * (tot.orders[2] / tot.orders[1] - 1), (tot.discounts[2] - tot.discounts[1]) / 1e6))
# the simulation's underlying growth: 0.4 percent a month on the same seasonal pattern each year
season = np.tile([0.92, 0.95, 1.04, 1.00, 1.02, 1.05, 0.97, 0.96, 1.03, 1.01, 0.99, 1.06], 2)
trend = (1 + 0.004 * np.arange(24)) * season
print("Underlying growth alone: %+.1f%%" % (100 * (trend[12:].sum() / trend[:12].sum() - 1)))

banner("Quota timing: by month")
d = pd.read_csv("data/quota_orders.csv")
bymonth = d.pivot_table(index="month_of_year", columns="year", values="orders", aggfunc="sum")
table = pd.DataFrame({"month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                      "year1": (bymonth[1] / 1e3).round().astype(int).values,
                      "year2": (bymonth[2] / 1e3).round().astype(int).values,
                      "change_pct": (100 * (bymonth[2] / bymonth[1] - 1)).round(1).values})
print(table.to_string(index=False))

banner("Quota timing: quarter-end months")
qe = d[d["quarter_end"]].groupby("year")["orders"].sum()
print("Quarter-end months: year 1 $%.2fM, year 2 $%.2fM, change %+.1f%%"
      % (qe[1] / 1e6, qe[2] / 1e6, 100 * (qe[2] / qe[1] - 1)))
tot = d.groupby("year")[["orders", "discounts"]].sum()
print("All orders: year 1 $%.2fM, year 2 $%.2fM, change %+.1f%%; extra discounts $%.2fM"
      % (tot.orders[1] / 1e6, tot.orders[2] / 1e6, 100 * (tot.orders[2] / tot.orders[1] - 1),
         (tot.discounts[2] - tot.discounts[1]) / 1e6))

# Figure 15.6: change in orders by month, quarter-end months dark
total_change = 100 * (tot.orders[2] / tot.orders[1] - 1)
fig, ax = plt.subplots(figsize=(8, 4.4), facecolor="white")
qend = np.arange(1, 13) % 3 == 0
ax.bar(np.arange(1, 13), table["change_pct"], width=0.55, color=np.where(qend, "0.2", "0.68"))
ax.axhline(0, color="black", linewidth=1)
ax.axhline(total_change, color="black", linewidth=1.2, linestyle="--")
ax.text(4.5, total_change + 0.5, "All orders %+.1f%%" % total_change, ha="center", va="bottom", fontsize=12)
ax.set_xticks(np.arange(1, 13))
ax.set_xticklabels(table["month"], fontsize=12)
ax.set_ylabel("Change from year 1 (percent)", fontsize=13)
ax.tick_params(axis="y", labelsize=12)
ax.set_xlim(0.4, 12.6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
save_fig(fig, "figures/fig15_6_quota_py.png")


# =====================================================================
banner("Lead scoring")
leads = pd.read_csv("data/leads.csv")
train = leads[leads["arrival"] <= 18]
test = leads[leads["arrival"] > 18]
m_leak = smf.logit("won ~ np.log(employees) + fit_industry + web_visits + contacts + C(source) + meetings",
                   data=train).fit(disp=0)
m_clean = smf.logit("won ~ np.log(employees) + fit_industry + web_visits + contacts + C(source)",
                    data=train).fit(disp=0)
test_new = test.assign(meetings=0)                 # a lead on the day it arrives
p_leak_new = m_leak.predict(test_new)

banner("Lead scoring: comparison")
def auc(p, y):                       # share of winner-loser pairs ranked in the right order
    r = pd.Series(np.asarray(p)).rank().to_numpy()
    y = np.asarray(y)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def top_decile(p, y):                # win rate among the top tenth of scores
    p, y = np.asarray(p), np.asarray(y)
    return y[p >= np.quantile(p, 0.9)].mean()

def accuracy(p, y):                  # share classified correctly at a 0.5 cutoff
    return ((np.asarray(p) >= 0.5) == (np.asarray(y) == 1)).mean()

y = test["won"]
scores = {"with meetings, judged on finished records": m_leak.predict(test),
          "with meetings, used on arriving leads": p_leak_new,
          "without meetings": m_clean.predict(test),
          "true probabilities": test["p_true"]}
res = pd.DataFrame([[nm, round(auc(p, y), 3), round(100 * accuracy(p, y), 1), round(100 * np.mean(p), 1),
                     round(100 * top_decile(p, y), 1)] for nm, p in scores.items()],
                   columns=["model", "auc", "accuracy_pct", "mean_score_pct", "top_decile_win_pct"])
print("Overall win rate among later leads: %.1f%%" % (100 * y.mean()))
print("Expected wins from 1,000 arriving leads: leaked model %.0f, clean model %.0f, truth %.0f"
      % (1000 * p_leak_new.mean(), 1000 * scores["without meetings"].mean(), 1000 * test["p_true"].mean()))
print(res.to_string(index=False))

banner("Lead facts used in the prose")
print("Leads with more than one contact: %.0f%%" % (100 * (leads["contacts"] > 1).mean()))


banner("Python numbers in Table 15.2 stated earlier only in prose")
print("Two-center starts within a mile of the best: %d of 40" % (np.abs(two_gc[:, 4] - two_gc[0, 4]) < 1).sum())
rng = np.random.default_rng(94)
ms = [tour_len(two_opt([0] + list(rng.permutation(np.arange(1, len(D)))), D), D) for _ in range(20)]
print("2-opt from 20 random tours reaching %.0f miles: %d" % (ex_len, (np.abs(np.array(ms) - ex_len) < 0.5).sum()))
print("Tallow and Rye at 8 calls, fitted curve: $%.0f" % resp(8, *est.loc["Tallow and Rye"]))

# =====================================================================
banner("Exercise checks and careless versions (for the R comparison)")
print("Highest per million residents (exercise 1):")
print(cov.sort_values("per_million", ascending=False)[cols].head(4).to_string(index=False, float_format="%.3f"))

# swapped latitude and longitude in the objective (planted-error exercise 4)
swap = minimize(lambda p: (cities["truckloads"] * gc_miles(p[1], p[0], cities["lon"], cities["lat"])).sum(),
                cog, method="Nelder-Mead")
print("Swapped arguments: site %.2f, %.2f  reported mean %.1f  true mean there %.1f"
      % (swap.x[0], swap.x[1], swap.fun / W, total_dist(swap.x) / W))


def gc_miles_degrees_slip(lat1, lon1, lat2, lon2):
    # latitudes passed to cos() in degrees, which expects radians
    r = np.pi / 180
    a = (np.sin((lat2 - lat1) * r / 2) ** 2 +
         np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) * r / 2) ** 2)
    return 2 * 3958.8 * np.arcsin(np.minimum(1, np.sqrt(a)))


with np.errstate(invalid="ignore"):
    slip = minimize(total_dist, cog, args=(gc_miles_degrees_slip,), method="Nelder-Mead")
    nan_share = np.isnan(gc_miles_degrees_slip(cog[0], cog[1], lat, lon)).mean()
print("Degrees slip: returned %.2f, %.2f (start %.2f, %.2f)  value %s  success=%s  nit=%d  message: %s"
      % (slip.x[0], slip.x[1], cog[0], cog[1], slip.fun, slip.success, slip.nit, slip.message))
print("Share of cities with nan distance at the start: %.2f" % nan_share)

# Memphis as home (exercise 6)
mi = names.index("Memphis")
order = [mi] + [i for i in range(n) if i != mi]
Dm = Dr[np.ix_(order, order)]
nnm = nearest_neighbor(Dm)
print("Memphis home: NN %.0f  NN+2opt %.0f  exact %.0f"
      % (tour_len(nnm, Dm), tour_len(two_opt(nnm, Dm), Dm), held_karp(Dm)[0]))

# second territory, 30 calls (exercise 8)
ex = pd.read_csv("data/exercise_call_history.csv")
eacc = list(dict.fromkeys(ex["account"]))
eest = pd.DataFrame([fit_one(ex[ex["account"] == a]) for a in eacc], index=eacc,
                    columns=["low", "high", "shape", "half"])
print(eest.round(2).to_string())

# curve fit with no starting values or bounds (planted-error exercise 10 and the R comparison)
d_tr = hist[hist["account"] == "Tallow and Rye"]
p_def, _ = curve_fit(resp, d_tr["calls"], d_tr["margin"])
print("Tallow and Rye with no starting values:", np.round(p_def, 2),
      " predicted at 0,1,2,8 calls:", [round(resp(k, *p_def)) for k in (0.0, 1.0, 2.0, 8.0)])
pred_bad = pred.copy()
with np.errstate(all="ignore"):
    pred_bad["Tallow and Rye"] = resp(ks, *p_def)
plan_bad = best_plan(pred_bad, 40)
print("Plan with that curve:", plan_bad, " true margin from calls $%.0f (vs $%.0f)"
      % (value(plan_bad, tru) - base, value(plan_est, tru) - base))
d_e = ex[ex["account"] == "Account E"]
p_e, _ = curve_fit(resp, d_e["calls"], d_e["margin"])
print("Account E with no starting values:", np.round(p_e, 2),
      " predicted at 2,5,8:", [round(resp(k, *p_e)) for k in (2.0, 5.0, 8.0)],
      " with starts:", [round(resp(k, *eest.loc["Account E"])) for k in (2.0, 5.0, 8.0)])

# at least two calls per account (exercise 11)
tab2 = pred.to_numpy().copy()
tab2[:2, :] = -1e9
p2 = best_plan(tab2, 40)
print("Minimum two calls:", p2, " true margin from calls $%.0f" % (value(p2, tru) - base))

# pooled curve over all 240 rows (planted-error exercise 16)
st = [hist["margin"].min(), hist["margin"].max(), 1.5, 5]
pp, _ = curve_fit(resp, hist["calls"], hist["margin"], p0=st, bounds=([0, 0, 0.3, 0.05], [1e6, 1e6, 5, 500]))
print("Pooled curve:", np.round(pp, 2), " predicted 0..8:", np.round(resp(np.arange(9.0), *pp)))
