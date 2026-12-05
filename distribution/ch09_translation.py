# Chapter 9: the same analyses in Python. Run from inside the ch09 folder.
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, curve_fit

cities = pd.read_csv("data/cities.csv")
lat, lon, w = cities["lat"].values, cities["lon"].values, cities["truckloads"].values
W = w.sum()

def gc_miles(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = (np.sin((lat2 - lat1) * r / 2) ** 2 +
         np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2)
    return 2 * 3958.8 * np.arcsin(np.minimum(1, np.sqrt(a)))

def gc_miles_degrees_bug(lat1, lon1, lat2, lon2):
    # first translation: converts the differences to radians but passes
    # degrees to np.cos, which expects radians
    r = np.pi / 180
    a = (np.sin((lat2 - lat1) * r / 2) ** 2 +
         np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) * r / 2) ** 2)
    return 2 * 3958.8 * np.arcsin(np.minimum(1, np.sqrt(a)))

def total(p, dist):
    return (w * dist(p[0], p[1], lat, lon)).sum()

cog = np.array([(w * lat).sum() / W, (w * lon).sum() / W])
res = minimize(total, cog, args=(gc_miles,))                 # default method: BFGS
res_nm = minimize(total, cog, args=(gc_miles,), method="Nelder-Mead")
res_bug = minimize(total, cog, args=(gc_miles_degrees_bug,))
print("Python default (%s): %.2f, %.2f  mean %.1f  success=%s" %
      ("BFGS", res.x[0], res.x[1], res.fun / W, res.success))
print("Python Nelder-Mead:  %.2f, %.2f  mean %.1f" % (res_nm.x[0], res_nm.x[1], res_nm.fun / W))
print("Degrees bug:         %.2f, %.2f  reported mean %.1f  true mean %.1f" %
      (res_bug.x[0], res_bug.x[1], res_bug.fun / W, total(res_bug.x, gc_miles) / W))

# ---- tour: nearest neighbor and 2-opt ----
rt = pd.read_csv("data/route_stops.csv")
n = len(rt)
D = gc_miles(rt["lat"].values[:, None], rt["lon"].values[:, None],
             rt["lat"].values[None, :], rt["lon"].values[None, :])
def tour_len(t):
    return sum(D[t[i], t[(i + 1) % len(t)]] for i in range(len(t)))
def nearest_neighbor(start=0):
    t, left = [start], set(range(n)) - {start}
    while left:
        nxt = min(left, key=lambda j: D[t[-1], j]); t.append(nxt); left.remove(nxt)
    return t
def two_opt(t):
    t = list(t); improved = True
    while improved:
        improved = False
        for i in range(1, len(t) - 1):
            for k in range(i + 1, len(t)):
                a, b, c = t[i - 1], t[i], t[k]
                d = t[0] if k == len(t) - 1 else t[k + 1]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
                    t[i:k + 1] = t[i:k + 1][::-1]; improved = True
    return t
nn = nearest_neighbor()
print("Tour: nearest neighbor %.0f  after 2-opt %.0f" % (tour_len(nn), tour_len(two_opt(nn))))

# ---- response curve for one S-shaped account ----
hist = pd.read_csv("data/call_history.csv")
d = hist[hist["account"] == "Tallow and Rye"]
def resp(k, low, high, shape, half):
    return low + (high - low) * k ** shape / (half + k ** shape)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        p_default, _ = curve_fit(resp, d["calls"], d["margin"])        # default start: all 1
        print("curve_fit default start:", np.round(p_default, 2))
    except Exception as e:
        print("curve_fit default start failed:", type(e).__name__, str(e)[:80])
    p0 = [d["margin"].min(), d["margin"].max() * 1.05, 1.5, 5]
    p_good, _ = curve_fit(resp, d["calls"], d["margin"], p0=p0,
                          bounds=([0, 0, 0.3, 0.05], [1e6, 1e6, 5, 500]))
print("curve_fit with R's start and bounds:", np.round(p_good, 2))

print("Degrees bug optimizer: success=%s  nit=%s  message=%s" % (res_bug.success, res_bug.nit, res_bug.message))
nan_share = np.isnan(gc_miles_degrees_bug(cog[0], cog[1], lat, lon)).mean()
print("Share of cities whose bug distance from the start is nan: %.2f" % nan_share)
tr = pd.read_csv("data/accounts_truth.csv").set_index("account").loc["Tallow and Rye"]
for k in (2, 4, 8):
    print("k=%d  true %.0f  default-start fit %.0f  good fit %.0f" %
          (k, resp(k, tr["low"], tr["high"], tr["shape"], tr["half"]), resp(k, *p_default), resp(k, *p_good)))

# ---- what the default-start fit does to the call plan ----
truth = pd.read_csv("data/accounts_truth.csv")
accts = list(truth["account"])
ks = np.arange(11)
def fit(acc, p0=None, bounded=True):
    dd = hist[hist["account"] == acc]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if p0 is None:
            p, _ = curve_fit(resp, dd["calls"], dd["margin"])
        else:
            p, _ = curve_fit(resp, dd["calls"], dd["margin"], p0=p0,
                             bounds=([0, 0, 0.3, 0.05], [1e6, 1e6, 5, 500]))
    return p
def start(acc):
    dd = hist[hist["account"] == acc]
    return [dd["margin"].min(), dd["margin"].max() * 1.05, 1.5, 5]
def table(params):
    with np.errstate(all="ignore"):
        cols = [resp(ks.astype(float), *p) for p in params]
    return np.nan_to_num(np.column_stack(cols), nan=0.0)
def best_plan(tab, budget=40):
    m = tab.shape[1]; V = np.zeros(budget + 1); choice = []
    for j in range(m):
        newV = np.full(budget + 1, -np.inf); ch = np.zeros(budget + 1, int)
        for b in range(budget + 1):
            for k in range(min(10, b) + 1):
                v = tab[k, j] + V[b - k]
                if v > newV[b]: newV[b], ch[b] = v, k
        V = newV; choice.append(ch)
    plan, b = [0] * m, budget
    for j in range(m - 1, -1, -1):
        plan[j] = choice[j][b]; b -= plan[j]
    return [int(x) for x in plan]
tru = np.column_stack([resp(ks.astype(float), *truth.loc[j, ["low", "high", "shape", "half"]]) for j in range(len(accts))])
good = [fit(a, start(a)) for a in accts]
bad = list(good); bad[accts.index("Tallow and Rye")] = fit("Tallow and Rye")
for name, params in (("good starts", good), ("default start for Tallow and Rye", bad)):
    plan = best_plan(table(params))
    gain = sum(tru[plan[j], j] for j in range(len(plan))) - tru[0].sum()
    print("%s: plan %s  true margin from calls %.0f" % (name, plan, gain))
