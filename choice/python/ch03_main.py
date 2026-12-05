# ch03_main.py
# Chapter 3, How Do Customers Choose? Main analysis in Python.
# Run from inside the choice folder:  python3 python/ch03_main.py
# Blocks marked "# === doc:" are the code shown in the chapter, in order; run on
# their own, one after another, they print exactly the chapter's output.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Decision rules on one shelf
# ---------------------------------------------------------------------------
print("=" * 70); print("Decision rules"); print("=" * 70)
# === doc: decision rules
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize

shelf = pd.DataFrame({"product": ["A", "B", "C", "D", "E"], "taste": [8, 9, 6, 7, 9],
                      "price": [3.29, 3.99, 2.49, 2.99, 3.49], "sugar_g": [6, 14, 4, 9, 11],
                      "caffeine": [150, 200, 120, 180, 210]})   # Table 3.1
score = (1.0 * shelf.taste - 2.0 * shelf.price - 0.15 * shelf.sugar_g
         + 0.01 * shelf.caffeine)
print("Compensatory scores:", *score.round(2), " choice:", shelf["product"][score.idxmax()])
ok = (shelf.taste >= 7) & (shelf.price <= 3.50) & (shelf.sugar_g <= 10)
print("Conjunctive acceptable set:", *shelf["product"][ok])
lex = shelf.sort_values(["taste", "price"], ascending=[False, True])
print("Lexicographic choice:", lex["product"].iloc[0])
# === end

# === doc: elimination by aspects
# elimination by aspects: draw an aspect by weight, drop products that lack it
aspects = {"tasty": shelf.taste >= 8, "cheap": shelf.price <= 3.00,
           "low_sugar": shelf.sugar_g <= 8, "strong": shelf.caffeine >= 180}
w = {"tasty": 0.4, "cheap": 0.3, "low_sugar": 0.2, "strong": 0.1}
rng = np.random.default_rng(3101)

def eba_once():
    alive = np.ones(len(shelf), bool); left = list(w)
    while alive.sum() > 1 and left:
        p = np.array([w[a] for a in left])
        a = rng.choice(left, p=p / p.sum()); left.remove(a)
        keep = alive & aspects[a].to_numpy()
        if keep.any():
            alive = keep
    return rng.choice(np.flatnonzero(alive))

picks = shelf["product"].to_numpy()[[eba_once() for _ in range(20000)]]
print("Elimination by aspects, choice probabilities:")
print(pd.Series(picks).value_counts(normalize=True).reindex(shelf["product"]).round(3)
      .to_frame("share").T.to_string(index=False))
# === end

# Exact elimination-by-aspects probabilities: follow every order of aspect draws
def eba_exact(alive, left, prob, out):
    if alive.sum() <= 1 or not left:
        idx = np.flatnonzero(alive); out[idx] += prob / len(idx); return
    tot = sum(w[a] for a in left)
    for a in left:
        keep = alive & aspects[a].to_numpy()
        eba_exact(keep if keep.any() else alive, [x for x in left if x != a], prob * w[a] / tot, out)

exact = np.zeros(len(shelf)); eba_exact(np.ones(len(shelf), bool), list(w), 1.0, exact)
print("Exact choice probabilities:", *exact.round(3))

# ---------------------------------------------------------------------------
# The panel and the first logit model
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
print(); print("=" * 70); print("First logit model"); print("=" * 70)
# === doc: first model data
brands = ["Tallow Creek", "Northmoor", "Pinebarrow", "Saltcrest"]
purchases = pd.read_csv("data/purchases.csv")
prices = pd.read_csv("data/prices.csv")
hh = pd.read_csv("data/households.csv")
pu = purchases.sort_values(["household_id", "week"], kind="stable").reset_index(drop=True)
pu["last_brand"] = pu.groupby("household_id")["brand"].shift(1)   # previous brand, same household
y2 = pu[(pu.week > 52) & pu.last_brand.notna()].reset_index(drop=True)   # year-2 occasions

def occasion_matrices(occ, prices):
    """Occasion-by-brand matrices of price, promotion and last purchase; chosen brand."""
    wide = lambda col: prices.pivot(index="week", columns="brand", values=col).loc[occ.week, brands]
    last = np.column_stack([occ.last_brand == b for b in brands]).astype(float)
    y = occ.brand.map({b: i for i, b in enumerate(brands)}).to_numpy()
    return {"P": wide("price").to_numpy(), "PR": wide("promo").to_numpy(), "last": last, "y": y}

M = occasion_matrices(y2, prices)       # one row per brand per occasion, all four brands
print("Brand shares of year-2 purchases:")
print(y2.brand.value_counts(normalize=True).reindex(brands).round(3).to_frame("share").T
      .to_string(index=False))
# === end

# === doc: first model fit
def fit_mnl(X, y, avail=None):
    """Multinomial logit by maximum likelihood. X: occasion-by-brand matrices, one per
    variable; intercepts for brands 2 to 4 are added; avail: 1 = brand in the choice set."""
    n = len(y)
    avail = np.ones((n, 4)) if avail is None else avail
    Z = [np.tile(np.eye(4)[j], (n, 1)) for j in (1, 2, 3)] + [np.asarray(x, float) for x in X.values()]

    def probs(th):
        V = np.where(avail == 1, sum(t * z for t, z in zip(th, Z)), -np.inf)   # outside the set
        E = np.exp(V - V.max(axis=1, keepdims=True))
        return E / E.sum(axis=1, keepdims=True)

    def grad(th):
        R = np.eye(4)[y] - probs(th)
        return -np.array([(R * z).sum() for z in Z])

    nll = lambda th: -np.log(probs(th)[np.arange(n), y]).sum()      # minus the log likelihood
    th = minimize(nll, np.zeros(len(Z)), jac=grad, method="BFGS", options={"gtol": 1e-8}).x
    Pr = probs(th)                                # standard errors from the information matrix
    zbar = [(Pr * z).sum(axis=1) for z in Z]
    H = [[(Pr * a * b).sum() - (za * zb).sum() for b, zb in zip(Z, zbar)] for a, za in zip(Z, zbar)]
    return pd.DataFrame({"term": ["brand: " + b for b in brands[1:]] + list(X), "estimate": th,
                         "std_error": np.sqrt(np.diag(np.linalg.inv(H)))})

def show(fit):
    print(fit.round({"estimate": 3, "std_error": 4}).to_string(index=False))

naive = fit_mnl({"price": M["P"], "promo": M["PR"]}, M["y"])
print("First model (every brand considered):")
show(naive)
# === end

print(); print("=" * 70); print("Data layout"); print("=" * 70)
view_cols = ["viewed_tallow_creek", "viewed_northmoor", "viewed_pinebarrow", "viewed_saltcrest"]
print("Year-2 purchase occasions:", len(y2), " households:", y2.household_id.nunique(),
      " rows in the long layout:", 4 * len(y2))
ex = y2[y2.household_id == 1].iloc[0]
print("Household 1, first year-2 occasion: week", ex.week, ex.brand, ex.price_paid)
wk = prices[prices.week == ex.week].set_index("brand").loc[brands]
print(wk.assign(viewed_page=hh.loc[hh.household_id == 1, view_cols].to_numpy()[0]))

# ---------------------------------------------------------------------------
# Saltcrest price cut, first model
# ---------------------------------------------------------------------------
# === doc: first model price cut
def forecast_share(fit, P, PR, avail=None):
    """Each brand's predicted share: choice probabilities averaged over occasions."""
    b = fit.estimate.to_numpy()                  # three brand intercepts, price, promo
    V = np.r_[0, b[:3]] + b[3] * P + b[4] * PR   # utilities (Tallow Creek = 0)
    if avail is not None:
        V = np.where(avail == 1, V, -np.inf)     # brands outside the choice set
    E = np.exp(V - V.max(axis=1, keepdims=True))
    return (E / E.sum(axis=1, keepdims=True)).mean(axis=0)

P_cut = M["P"].copy()
P_cut[:, 3] *= 0.8                               # Saltcrest (fourth brand) 20% lower
now = forecast_share(naive, M["P"], M["PR"])[3]
cut = forecast_share(naive, P_cut, M["PR"])[3]
print(f"Saltcrest share, first model: now {100 * now:.1f}%, "
      f"after a 20% price cut {100 * cut:.1f}%")
# === end

# ---------------------------------------------------------------------------
# Choice sets from page views
# ---------------------------------------------------------------------------
print(); print("=" * 70); print("Page-view model"); print("=" * 70)
# === doc: page views
view_cols = ["viewed_tallow_creek", "viewed_northmoor", "viewed_pinebarrow", "viewed_saltcrest"]
views = hh.set_index("household_id").loc[y2.household_id, view_cols].to_numpy()   # per occasion
print("Share of households that viewed each brand's page:")
print(hh[view_cols].mean().round(3).to_frame().T.to_string(index=False))
occ = np.arange(len(M["y"]))
avail = views.copy()                          # 1 if the household viewed the brand's page
unviewed = avail[occ, M["y"]] == 0
print(f"Occasions where the chosen brand was never viewed: {unviewed.sum()} "
      f"({100 * unviewed.mean():.1f}%)")
avail[occ, M["y"]] = 1                        # a purchase proves consideration
avail[avail.sum(axis=1) == 0, :] = 1          # no views recorded: assume all
cons = fit_mnl({"price": M["P"], "promo": M["PR"]}, M["y"], avail=avail)
print("\nModel with choice sets from page views:")
show(cons)
# === end

# ---------------------------------------------------------------------------
# Table 3.3 and awareness
# ---------------------------------------------------------------------------
# === doc: table 3.3
models = {"First model (all brands considered)": (naive, None),
          "Choice sets from page views": (cons, avail)}
t33 = pd.DataFrame(
    [(name, 100 * forecast_share(f, M["P"], M["PR"], a)[3],
      100 * forecast_share(f, P_cut, M["PR"], a)[3]) for name, (f, a) in models.items()],
    columns=["model", "share_now", "share_after_cut"])
t33["gain_points"] = t33.share_after_cut - t33.share_now
print("Saltcrest share (%) now and after a 20% price cut:")
print(t33.round(1).to_string(index=False))
# === end

# === doc: awareness
campaign = (hh.set_index("household_id").loc[y2.household_id, "awareness_campaign"]
            .to_numpy() == 1)                    # occasions of campaign households
avail_aware = avail.copy()
avail_aware[campaign, 3] = 1                     # they now consider Saltcrest
print("Households in the campaign:", hh.awareness_campaign.sum())
print(f"Saltcrest share with the campaign, page-view model: "
      f"{100 * forecast_share(cons, M['P'], M['PR'], avail_aware)[3]:.1f}%")
# === end

# ---------------------------------------------------------------------------
# Elasticities and the clone
# ---------------------------------------------------------------------------
print(); print("=" * 70); print("Elasticities and substitution"); print("=" * 70)
# === doc: elasticities
p_reg = np.array([3.29, 2.99, 2.49, 3.49])            # regular prices
b = dict(zip(cons.term, cons.estimate))
v = np.r_[0, cons.estimate[:3]] + b["price"] * p_reg  # utilities
s = np.exp(v) / np.exp(v).sum()                       # shares
own = b["price"] * p_reg * (1 - s)
cross = -b["price"] * p_reg * s
print(pd.DataFrame({"brand": brands, "share": s.round(3), "own_elasticity": own.round(2),
                    "cross_elasticity_from_its_price": cross.round(2)}).to_string(index=False))
# === end

# === doc: clone
v5 = np.r_[v, v[0]]                                   # the clone copies Tallow Creek's utility
s_clone = np.exp(v5) / np.exp(v5).sum()
print("Adding an identical second Tallow Creek product (logit prediction):")
print(pd.DataFrame({"product": brands + ["Tallow Creek clone"],
                    "before": np.r_[s, 0].round(3), "after": s_clone.round(3)}).to_string(index=False))
# === end

# ---------------------------------------------------------------------------
# Loyalty
# ---------------------------------------------------------------------------
print(); print("=" * 70); print("Loyalty"); print("=" * 70)
# === doc: loyalty
m_last = fit_mnl({"price": M["P"], "promo": M["PR"], "last_purchase": M["last"]},
                 M["y"], avail=avail)
y1 = pu[pu.week <= 52]
tab = pd.crosstab(y1.household_id, y1.brand).reindex(index=hh.household_id, columns=brands,
                                                       fill_value=0)
sh = (tab + 0.25).div(tab.sum(axis=1) + 1, axis=0)   # year-1 shares, shrunk toward 0.25
m_both = fit_mnl({"price": M["P"], "promo": M["PR"], "last_purchase": M["last"],
                  "year1_preference": np.log(sh.loc[y2.household_id].to_numpy())},
                 M["y"], avail=avail)

def gl_loyalty(df, a=0.8):
    """Guadagni-Little loyalty before each purchase: a * old value + (1 - a) * bought."""
    out = np.zeros((len(df), 4)); cur = np.full(4, 0.25); h = None
    for i, (hid, br) in enumerate(zip(df.household_id, df.brand)):
        if hid != h:
            cur, h = np.full(4, 0.25), hid       # each household starts at 0.25 per brand
        out[i] = cur
        cur = a * cur + (1 - a) * (np.array(brands) == br)
    return out

GL = gl_loyalty(pu)[((pu.week > 52) & pu.last_brand.notna()).to_numpy()]   # year-2 occasions
m_gl = fit_mnl({"price": M["P"], "promo": M["PR"], "gl_loyalty": GL}, M["y"], avail=avail)

def trial_lift(fit):
    """Points added to Saltcrest's chance on the next trip when it was bought last time,
    at regular prices for a household that considers all four brands."""
    e = dict(zip(fit.term, fit.estimate))
    v = np.r_[0, fit.estimate[:3]] + e["price"] * p_reg
    before = np.exp(v) / np.exp(v).sum()
    v[3] += e["last_purchase"]
    return 100 * (np.exp(v) / np.exp(v).sum() - before)[3]

fits = [m_last, m_both, m_gl]
print(pd.DataFrame({"model": ["Last purchase only", "Last purchase and year-1 preference",
                              "Guadagni-Little loyalty"],
                    "loyalty_coef": [f.estimate.iloc[5] for f in fits],
                    "price_coef": [f.estimate.iloc[3] for f in fits],
                    "trial_lift_points": [trial_lift(m_last), trial_lift(m_both), np.nan]})
      .round({"loyalty_coef": 3, "price_coef": 3, "trial_lift_points": 1}).to_string(index=False))
# === end
print("\nYear-1 purchases per household: median", int(tab.sum(axis=1).median()),
      " households with none:", int((tab.sum(axis=1) == 0).sum()))

# ---------------------------------------------------------------------------
# Switching
# ---------------------------------------------------------------------------
print(); print("=" * 70); print("Switching"); print("=" * 70)
# === doc: switching
sw = (pd.crosstab(y2.last_brand.rename("from"), y2.brand.rename("to"))
      .reindex(index=brands, columns=brands))
Pm = sw.div(sw.sum(axis=1), axis=0)                  # each row sums to 1
print("Switching matrix (row = brand bought last time, column = brand bought now):")
print(Pm.round(3))
vals, vecs = np.linalg.eig(Pm.to_numpy().T)
st = np.real(vecs[:, np.argmax(np.real(vals))]); st = st / st.sum()   # steady state
print("\nMarkov steady-state shares:", *st.round(3))
print("Actual year-2 shares:      ", *y2.brand.value_counts(normalize=True)[brands].round(3))
# === end

# === doc: two trips
P2 = Pm.to_numpy() @ Pm.to_numpy()                   # two steps of the chain
pu2 = pu[pu.week > 52].copy()
pu2["brand_2_later"] = pu2.groupby("household_id")["brand"].shift(-2)
two = pu2.dropna(subset=["brand_2_later"])
obs2 = [(two.brand_2_later[two.brand == br] == br).mean() for br in brands]
print("Chance of buying the same brand two trips later:")
print(pd.DataFrame({"brand": brands, "markov": np.diag(P2).round(3),
                    "observed": np.round(obs2, 3)}).to_string(index=False))
# === end

# ---------------------------------------------------------------------------
# Purchase counts
# ---------------------------------------------------------------------------
print(); print("=" * 70); print("Purchase counts"); print("=" * 70)
# === doc: counts
counts = (pu[pu.week > 52].groupby("household_id").size()
          .reindex(hh.household_id, fill_value=0).to_numpy())   # households with none get 0
mu = counts.mean()                       # Poisson: one rate for everyone
nb = sm.NegativeBinomial(counts, np.ones(len(counts))).fit(disp=0)   # NBD: rates vary
r = 1 / nb.params[1]                     # shape r is 1 / alpha
r_se = nb.bse[1] / nb.params[1] ** 2
print(f"Households: {len(counts)}  mean purchases in year 2: {mu:.2f}  "
      f"variance: {counts.var(ddof=1):.0f}")
print(f"NBD fit: mean {np.exp(nb.params[0]):.2f}, shape r {r:.3f} (standard error {r_se:.3f})")
# === end

# === doc: count table
k = np.arange(10)
p_nb = r / (r + mu)                      # success probability for this parameterization
obs = np.r_[[(counts == j).mean() for j in k], (counts >= 10).mean()]
poi = np.r_[stats.poisson.pmf(k, mu), stats.poisson.sf(9, mu)]
nbd = np.r_[stats.nbinom.pmf(k, r, p_nb), stats.nbinom.sf(9, r, p_nb)]
print(pd.DataFrame({"purchases": [*map(str, k), "10+"], "observed": obs.round(3),
                    "poisson": poi.round(3), "nbd": nbd.round(3)}).to_string(index=False))
# === end

# === doc: reach
mu4 = mu * 4 / 52                        # mean purchases in a four-week window
reach_poi = 1 - np.exp(-mu4)
reach_nbd = 1 - stats.nbinom.pmf(0, r, r / (r + mu4))
actual4 = (pu[pu.week.between(53, 56)].groupby("household_id").size()
           .reindex(hh.household_id, fill_value=0) > 0).mean()
print(f"Share of households buying in a four-week window: Poisson {100 * reach_poi:.1f}%  "
      f"NBD {100 * reach_nbd:.1f}%  actual (weeks 53-56) {100 * actual4:.1f}%")
# === end
print(f"Per 100,000 category households: Poisson {1e5 * reach_poi:.0f}  NBD {1e5 * reach_nbd:.0f}  "
      f"difference {1e5 * (reach_poi - reach_nbd):.0f}")
top = np.sort(counts)[::-1][: round(0.2 * len(counts))]
print(f"Top 20% of households make {100 * top.sum() / counts.sum():.1f}% of year-2 purchases")

# Buyers only: the counts an analyst gets from purchases.csv alone
buyers = counts[counts > 0]
nb_b = sm.NegativeBinomial(buyers, np.ones(len(buyers))).fit(disp=0)
r_b = 1 / nb_b.params[1]; mu4_b = buyers.mean() * 4 / 52
print(f"Households with none: {int((counts == 0).sum())}.  Buyers only ({len(buyers)}): mean "
      f"{buyers.mean():.2f}, shape r {r_b:.3f}, four-week reach "
      f"{100 * (1 - stats.nbinom.pmf(0, r_b, r_b / (r_b + mu4_b))):.1f}%")
# Same Analysis in R: Python figures in Table 3.5
# === doc: table 3.5 python
def eba_exact(alive, left, prob, out):   # follow every order in which aspects can be drawn
    if alive.sum() <= 1 or not left:
        idx = np.flatnonzero(alive); out[idx] += prob / len(idx); return
    tot = sum(w[a] for a in left)
    for a in left:
        keep = alive & aspects[a].to_numpy()
        eba_exact(keep if keep.any() else alive, [x for x in left if x != a], prob * w[a] / tot, out)

exact = np.zeros(len(shelf)); eba_exact(np.ones(len(shelf), bool), list(w), 1.0, exact)
print("Exact elimination-by-aspects shares:", *exact.round(3))
print(f"Negative binomial dispersion as statsmodels reports it: alpha = {nb.params[1]:.3f}")
print(f"Four-week reach with the probability entered as mu/(r + mu): "
      f"{100 * (1 - stats.nbinom.pmf(0, r, mu4 / (r + mu4))):.1f}%")
pu_bad = pu.copy(); pu_bad["last_brand"] = pu_bad["brand"].shift(1)   # not grouped by household
y2_bad = pu_bad[(pu_bad.week > 52) & pu_bad.last_brand.notna()].reset_index(drop=True)
M_bad = occasion_matrices(y2_bad, prices)
v_bad = hh.set_index("household_id").loc[y2_bad.household_id, view_cols].to_numpy().copy()
o = np.arange(len(M_bad["y"])); v_bad[o, M_bad["y"]] = 1; v_bad[v_bad.sum(axis=1) == 0, :] = 1
m_bad = fit_mnl({"price": M_bad["P"], "promo": M_bad["PR"], "last_purchase": M_bad["last"]},
                M_bad["y"], avail=v_bad)
print(f"Previous brand taken without grouping: {len(y2_bad)} occasions, "
      f"last-purchase coefficient {m_bad.estimate.iloc[5]:.3f}")
# === end
print("Occasions that take another household's brand:",
      int(((pu.week > 52) & pu.last_brand.isna() & pu_bad.last_brand.notna()).sum()))

# Figure 3.2: observed counts against Poisson and NBD
from matplotlib.ticker import PercentFormatter
fig, ax = plt.subplots(figsize=(10, 5.6), facecolor="white")
xx = np.arange(11); wbar = 0.26
ax.bar(xx - wbar, obs, wbar * 0.92, color="#333333", label="Observed")
ax.bar(xx, poi, wbar * 0.92, color="#a6a6a6", label="Poisson")
ax.bar(xx + wbar, nbd, wbar * 0.92, color="white", edgecolor="#333333", linewidth=1.2,
       label="Negative binomial")
ax.set_xticks(xx); ax.set_xticklabels([*map(str, k), "10+"], fontsize=15)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.tick_params(axis="y", labelsize=15)
ax.set_xlabel("Purchases in year 2", fontsize=16); ax.set_ylabel("Share of households", fontsize=16)
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=15, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig3_2_purchase_counts_py.png", dpi=160, facecolor="white")
from PIL import Image                            # flatten to RGB (no transparency)
Image.open("figures/fig3_2_purchase_counts_py.png").convert("RGB").save(
    "figures/fig3_2_purchase_counts_py.png")
