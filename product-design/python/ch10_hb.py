# Chapter 10: hierarchical Bayes conjoint (section "Part-Worths for Every Rider").
# Run from the chapter folder: python3 python/ch10_hb.py   (about 4 minutes on 4 cores)
# Blocks marked "#### doc block" appear in the chapter in this order.
# Tested with pymc 6.4.0, pytensor 3.3.8, arviz 1.3.0, numpy 2.x.
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# same data and coding as python/ch10_main.py
cbc = pd.read_csv("data/cbc_choices.csv")
cbc["price_usd"] = cbc["price"].str.replace("[$,]", "", regex=True).astype(float)
X = pd.DataFrame({"rivetta": cbc.brand == "Rivetta", "corwin": cbc.brand == "Corwin",
                  "range70": cbc.range == 70, "range100": cbc.range == 100,
                  "middrive": cbc.motor == "Mid-drive", "light": cbc.weight == 50}).astype(float)
X["price100"] = cbc.price_usd / 100

#### doc block hb1: fit
terms = list(X.columns)
X3 = X.to_numpy().reshape(-1, 3, len(terms))            # one slice per task: 3 bikes x 7 columns
rider = cbc.groupby("resp").ngroup().to_numpy()[::3]    # rider of each task
chosen = cbc["chosen"].to_numpy().reshape(-1, 3).argmax(axis=1)  # which of the 3 bikes was picked
n_riders = rider.max() + 1

with pm.Model() as hb:
    mu = pm.Normal("mu", 0, 2, shape=len(terms))                       # population means
    chol, corr, spread = pm.LKJCholeskyCov("chol", n=len(terms), eta=2,
                                            sd_dist=pm.Exponential.dist(2.0, shape=len(terms)),
                                            compute_corr=True)          # spreads and correlations
    z = pm.Normal("z", 0, 1, shape=(n_riders, len(terms)))
    beta = pm.Deterministic("beta", mu + z @ chol.T)                    # each rider's part-worths
    utility = (X3 * beta[rider][:, None, :]).sum(axis=-1)
    pm.Categorical("choice", logit_p=utility, observed=chosen)
    draws = pm.sample(2000, tune=2000, chains=4, cores=4, random_seed=1,
                      target_accept=0.9, progressbar=False)

#### doc block hb2: population summary with diagnostics
s = az.summary(draws, var_names=["mu", "chol_stds"])
truth = pd.read_csv("data/true_individual.csv")[terms]
out = pd.DataFrame({"term": terms,
                    "mean": s["mean"].to_numpy()[:7], "true_mean": truth.mean().to_numpy(),
                    "spread": s["mean"].to_numpy()[7:], "true_spread": truth.std(ddof=0).to_numpy()})
print(out.round(3).to_string(index=False))
print(f"Largest r-hat: {s['r_hat'].max():.2f}   Smallest effective draws: {s['ess_bulk'].min():.0f}")

#### doc block hb3: willingness to pay per rider, averaged (the planted error)
b = draws.posterior["beta"].stack(d=("chain", "draw")).transpose("d", "beta_dim_0", "beta_dim_1").to_numpy()
wtp_draws = -b[:, :, 3] / b[:, :, 6] * 100             # every draw, every rider
wtp_rider = wtp_draws.mean(axis=0)
print(f"Average willingness to pay for 100 vs 40 miles: ${wtp_rider.mean():,.0f}")
print(f"Lowest rider ${wtp_rider.min():,.0f}, highest rider ${wtp_rider.max():,.0f}")

#### doc block hb3b: why (What Went Wrong box)
print(f"Share of draws with a price coefficient of zero or above: {(b[:, :, 6] >= 0).mean():.4f}")
print(f"Riders with at least one such draw: {(b[:, :, 6] >= 0).any(axis=0).sum()}")
first_half = draws.posterior["beta"].isel(draw=slice(0, 1000)).stack(d=("chain", "draw"))
bh = first_half.transpose("d", "beta_dim_0", "beta_dim_1").to_numpy()
print(f"Same average from the first half of the draws: ${(-bh[:, :, 3] / bh[:, :, 6] * 100).mean(axis=0).mean():,.0f}")

#### doc block hb4: each rider against the truth
ind = pd.read_csv("data/true_individual.csv")
bhat = b.mean(axis=0)                                   # each rider's posterior mean part-worths
r = [np.corrcoef(bhat[:, j], ind[t])[0, 1] for j, t in enumerate(terms)]
print("Correlation of estimated with true part-worths, by term")
print(pd.Series(r, index=terms).round(2).to_string())
w_hb = -bhat[:, 3] / bhat[:, 6] * 100
w_true = -ind["range100"] / ind["price100"] * 100
tab = pd.DataFrame({"hb_median": pd.Series(w_hb).groupby(ind.segment).median(),
                    "true_median": w_true.groupby(ind.segment).median()}).round(0)
print("\nWillingness to pay for 100 vs 40 miles, by true segment")
print(tab.to_string())
print(f"All riders: HB median ${np.median(w_hb):,.0f}, true median ${np.median(w_true):,.0f}")

# check only (not shown): where the sampler's r-hat warning comes from
full = az.summary(draws, var_names=["beta", "chol_corr"])
print("check: largest r-hat, rider part-worths", full.filter(like="beta", axis=0)["r_hat"].max(),
      " correlations", full.filter(like="corr", axis=0)["r_hat"].max())

#### figure 10.2: rider-level willingness to pay, true and estimated
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, dpi=250)   # sized for a 7x10 page
bins = np.arange(0, 2401, 100)
for a, w, lab in [(ax[0], w_true, "True values"), (ax[1], np.clip(w_hb, 0, 2399), "Hierarchical Bayes estimates")]:
    a.hist(w[ind.segment == "Commuters"], bins=bins, color="#1b4f72", label="True commuters")
    a.hist(w[ind.segment == "Weekenders"], bins=bins, color="#f0b46a", alpha=0.85, label="True weekenders")
    a.set_xlabel("Willingness to pay, 100 vs 40 miles ($)", fontsize=8.5)
    a.text(0.02, 0.97, lab, transform=a.transAxes, va="top", fontsize=9)
    a.tick_params(labelsize=8)
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Riders", fontsize=8.5)
ax[0].legend(frameon=False, loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig("figures/fig10_2_hb_wtp.png", facecolor="white")
