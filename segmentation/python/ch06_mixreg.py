# Chapter 6: segments from how customers respond (mixture regression).
# Run from the chapter folder: python3 python/ch06_mixreg.py   (under a minute)
# Blocks marked "#### doc block" appear in the chapter in this order.
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

#### doc block mr1: one regression for everyone
test = pd.read_csv("data/ferncastle_discount_test.csv")
cust = pd.read_csv("data/ferncastle_customers.csv")
pooled = smf.ols("spend ~ discount_pct", data=test).fit()
print(pooled.params.round(2).to_string())
print(f"Customers: {test.customer_id.nunique()}, mailings per customer: {test.groupby('customer_id').size().iloc[0]}")

#### doc block mr2: cluster first, then regress (the planted error)
avg = test.groupby("customer_id")["spend"].mean().rename("avg_spend")
feats = cust.set_index("customer_id").join(avg)
Z = pd.DataFrame({"avg_spend": feats.avg_spend, "kids": feats.has_kids == "Yes",
                  "low_income": feats.income_band == "Low"}).astype(float)
Z = (Z - Z.mean()) / Z.std()
km = KMeans(n_clusters=3, n_init=25, random_state=0).fit(Z)
test["cluster"] = test.customer_id.map(pd.Series(km.labels_, index=feats.index))
for k, d in test.groupby("cluster"):
    f = smf.ols("spend ~ discount_pct", data=d).fit()
    print(f"Cluster {k}: {d.customer_id.nunique()} customers, base ${f.params.iloc[0]:.1f}, "
          f"+${f.params.iloc[1]:.2f} per point of discount")

#### doc block mr3: mixture regression by EM
X = np.column_stack([np.ones(len(test)), test.discount_pct])
y = test.spend.to_numpy()
cid = test.groupby("customer_id", sort=True).ngroup().to_numpy()
n_cust = cid.max() + 1

def fit_mixreg(K, starts=10, iters=300, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for s in range(starts):
        post = rng.dirichlet(np.ones(K), size=n_cust)          # random start: soft memberships
        for it in range(iters):
            # M-step: weighted least squares and spread for each segment
            w = post[cid]
            B = np.array([np.linalg.lstsq(X * np.sqrt(w[:, [k]]), y * np.sqrt(w[:, k]), rcond=None)[0]
                          for k in range(K)])
            resid = y[:, None] - X @ B.T
            sd = np.sqrt((w * resid ** 2).sum(axis=0) / w.sum(axis=0))
            pi = post.mean(axis=0)
            # E-step: each customer's 12 mailings together decide the membership
            ll = np.column_stack([np.bincount(cid, weights=norm.logpdf(resid[:, k], 0, sd[k]))
                                  for k in range(K)]) + np.log(pi)
            m = ll.max(axis=1, keepdims=True)
            post = np.exp(ll - m)
            loglik = (m[:, 0] + np.log(post.sum(axis=1))).sum()
            post = post / post.sum(axis=1, keepdims=True)
        if best is None or loglik > best["loglik"]:
            best = dict(loglik=loglik, B=B, sd=sd, pi=pi, post=post)
    n_par = K * 3 + (K - 1)
    best["bic"] = -2 * best["loglik"] + n_par * np.log(n_cust)
    return best

fits = {K: fit_mixreg(K) for K in range(1, 5)}
print("BIC by number of segments (lower is better):",
      {K: round(f["bic"]) for K, f in fits.items()})
f3 = fits[3]
order = np.argsort(f3["B"][:, 1])                        # sort segments by slope
res = pd.DataFrame({"share": f3["pi"][order], "base": f3["B"][order, 0],
                    "per_point": f3["B"][order, 1], "spread": f3["sd"][order]}).round(2)
print(res.to_string())

#### doc block mr4: check against the truth
truth = pd.read_csv("data/ferncastle_response_truth.csv").set_index("customer_id")
ids = test.groupby("customer_id", sort=True).size().index
seg_hat = pd.Series(np.argsort(order)[f3["post"].argmax(axis=1)], index=ids, name="segment")
print(pd.crosstab(truth.loc[ids, "response_segment"], seg_hat))
print("Customers with a membership probability above 0.9:", round((f3["post"].max(axis=1) > 0.9).mean(), 3))

#### doc block mr5: who are the deal seekers?
on_file = cust.set_index("customer_id").loc[ids]
F = pd.DataFrame({"low_income": on_file.income_band == "Low", "kids": on_file.has_kids == "Yes", "age_10yr": (on_file.age - 40) / 10}).astype(float)
deal = f3["post"][:, order[2]]                            # probability of the steepest-slope segment
# membership model: each customer counted once as a deal seeker and once not, weighted by probability
F2 = pd.concat([F, F]); t2 = np.r_[np.ones(len(F)), np.zeros(len(F))]; w2 = np.r_[deal, 1 - deal]
lr = LogisticRegression(C=1e6, max_iter=1000).fit(F2, t2, sample_weight=w2)
print(pd.Series(lr.coef_[0], index=F.columns).round(2).to_string(), f"\nintercept {lr.intercept_[0]:.2f}")
p_deal = lr.predict_proba(F)[:, 1]
top = p_deal >= np.quantile(p_deal, 0.6)                  # the 40 percent most likely
is_deal = truth.loc[ids, "response_segment"].eq("Deal seeker").to_numpy()
print(f"True deal seekers: {is_deal.mean():.3f} of all customers, "
      f"{is_deal[top].mean():.3f} of the 40 percent the model ranks highest")

# (text) true parameters and k-means cross-tab, not shown as blocks
print("check: k-means cluster vs true segment")
print(pd.crosstab(truth.loc[ids, "response_segment"], test.groupby("customer_id")["cluster"].first()))

#### figure 6.7: average spend by discount, k-means clusters and mixture segments
fig, a = plt.subplots(figsize=(6.4, 3.8), dpi=200)
cols = ["#1b4f72", "#e0a458", "#5b8c5a"]   # dark, light, mid: still distinct in black and white
styles = [("o", "-"), ("s", "--"), ("^", ":")]
seg_rows = test.customer_id.map(seg_hat)
grp_mx = test.groupby([seg_rows, "discount_pct"]).spend.mean().unstack(0)
labels_mx = ["Segment 0 (full-price loyal)", "Segment 1 (occasional)", "Segment 2 (deal seekers)"]
for j, k in enumerate([0, 1, 2]):
    a.plot(grp_mx.index, grp_mx[k], marker=styles[j][0], ls=styles[j][1], lw=1.8, ms=6,
           color=cols[j], label=labels_mx[k])
a.set_xlabel("Discount in the mailing (percent off)")
a.set_xticks([0, 10, 20, 30])
a.set_ylabel("Average spend per mailing ($)")
a.spines[["top", "right"]].set_visible(False)
a.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62))
fig.tight_layout()
fig.savefig("figures/fig6_7_discount_response_py.png", facecolor="white")
