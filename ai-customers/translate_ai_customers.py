"""Chapter 20: Python translation of the survey and conjoint analyses.
Run from this folder: python3 translate_ai_customers.py"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

ss = pd.read_csv("data/synthetic_survey.csv")
hs = pd.read_csv("data/human_survey.csv")
cost = 1.80

# ---- Survey: mean, standard error, recommended price ----
w = ss["wtp_answer"].to_numpy()
se_np = np.std(w) / np.sqrt(len(w))            # numpy default ddof=0
se_pd = ss["wtp_answer"].std() / np.sqrt(len(w))  # pandas default ddof=1, as in R
print(f"Synthetic mean {w.mean():.3f}; SE with np.std {se_np:.5f}; SE with pandas .std() {se_pd:.5f}")

grid = np.round(np.arange(2.49, 6.49 + 1e-9, 0.25), 2)
def best_price(ans):
    share = np.array([(ans >= p).mean() for p in grid])
    return grid[np.argmax((grid - cost) * share)], share
p_syn, _ = best_price(w)
p_hum, _ = best_price(hs["wtp_answer"].to_numpy())
print(f"Recommended price: synthetic {p_syn:.2f}, human {p_hum:.2f}")

# ---- Conjoint: conditional (multinomial) logit by maximum likelihood ----
def fit_clogit(d):
    X = d[["size16", "sweet", "organic", "price"]].to_numpy(float)
    grp = (d["resp"].astype(str) + "_" + d["task"].astype(str)).to_numpy()
    _, g = np.unique(grp, return_inverse=True)
    y = d["chosen"].to_numpy() == 1
    def nll(b):
        v = X @ b
        m = np.zeros(g.max() + 1)
        np.add.at(m, g, np.exp(v))
        return -(v[y] - np.log(m[g[y]])).sum()
    res = minimize(nll, np.zeros(4), method="BFGS")
    return res.x

def wtp(b):
    return -b[:3] / b[3]

feat = ["16 oz", "Lightly sweet", "Organic"]
for name in ["human", "synthetic"]:
    d = pd.read_csv(f"data/cbc_{name}.csv")
    b = fit_clogit(d)
    # The translation an assistant might write: a row-level logistic regression,
    # ignoring which options were shown together, with scikit-learn's default penalty.
    lr = LogisticRegression().fit(d[["size16", "sweet", "organic", "price"]], d["chosen"])
    b_lr = lr.coef_[0]
    print(f"\n{name}: conditional logit coefficients {np.round(b, 3)}")
    print(f"{name}: row-level LogisticRegression coefficients {np.round(b_lr, 3)}")
    for f, a, c in zip(feat, wtp(b), wtp(b_lr)):
        print(f"  WTP {f:<14} conditional logit {a:6.3f}   row-level logistic {c:6.3f}")

# ---- Market simulation: three products on the shelf ----
profiles = np.array([[1, 1, 1, 4.49],   # 16 oz, lightly sweet, organic
                     [0, 0, 0, 3.49],   # 12 oz, unsweetened, conventional
                     [1, 1, 0, 3.99]])  # 16 oz, lightly sweet, conventional
d = pd.read_csv("data/cbc_human.csv")
b = fit_clogit(d)
v = profiles @ b
sh_cl = np.exp(v) / np.exp(v).sum()
lr = LogisticRegression().fit(d[["size16", "sweet", "organic", "price"]], d["chosen"])
pr = lr.predict_proba(pd.DataFrame(profiles, columns=["size16", "sweet", "organic", "price"]))[:, 1]
print("\nHuman shares, conditional logit:", np.round(sh_cl, 3), "sum", round(sh_cl.sum(), 3))
print("Row-level logistic probabilities:", np.round(pr, 3), "sum", round(pr.sum(), 3))
