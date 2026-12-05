# ch05_main.py
# Chapter 5 (What Will Happen Next?): the chapter's main code in Python.
# Run from inside the prediction folder:  python3 python/ch05_main.py   (about 15 minutes on 2 cores);
# then python3 python/ch05_figures.py draws Figures 5.4, 5.6 and 5.7 from the CSV files it writes
# The test set (split), the five training folds (fold), the 800-member sample (sample800), and
# the random folds of weeks (random_fold in weekly_sales.csv) are stored in the data, made once in R
# by add_split_columns.R, so Python and R use exactly the same rows.
# Each "## ---- book: <name>" block is the code shown in the doc; block() prints a marker line
# before it so the output of each block can be found. Lines after "## ---- end" are checks for the
# prose, tables, figures and exercises.
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

def block(name):
    print(f"\n@@@ {name}")

block("split")
## ---- book: split ----
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, PredefinedSplit, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.tsa.forecasting.stl import STLForecast
from statsmodels.tsa.holtwinters import ExponentialSmoothing

members = pd.read_csv("data/members.csv")
train = members[members["split"] == "train"]
test = members[members["split"] == "test"]          # set aside: used once, at the end
print(f"Train: {len(train)}  Test: {len(test)}  test event rate: {test['baby_next90'].mean():.4f}")
## ---- end ----
print("Accuracy of predicting 'no' for everyone:", round((test["baby_next90"] == 0).mean(), 4))
print("test buyers:", test["baby_next90"].sum(), " members.csv columns:", members.shape[1])

block("logistic")
## ---- book: logistic ----
features = members.columns.drop(["member_id", "baby_next90", "split", "fold", "sample800"])
logit = sm.GLM(train["baby_next90"], sm.add_constant(train[features]),
               family=sm.families.Binomial()).fit()
p_logit = logit.predict(sm.add_constant(test[features])).to_numpy()
y_te = test["baby_next90"].to_numpy()
pred = (p_logit >= 0.5).astype(int)                  # the conventional threshold
print(pd.crosstab(pred, y_te, rownames=["predicted"], colnames=["actual"]))
print(f"accuracy {accuracy_score(y_te, pred):.4f}  precision {precision_score(y_te, pred):.3f}  "
      f"recall {recall_score(y_te, pred):.3f}  AUC {roc_auc_score(y_te, p_logit):.3f}")
## ---- end ----

block("trees")
## ---- book: trees ----
X_tr, y_tr = train[features], train["baby_next90"].to_numpy()
fold = train["fold"].to_numpy()                      # five folds inside the training set

def grow(depth=None):
    return DecisionTreeClassifier(max_depth=depth, min_samples_split=10, random_state=0)

def cv_auc(depth=None):                              # each tree scores the fold it never saw
    p = np.zeros(len(train))
    for k in range(1, 6):
        out = fold == k
        p[out] = grow(depth).fit(X_tr[~out], y_tr[~out]).predict_proba(X_tr[out])[:, 1]
    return roc_auc_score(y_tr, p)

deep = grow().fit(X_tr, y_tr)                        # no depth limit
print(f"deep tree:   {deep.get_n_leaves()} leaves, train AUC "
      f"{roc_auc_score(y_tr, deep.predict_proba(X_tr)[:, 1]):.3f}, cv AUC {cv_auc():.3f}")
rows = []
for d in range(1, 13):
    f = grow(d).fit(X_tr, y_tr)
    rows.append({"depth": d, "train": roc_auc_score(y_tr, f.predict_proba(X_tr)[:, 1]),
                 "cv": cv_auc(d)})
sweep = pd.DataFrame(rows)
print(sweep[sweep["depth"].isin([1, 3, 6, 9, 12])].round(3).to_string(index=False))
best = int(sweep.loc[sweep["cv"].idxmax(), "depth"])
final = grow(best).fit(X_tr, y_tr)
print(f"chosen depth {best}: test AUC {roc_auc_score(y_te, final.predict_proba(test[features])[:, 1]):.3f}")
print(f"deep tree test AUC {roc_auc_score(y_te, deep.predict_proba(test[features])[:, 1]):.3f}")
## ---- end ----
print(sweep.round(3).to_string(index=False))

block("prune")
## ---- book: prune ----
alphas = np.unique(deep.cost_complexity_pruning_path(X_tr, y_tr).ccp_alphas)[::-1][:60]
def cv_accuracy(a):                                  # share of training members classified correctly
    hits = 0                                         # (the 60 strongest prunings = the smallest trees)
    for k in range(1, 6):
        out = fold == k
        t = DecisionTreeClassifier(min_samples_split=10, random_state=0, ccp_alpha=a)
        hits += (t.fit(X_tr[~out], y_tr[~out]).predict(X_tr[out]) == y_tr[out]).sum()
    return hits / len(train)
a_best = max(alphas, key=cv_accuracy)                # fewest misclassified; ties go to the smaller tree
pruned = DecisionTreeClassifier(min_samples_split=10, random_state=0, ccp_alpha=a_best).fit(X_tr, y_tr)
print(f"tree pruned by misclassification error: {pruned.get_n_leaves()} leaves, "
      f"test AUC {roc_auc_score(y_te, pruned.predict_proba(test[features])[:, 1]):.3f}")
## ---- end ----
# (Checked once: searching all 197 prunings instead of the 60 strongest gives the same tree, 5 leaves, 0.583.)
sweep.to_csv("figures/fig5_4_depth.csv", index=False)   # drawn by python/ch05_figures.py

block("lasso")
## ---- book: lasso ----
Cs = np.logspace(-3, 1, 60)                          # candidate penalties; a smaller C penalizes more

def penalized(X, y, folds, l1_ratio, rule):
    """l1_ratio 1 = lasso, 0 = ridge. Inputs are scaled inside each fold. rule '1se' takes the
    strongest penalty within one standard error of the best cross-validated score."""
    pipe = make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=l1_ratio, solver="saga",
                                                              max_iter=20000, tol=1e-6))
    grid = GridSearchCV(pipe, {"logisticregression__C": Cs}, cv=PredefinedSplit(folds),
                        scoring="neg_log_loss", refit=False, n_jobs=-1).fit(X, y)
    mean = grid.cv_results_["mean_test_score"]
    se = grid.cv_results_["std_test_score"] / np.sqrt(5)
    i = mean.argmax()
    C = Cs[mean >= mean[i] - se[i]].min() if rule == "1se" else Cs[i]
    return pipe.set_params(logisticregression__C=C).fit(X, y)

lasso = penalized(X_tr, y_tr, fold, 1, "1se")
ridge = penalized(X_tr, y_tr, fold, 0, "1se")
kept = list(features[lasso[-1].coef_[0] != 0])
print(f"lasso AUC {roc_auc_score(y_te, lasso.predict_proba(test[features])[:, 1]):.3f}, "
      f"keeps {len(kept)} of {len(features)} features: {', '.join(kept)}")
print(f"ridge AUC {roc_auc_score(y_te, ridge.predict_proba(test[features])[:, 1]):.3f}")
## ---- end ----

block("small")
## ---- book: small ----
small = train[train["sample800"] == 1]               # the 800 members marked in the data
Xs, ys = small[features], small["baby_next90"].to_numpy()
lg_s = sm.GLM(ys, sm.add_constant(Xs), family=sm.families.Binomial()).fit()   # ordinary logistic
lasso_s = penalized(Xs, ys, small["fold"], 1, "best")                         # best cv score
ridge_s = penalized(Xs, ys, small["fold"], 0, "best")
kept_s = list(features[lasso_s[-1].coef_[0] != 0])
print(f"events in sample: {ys.sum()}")
print(f"logistic train AUC {roc_auc_score(ys, lg_s.predict(sm.add_constant(Xs))):.3f}, "
      f"test AUC {roc_auc_score(y_te, lg_s.predict(sm.add_constant(test[features]))):.3f}")
print(f"lasso test AUC {roc_auc_score(y_te, lasso_s.predict_proba(test[features])[:, 1]):.3f}, "
      f"keeps {len(kept_s)} features: {', '.join(kept_s)}")
print(f"ridge test AUC {roc_auc_score(y_te, ridge_s.predict_proba(test[features])[:, 1]):.3f}")
## ---- end ----
p_lasso = lasso.predict_proba(test[features])[:, 1]

block("ensembles")
## ---- book: ensembles ----
rf = RandomForestClassifier(n_estimators=500, random_state=5, n_jobs=-1).fit(X_tr, y_tr)
p_rf = rf.predict_proba(test[features])[:, 1]
settings = dict(max_depth=3, learning_rate=0.02, random_state=55)
loss = np.zeros(1500)                                # cross-validated loss after each tree
for k in range(1, 6):
    out = fold == k
    gb_k = GradientBoostingClassifier(n_estimators=1500, **settings).fit(X_tr[~out], y_tr[~out])
    for i, p in enumerate(gb_k.staged_predict_proba(X_tr[out])):
        loss[i] += log_loss(y_tr[out], p[:, 1]) * out.sum()
n_trees = int(loss.argmin()) + 1
gb = GradientBoostingClassifier(n_estimators=n_trees, **settings).fit(X_tr, y_tr)
p_gb = gb.predict_proba(test[features])[:, 1]
print(f"random forest test AUC {roc_auc_score(y_te, p_rf):.3f}")
print(f"boosting ({n_trees} trees) test AUC {roc_auc_score(y_te, p_gb):.3f}")
## ---- end ----
print(f"forest: distinct test scores {len(np.unique(p_rf))}")

block("calibration")
## ---- book: calibration ----
def calib(p, label):
    d = pd.DataFrame({"p": p, "y": y_te})
    d["group"] = np.ceil(d["p"].rank(method="first") * 10 / len(d)).astype(int)   # ten equal groups
    top = d["group"] == 10                                                       # split the top tenth in five
    d.loc[top, "group"] = 9 + np.ceil(d.loc[top, "p"].rank(method="first") * 5 / top.sum()).astype(int)
    out = d.groupby("group").agg(members=("y", "size"), predicted=("p", "mean"),
                                 actual=("y", "mean")).reset_index()
    out["percentile"] = [f"{10*g-10}-{10*g}" if g <= 9 else f"{70+2*g}-{72+2*g}" for g in out["group"]]
    out["model"] = label
    return out

cal = pd.concat([calib(p_logit, "logistic"), calib(p_rf, "random forest"), calib(p_gb, "boosting")])
print(cal.loc[cal["group"] >= 9, ["model", "percentile", "members", "predicted", "actual"]]
      .round(3).to_string(index=False))
## ---- end ----
cal[["group", "members", "predicted", "actual", "percentile", "model"]].to_csv(
    "figures/fig5_5_calibration.csv", index=False)
top10 = cal[cal["group"] >= 10].groupby("model").apply(
    lambda g: pd.Series({"predicted": np.average(g["predicted"], weights=g["members"]),
                         "actual": np.average(g["actual"], weights=g["members"])}))
print("top tenth, predicted vs actual:\n", top10.round(3))

block("threshold")
## ---- book: threshold ----
cost_mail, value_buyer = 2, 60
for thr in [0.5, 0.2, cost_mail / value_buyer, 0.01]:
    mail = p_gb >= thr                                       # who gets the mailing
    value = y_te[mail].sum() * value_buyer - mail.sum() * cost_mail
    print(f"threshold {thr:.3f}: mail {mail.sum():4d}, reach {y_te[mail].sum():3d} of "
          f"{y_te.sum()} buyers, value ${value:,.0f}")
## ---- end ----
mail = p_gb >= cost_mail / value_buyer
print(f"break-even: mails {100*mail.mean():.1f}% of members, reaches {100*y_te[mail].sum()/y_te.sum():.1f}% of buyers")
for v in [60, 25]:
    for t in [0.5, cost_mail / v]:
        m_ = p_gb >= t
        print(f"Ex 12 value ${v}: threshold {t:.3f}, mail {m_.sum()}, value ${y_te[m_].sum()*v - m_.sum()*cost_mail:,.0f}")
for q in [0.90, 0.95]:
    m_ = p_gb >= np.quantile(p_gb, q)
    print(f"Ex 5 top {100*(1-q):.0f}%: precision {y_te[m_].mean():.3f}, recall {y_te[m_].sum()/y_te.sum():.3f}")

block("importance")
## ---- book: importance ----
imp = permutation_importance(rf, test[features], y_te, scoring="roc_auc", n_repeats=10,
                             random_state=1, n_jobs=-1)      # drop in AUC when one input is shuffled
imp = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)
print(imp.head(8).round(4).to_string())
## ---- end ----
print(imp.round(4).to_string())

block("pd")
## ---- book: pd ----
def pd_curve(var, grid):
    out = []
    for v in grid:
        d = test[features].copy()
        d[var] = v                                           # everyone gets the same value
        out.append(rf.predict_proba(d)[:, 1].mean())
    return pd.DataFrame({var: grid, "avg_prediction": np.round(out, 3)})

age_pd = pd_curve("age", [20, 25, 30, 35, 40, 45, 50, 60, 70])
lot_pd = pd_curve("lotion_unscented", [0, 1, 2, 3, 4, 5])
print(age_pd.to_string(index=False)); print(lot_pd.to_string(index=False))
## ---- end ----
age_full = pd_curve("age", list(range(20, 71, 5)))
print(age_full.to_string(index=False))
pd.concat([age_full.assign(variable="age").rename(columns={"age": "value"}),
           lot_pd.assign(variable="lotion_unscented").rename(columns={"lotion_unscented": "value"})]
          ).to_csv("figures/fig5_6_partial_dependence.csv", index=False)   # drawn by python/ch05_figures.py

block("coupon")
## ---- book: coupon ----
ct = pd.read_csv("data/lotion_coupon_test.csv")
g = ct.groupby("coupon").agg(members=("baby_next90", "size"), lotion=("lotion_after", "mean"),
                             baby_rate=("baby_next90", "mean"))
print(g.round(4))
diff = g.loc[1, "baby_rate"] - g.loc[0, "baby_rate"]         # difference in shares, with interval
se = np.sqrt((g["baby_rate"] * (1 - g["baby_rate"]) / g["members"]).sum())
print(f"difference in baby purchase rate {diff:.4f}, 95% interval {diff - 1.96*se:.4f} to {diff + 1.96*se:.4f}")
## ---- end ----

pd.DataFrame({"member_id": test["member_id"], "p_logit": p_logit, "p_rf": p_rf, "p_gb": p_gb,
              "p_lasso": p_lasso}).to_csv("data/classify_scores_python.csv", index=False)

# ======================= Forecasting =======================
block("forecast")
## ---- book: forecast ----
wk = pd.read_csv("data/weekly_sales.csv")
wk["lag1"], wk["lag52"] = wk["sales"].shift(1), wk["sales"].shift(52)

def terms(w, woy):                                   # trend, yearly cycle, holiday weeks
    X = pd.DataFrame({"trend": np.asarray(w)})
    for k in range(1, 5):
        X[f"s{k}"] = np.sin(2 * np.pi * k * X["trend"] / 52)
        X[f"c{k}"] = np.cos(2 * np.pi * k * X["trend"] / 52)
    for h in (47, 51, 52):
        X[f"week{h}"] = (np.asarray(woy) == h).astype(int)
    return sm.add_constant(X, has_constant="add")

fit, hold = wk[wk["week"] <= 156], wk[wk["week"] > 156]
snaive_fc = fit["sales"].to_numpy()[-52:]                                    # (1) same week last year
reg = sm.OLS(np.log(fit["sales"]).to_numpy(), terms(fit["week"], fit["week_of_year"])).fit()
reg_fc = np.exp(reg.predict(terms(hold["week"], hold["week_of_year"])))      # (2) regression
ets_fc = STLForecast(fit["sales"].to_numpy(), ExponentialSmoothing, period=52,
                     model_kwargs={"trend": "add", "damped_trend": True}).fit().forecast(52)  # (3)
F = ["week", "week_of_year", "lag1", "lag52"]
d = wk.dropna(subset=["lag52"])                      # weeks 53 to 208
forest = RandomForestRegressor(n_estimators=500, random_state=9, n_jobs=-1)
forest.fit(d.loc[d["week"] <= 156, F], d.loc[d["week"] <= 156, "sales"])
rf_fc, prev = [], fit["sales"].iloc[-1]
for _, row in hold.iterrows():                       # (4) last week's sales come from the forecast
    x = row[F].to_frame().T.astype(float)
    x["lag1"] = prev
    prev = forest.predict(x)[0]
    rf_fc.append(prev)
mape = lambda a, f: 100 * np.mean(np.abs(np.asarray(a) - np.asarray(f)) / np.asarray(a))
for name, fc in [("Seasonal naive", snaive_fc), ("Trend plus seasonal regression", reg_fc),
                 ("Seasonal decomposition + exponential smoothing", ets_fc),
                 ("Random forest with lags", rf_fc)]:
    print(f"{name}: {mape(hold['sales'], fc):.2f}%")
## ---- end ----
print(f"forest 2025 average forecast {np.mean(rf_fc):.0f} vs actual {hold['sales'].mean():.0f}")

block("randomcv")
## ---- book: randomcv ----
fold_w = d["random_fold"].to_numpy()                 # weeks assigned to folds at random
cv_pred = np.zeros(len(d))
for k in range(1, 6):
    out = fold_w == k
    f = RandomForestRegressor(n_estimators=500, random_state=k, n_jobs=-1)
    cv_pred[out] = f.fit(d.loc[~out, F], d.loc[~out, "sales"]).predict(d.loc[out, F])
print(f"Random 5-fold CV error of the forest: {mape(d['sales'], cv_pred):.2f}%")
## ---- end ----

block("foldschemes")
## ---- book: foldschemes ----
for name, cv in [("contiguous blocks of weeks", KFold(5)),       # five blocks in order, no shuffling
                 ("time-ordered folds", TimeSeriesSplit(5))]:    # each block predicted from earlier weeks only
    errs = []
    for tr_i, te_i in cv.split(d):
        f = RandomForestRegressor(n_estimators=500, random_state=1, n_jobs=-1)
        f.fit(d.iloc[tr_i][F], d.iloc[tr_i]["sales"])
        errs.append(mape(d.iloc[te_i]["sales"], f.predict(d.iloc[te_i][F])))
    print(f"Weekly forest, {name}: {np.mean(errs):.2f}%")
roll = []                                            # rolling origin: refit each week, forecast one week
for t in range(157, 209):
    f = RandomForestRegressor(n_estimators=300, random_state=t, n_jobs=-1)
    f.fit(d.loc[d["week"] < t, F], d.loc[d["week"] < t, "sales"])
    roll.append(f.predict(wk.loc[wk["week"] == t, F])[0])   # lag1 = the actual sales of week t - 1
print(f"Forest, rolling-origin one-week-ahead error in 2025: {mape(hold['sales'], roll):.2f}%")
## ---- end ----
# Exercise 11 (planted error): the forest's error on the weeks it was fitted to
fit_d = d[d["week"] <= 156]
print(f"Ex 11: forest in-sample error {mape(fit_d['sales'], forest.predict(fit_d[F])):.2f}%")
# Exercise 7: exponential smoothing with every setting at its default (no trend, no season, no warning)
es_default = ExponentialSmoothing(fit["sales"]).fit()
print(f"Ex 7: default exponential smoothing error {mape(hold['sales'], es_default.forecast(52)):.2f}%; "
      f"trend {es_default.model.trend}, seasonal {es_default.model.seasonal}")

# Refit on all four years
reg_all = sm.OLS(np.log(wk["sales"]).to_numpy(), terms(wk["week"], wk["week_of_year"])).fit()
print(f"annual growth {100*(np.exp(52*reg_all.params['trend'])-1):.1f}% (true 6.0%)")

pd.DataFrame({"week": wk["week"], "actual": wk["sales"],
              "forest": np.r_[np.full(156, np.nan), rf_fc],
              "regression": np.r_[np.full(156, np.nan), np.asarray(reg_fc)]}
             ).to_csv("figures/fig5_7_forecast.csv", index=False)   # drawn by python/ch05_figures.py
