# Chapter 17. Causal Inference from Observational Data: What Caused That?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The chapter's analyses translate directly into R. Regressions with fixed effects use lm with factor terms for stores and weeks and clustered standard errors from the sandwich package, the synthetic control weights come from the quadratic programming solver in quadprog, and the T-learner uses the ranger random forest with its default settings. The causal forest comes from the grf package, R's standard implementation.

The R results come from a condensed translation of the chapter's code; Table 17.1, after its output, sets them beside the Python results:

> **Prompt**
>
> Translate the chapter's Python analyses into R: the remodel difference-in-differences against the 2026 stores with standard errors clustered by store, the two-way fixed effects and group-time estimates for the app, the synthetic control for Westbury, the global and $100 local estimates for gold status, and the T-learner for the coupon test with its predicted and true effects by fifths. Then estimate the coupon effects with a causal forest, with a fixed random seed and a single thread so the output can be reproduced, and report its correlation with the true effects, its spread, its predicted, observed, and true effects by fifths, and the true average effect for the 40 percent of members with the largest estimates. Use the same training and test members.

```r
suppressPackageStartupMessages({ library(dplyr); library(sandwich); library(lmtest)
  library(quadprog); library(ranger) })
pct <- function(b) 100 * (exp(b) - 1)
did <- function(d, f, cl) { m <- lm(f, data = d); coeftest(m, vcov = vcovCL(m, cluster = d[[cl]]))[2, 1:2] }

rem <- read.csv("data/remodel.csv") %>% mutate(log_sales = log(sales))
r1 <- did(filter(rem, group != "other"), log_sales ~ remodeled + factor(store_id) + factor(week), "store_id")
roll <- read.csv("data/app_rollout.csv") %>% mutate(log_sales = log(sales))
r2 <- did(roll, log_sales ~ app + factor(region) + factor(week), "region")
y <- roll %>% group_by(adopt_week, week) %>% summarise(y = mean(log_sales), .groups = "drop")
yg <- function(g, t) y$y[y$adopt_week == g & y$week == t]
w0 <- sort(unique(roll$adopt_week)); gt <- NULL
for (g in w0) for (t in g:(g + 29)) { ctrl <- w0[w0 > t]; if (length(ctrl) == 0) next
  gt <- rbind(gt, c(e = t - g, att = (yg(g, t) - yg(g, g - 1)) -
    mean(sapply(ctrl, function(c) yg(c, t) - yg(c, g - 1))))) }
cat(sprintf("Remodel vs 2026 stores: %.1f%% (SE %.4f); app TWFE: %.1f%%; group-time: %.1f%%\n",
  pct(r1[1]), r1[2], pct(r2[1]), pct(mean(tapply(gt[, "att"], gt[, "e"], mean)))))

mk <- read.csv("data/markets.csv"); mk$log_sales <- log(mk$sales)
Y <- tidyr::pivot_wider(mk[, c("week", "market", "log_sales")], names_from = market,
  values_from = log_sales) %>% arrange(week)
pre <- Y$week < 79; y1 <- Y$M01; Y0 <- as.matrix(Y[, setdiff(names(Y), c("week", "M01"))])
D <- crossprod(Y0[pre, ]) + diag(1e-8, ncol(Y0))        # quadratic program for the weights
w <- solve.QP(D, crossprod(Y0[pre, ], y1[pre]), cbind(1, diag(ncol(Y0))),
  c(1, rep(0, ncol(Y0))), meq = 1)$solution
gap <- y1 - Y0 %*% w
cat(sprintf("Synthetic control: %.1f%%; largest weight %s %.3f\n",
  pct(mean(gap[!pre])), colnames(Y0)[which.max(w)], max(w)))

gs <- read.csv("data/gold_status.csv") %>% mutate(x = spend_2025 - 1000)
g1 <- coef(lm(spend_2026 ~ gold + x, data = gs))["gold"]
s <- filter(gs, abs(x) <= 100)
g2 <- coef(lm(spend_2026 ~ gold * x, data = s, weights = 1 - abs(s$x) / 100))["gold"]
cat(sprintf("Gold status: global line $%.1f; local lines within $100 $%.1f\n", g1, g2))

cp <- merge(read.csv("data/coupon_test.csv"), read.csv("data/coupon_true_effects.csv"))
fml <- spend_30d ~ tenure_years + past_spend + visits_90d + app_user + deal_share
tr <- filter(cp, split == "train"); ho <- filter(cp, split == "test")
rf1 <- ranger(fml, data = filter(tr, coupon == 1), num.trees = 500, seed = 1)
rf0 <- ranger(fml, data = filter(tr, coupon == 0), num.trees = 500, seed = 1)
ho$cate <- predict(rf1, ho)$predictions - predict(rf0, ho)$predictions
cat(sprintf("T-learner: corr %.2f, sd %.1f (true sd %.1f)\n",
  cor(ho$cate, ho$true_effect), sd(ho$cate), sd(ho$true_effect)))
ho %>% mutate(fifth = ntile(cate, 5)) %>% group_by(fifth) %>%
  summarise(predicted = round(mean(cate), 1), true = round(mean(true_effect), 1)) %>%
  as.data.frame() %>% print(row.names = FALSE)

X <- as.matrix(tr[, c("tenure_years", "past_spend", "visits_90d", "app_user", "deal_share")])
cf <- grf::causal_forest(X, tr$spend_30d, tr$coupon, num.trees = 2000, seed = 1, num.threads = 1)
ho$cate_cf <- predict(cf, as.matrix(ho[, colnames(X)]))$predictions
cat(sprintf("Causal forest: corr %.2f, sd %.1f (true sd %.1f)\n",
  cor(ho$cate_cf, ho$true_effect), sd(ho$cate_cf), sd(ho$true_effect)))
ho %>% mutate(fifth = ntile(cate_cf, 5)) %>% group_by(fifth) %>%
  summarise(predicted = round(mean(cate_cf), 1),
    observed = round(mean(spend_30d[coupon == 1]) - mean(spend_30d[coupon == 0]), 1),
    true = round(mean(true_effect), 1)) %>% as.data.frame() %>% print(row.names = FALSE)
k <- ceiling(0.4 * nrow(ho))
cat(sprintf("Top 40%% by estimate: true effect %.2f (best possible %.2f)\n",
  mean(ho$true_effect[order(-ho$cate_cf)][1:k]), mean(sort(ho$true_effect, decreasing = TRUE)[1:k])))
```

Running it prints:

```text
Remodel vs 2026 stores: 5.4% (SE 0.0032); app TWFE: 0.0%; group-time: 3.9%
Synthetic control: 9.2%; largest weight M11 0.213
Gold status: global line $58.9; local lines within $100 $124.2
T-learner: corr 0.50, sd 10.2 (true sd 5.6)
 fifth predicted true
     1     -12.2 -1.3
     2      -3.4  0.6
     3       2.1  2.5
     4       7.5  4.0
     5      16.3  6.5
Causal forest: corr 0.81, sd 5.0 (true sd 5.6)
 fifth predicted observed true
     1      -4.4     -3.7 -3.7
     2      -1.2      2.6 -0.3
     3       1.7      2.9  2.1
     4       5.4      7.1  5.2
     5       9.4      8.8  9.0
Top 40% by estimate: true effect 7.09 (best possible 7.93)
```

The R T-learner's table by fifths shows the same overstatement as the Python one, a little larger: its top fifth is predicted at $16.30 against a true $6.50. The R causal forest's table stays close to the truth: its predicted and true effects agree to within $1 in every fifth, and its predicted and observed effects, which carry the noise of the test, to within about $4.

**Table 17.1.** Chapter 17 results in Python and R against the true values

| Analysis | Python | R | True value |
|---|---|---|---|
| Remodel effect, against 2026 stores | 5.4% (SE 0.0032) | 5.4% (SE 0.0032) | 6.0% |
| App, two-way fixed effects | 0.0% | 0.0% | 4.0% (first 30 weeks) |
| App, group-time, first 30 weeks | 3.9% | 3.9% | 4.0% |
| Westbury, synthetic control | 9.2% | 9.2% | 8.3% |
| Westbury, largest donor weight | M11, 0.213 | M11, 0.213 | built from M05, M12, M20 |
| Gold status, global straight line | $58.9 | $58.9 | $120 |
| Gold status, local lines within $100 | $124.2 | $124.2 | $120 |
| Coupon, T-learner: correlation with truth, spread | 0.59, $8.5 | 0.50, $10.2 | 1.00, $5.6 |
| Coupon, causal forest: correlation with truth, spread | 0.72, $5.4 | 0.81, $5.0 | 1.00, $5.6 |

The regression-based estimates agree to every digit shown, including the clustered standard errors, because statsmodels and R's sandwich package apply the same small-sample adjustment by default. That agreement should not be taken for granted; other packages in both languages adjust clustered standard errors differently, so a report should say which adjustment it used. Both languages also reproduce both of the chapter's errors exactly, the zero from two-way fixed effects and the $59 from the global line. Translating a flawed analysis faithfully produces the same flawed answer, which is why translation is a check on code and not on design.

The synthetic control weights agree to three decimals. R solves for them with a quadratic programming solver, and the Python code gives a general-purpose optimizer the gradient and a very tight tolerance. With that optimizer's default tolerance, Python stops early at a slightly different mixture (a largest weight of 0.201 for M11 rather than 0.213) whose effect still rounds to 9.2 percent. This is the chapter's point about the weights themselves: many mixtures fit the pre-period almost equally well, and only the estimated effect should be reported as a finding.

The first gap is in the T-learner, and it comes from randomness and from how each library grows its trees. Both versions train on the same members, marked in the split column, and both use 500 trees that consider two of the five member traits at each split. But each library draws its own random samples, ranger stops splitting a node that holds fewer than five members while the Python code requires at least five members in every leaf, and ranger's results even shift slightly when the training rows come in a different order. The R estimates spread wider ($10.20 against the true $5.60, compared with $8.50 in Python) and rank members a little worse (a correlation of 0.50 against 0.59). Neither version is wrong. Both show that an effect defined as the difference between two predictions inherits the noise of each, and that its size depends on settings that look harmless.

The causal forests differ too, and on this case R comes out ahead: its estimates rank members better (a correlation of 0.81 against 0.72), spread $5.00 against the true $5.60, and its top 40 percent by estimate have a true average effect of $7.09 against $6.68 in Python, out of a best possible $7.93. R's grf and the Python causal forest use different algorithms and different random draws, so their numbers differ. Both first remove what the member traits predict about spending and about receiving the coupon, then grow trees that split on differences in effect, but they make those first predictions differently, choose splits differently, and grow different numbers of trees (2,000 in R, 500 in Python). Rerunning either with another random seed moves its correlation by only a few hundredths, so most of the gap comes from the algorithms, not from chance. That makes the ranking a finding about these data and these settings, not a verdict on the two packages: on another case, or with other tuning, the order could reverse.
