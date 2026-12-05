# Chapter 17: the same analyses in R, for comparison with Python.
# Run from inside the causal folder: Rscript r/ch17_translation.R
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
