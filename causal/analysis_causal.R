# Chapter 17 analyses: What Caused That?
# Run from inside the causal folder: Rscript analysis_causal.R
suppressPackageStartupMessages({
  library(dplyr); library(sandwich); library(lmtest); library(quadprog); library(ranger)
})
pct <- function(b) 100 * (exp(b) - 1)
truth <- read.csv("data/truth.csv")
tv <- setNames(truth$value, truth$quantity)

cat("\n===== 1. Store remodels =====\n")
rem <- read.csv("data/remodel.csv")
rem$log_sales <- log(rem$sales)
rem$post <- as.integer(rem$week >= 53)

# Naive comparison: remodeled stores versus other stores in 2025
naive <- rem %>% filter(week >= 53, group %in% c("remodel_2025", "other")) %>%
  group_by(group) %>% summarise(mean_log = mean(log_sales), mean_sales = mean(sales))
print(naive)
naive_gap <- naive$mean_log[naive$group == "remodel_2025"] - naive$mean_log[naive$group == "other"]
cat(sprintf("Naive 2025 gap: %.1f percent\n", pct(naive_gap)))

# 2x2 difference-in-differences with all other stores as the comparison
did_tab <- rem %>% filter(group %in% c("remodel_2025", "other")) %>%
  group_by(group, post) %>% summarise(m = mean(log_sales), .groups = "drop")
print(did_tab)
d_t <- with(did_tab, m[group == "remodel_2025" & post == 1] - m[group == "remodel_2025" & post == 0])
d_c <- with(did_tab, m[group == "other" & post == 1] - m[group == "other" & post == 0])
cat(sprintf("Change remodeled %.3f, change other %.3f, DiD %.3f log = %.1f percent\n",
  d_t, d_c, d_t - d_c, pct(d_t - d_c)))

# Same estimate as a regression with store and week fixed effects, clustered by store
ra <- rem %>% filter(group %in% c("remodel_2025", "other"))
m_did <- lm(log_sales ~ remodeled + factor(store_id) + factor(week), data = ra)
ct <- coeftest(m_did, vcov = vcovCL(m_did, cluster = ~store_id))["remodeled", ]
cat(sprintf("Regression DiD: %.4f (SE %.4f), %.1f percent\n", ct[1], ct[2], pct(ct[1])))

# Event study: quarter bins relative to the remodel (bin -1 = weeks 40-52 omitted)
ra$q <- floor((ra$week - 53) / 13)       # -4..3
ra$treat <- as.integer(ra$group == "remodel_2025")
for (k in setdiff(-4:3, -1)) ra[[paste0("ev_", ifelse(k < 0, paste0("m", -k), k))]] <-
  as.integer(ra$treat == 1 & ra$q == k)
evs <- grep("^ev_", names(ra), value = TRUE)
m_ev <- lm(as.formula(paste("log_sales ~", paste(evs, collapse = " + "),
  "+ factor(store_id) + factor(week)")), data = ra)
ev_ct <- coeftest(m_ev, vcov = vcovCL(m_ev, cluster = ~store_id))[evs, 1:2]
ev_out <- data.frame(quarter = c(-4, -3, -2, 0, 1, 2, 3), est = round(ev_ct[, 1], 3), se = round(ev_ct[, 2], 3))
print(ev_out, row.names = FALSE)

# Better comparison: stores chosen the same way but remodeled later (2026)
rb <- rem %>% filter(group %in% c("remodel_2025", "remodel_2026"))
m_did2 <- lm(log_sales ~ remodeled + factor(store_id) + factor(week), data = rb)
ct2 <- coeftest(m_did2, vcov = vcovCL(m_did2, cluster = ~store_id))["remodeled", ]
cat(sprintf("DiD vs 2026 stores: %.4f (SE %.4f), %.1f percent; truth %.1f percent\n",
  ct2[1], ct2[2], pct(ct2[1]), tv["remodel_effect_pct"]))
rb$q <- floor((rb$week - 53) / 13); rb$treat <- as.integer(rb$group == "remodel_2025")
for (k in setdiff(-4:3, -1)) rb[[paste0("ev_", ifelse(k < 0, paste0("m", -k), k))]] <-
  as.integer(rb$treat == 1 & rb$q == k)
m_ev2 <- lm(as.formula(paste("log_sales ~", paste(evs, collapse = " + "),
  "+ factor(store_id) + factor(week)")), data = rb)
ev2 <- coeftest(m_ev2, vcov = vcovCL(m_ev2, cluster = ~store_id))[evs, 1:2]
print(data.frame(quarter = c(-4, -3, -2, 0, 1, 2, 3), est = round(ev2[, 1], 3), se = round(ev2[, 2], 3)), row.names = FALSE)

# Pre-trend slopes by group (2024 only)
slopes <- rem %>% filter(week <= 52) %>% group_by(group) %>%
  summarise(weekly_growth_pct = 100 * coef(lm(log_sales ~ week))[2])
print(slopes)

cat("\n===== 2. Staggered app rollout =====\n")
roll <- read.csv("data/app_rollout.csv")
roll$log_sales <- log(roll$sales)
m_twfe <- lm(log_sales ~ app + factor(region) + factor(week), data = roll)
tw <- coeftest(m_twfe, vcov = vcovCL(m_twfe, cluster = ~region))["app", ]
cat(sprintf("TWFE: %.4f (SE %.4f) = %.1f percent\n", tw[1], tw[2], pct(tw[1])))
cat(sprintf("Truth: first 30 weeks %.1f percent; all treated weeks %.1f percent\n",
  tv["app_att_first30_pct"], tv["app_att_all_pct"]))

# Group-time effects with not-yet-treated regions as the comparison
cohorts <- sort(unique(roll$adopt_week))
mean_y <- roll %>% group_by(adopt_week, week) %>% summarise(y = mean(log_sales), .groups = "drop")
yget <- function(g, t) mean_y$y[mean_y$adopt_week == g & mean_y$week == t]
gt <- list()
for (g in cohorts) for (t in g:max(roll$week)) {
  ctrl <- cohorts[cohorts > t]                       # not yet treated at t
  if (length(ctrl) == 0) next
  ctrl_change <- mean(sapply(ctrl, function(c) yget(c, t) - yget(c, g - 1)))
  att <- (yget(g, t) - yget(g, g - 1)) - ctrl_change
  gt[[length(gt) + 1]] <- data.frame(cohort = g, week = t, e = t - g, att = att)
}
gt <- do.call(rbind, gt)
by_e <- gt %>% filter(e <= 29) %>% group_by(e) %>% summarise(att = mean(att), n_cohorts = n())
cs_first30 <- mean(by_e$att)
cat(sprintf("Group-time estimate, first 30 weeks: %.4f = %.1f percent (truth %.1f)\n",
  cs_first30, pct(cs_first30), tv["app_att_first30_pct"]))
print(by_e %>% filter(e %in% c(0, 9, 19, 29)) %>% mutate(att = round(att, 4), true = 0.0025 * (e + 1)))

# Which comparisons drive the TWFE estimate? Late versus early adopters
late_vs_early <- roll %>% filter(adopt_week %in% c(31, 61), week >= 31, week <= 90) %>%
  mutate(late = as.integer(adopt_week == 61), post = as.integer(week >= 61))
m_bad <- lm(log_sales ~ I(late * post) + factor(region) + factor(week), data = late_vs_early)
cat(sprintf("Cohort 61 versus already-treated cohort 31 (weeks 31-90): %.4f = %.1f percent\n",
  coef(m_bad)[2], pct(coef(m_bad)[2])))

cat("\n===== 3. Synthetic control for Westbury =====\n")
mk <- read.csv("data/markets.csv")
mk$log_sales <- log(mk$sales)
wide <- reshape(mk[, c("market", "week", "log_sales")], idvar = "week", timevar = "market", direction = "wide")
wide <- wide[order(wide$week), ]
Y <- as.matrix(wide[, -1]); colnames(Y) <- sub("log_sales.", "", colnames(Y))
pre <- wide$week < 79; post <- !pre
synth_w <- function(y1, Y0) {
  D <- crossprod(Y0); D <- D + diag(1e-8, ncol(Y0))
  d <- crossprod(Y0, y1)
  A <- cbind(rep(1, ncol(Y0)), diag(ncol(Y0)))
  b <- c(1, rep(0, ncol(Y0)))
  solve.QP(D, d, A, b, meq = 1)$solution
}
y1 <- Y[, "M01"]; Y0 <- Y[, colnames(Y) != "M01"]
w <- synth_w(y1[pre], Y0[pre, ])
names(w) <- colnames(Y0)
print(round(sort(w[w > 0.01], decreasing = TRUE), 3))
synth <- as.vector(Y0 %*% w)
gap <- y1 - synth
cat(sprintf("Pre-period fit (RMSE, log): %.4f\n", sqrt(mean(gap[pre]^2))))
cat(sprintf("Synthetic control effect: %.4f = %.1f percent (truth %.1f)\n",
  mean(gap[post]), pct(mean(gap[post])), tv["campaign_effect_pct"]))
avg_donor <- rowMeans(Y0)
did_avg <- (mean(y1[post]) - mean(y1[pre])) - (mean(avg_donor[post]) - mean(avg_donor[pre]))
cat(sprintf("DiD against the average of all 24 markets: %.4f = %.1f percent\n", did_avg, pct(did_avg)))
# Placebo test: pretend each donor was treated
ratio <- sapply(colnames(Y), function(m) {
  yy <- Y[, m]; YY <- Y[, colnames(Y) != m]
  ww <- synth_w(yy[pre], YY[pre, ]); g <- yy - as.vector(YY %*% ww)
  sqrt(mean(g[post]^2)) / sqrt(mean(g[pre]^2))
})
cat(sprintf("Westbury post/pre ratio %.1f; rank %d of %d\n", ratio["M01"],
  rank(-ratio)["M01"], length(ratio)))
write.csv(data.frame(week = wide$week, westbury = y1, synthetic = synth), "data/synth_path.csv", row.names = FALSE)

cat("\n===== 4. Gold status discontinuity =====\n")
gs <- read.csv("data/gold_status.csv")
gs$x <- gs$spend_2025 - 1000
m_glob <- lm(spend_2026 ~ gold + x, data = gs)
cat(sprintf("Global straight line, all members: %.1f (SE %.1f)\n",
  coef(m_glob)["gold"], sqrt(vcovHC(m_glob, type = "HC1")["gold", "gold"])))
local_ll <- function(d, h) {
  s <- d[abs(d$x) <= h, ]
  wts <- 1 - abs(s$x) / h
  m <- lm(spend_2026 ~ gold * x, data = s, weights = wts)
  c(est = unname(coef(m)["gold"]), se = sqrt(vcovHC(m, type = "HC1")["gold", "gold"]), n = nrow(s))
}
bw <- c(50, 100, 200, 400, 800)
rd_tab <- t(sapply(bw, function(h) local_ll(gs, h)))
print(data.frame(bandwidth = bw, est = round(rd_tab[, "est"], 1), se = round(rd_tab[, "se"], 1),
  n = rd_tab[, "n"]), row.names = FALSE)
cat(sprintf("Members $950-999: %d; $1000-1049: %d\n",
  sum(gs$spend_2025 >= 950 & gs$spend_2025 < 1000), sum(gs$spend_2025 >= 1000 & gs$spend_2025 < 1050)))

cat("\n===== 5. Coupon effects that differ across customers =====\n")
cp <- read.csv("data/coupon_test.csv")
te <- read.csv("data/coupon_true_effects.csv")
cp <- merge(cp, te, by = "customer_id")
cat(sprintf("Difference in means (all): %.2f; true average %.2f\n",
  mean(cp$spend_30d[cp$coupon == 1]) - mean(cp$spend_30d[cp$coupon == 0]), mean(cp$true_effect)))
set.seed(17)
idx <- sample(nrow(cp), nrow(cp) / 2)
tr <- cp[idx, ]; ho <- cp[-idx, ]
feats <- c("tenure_years", "past_spend", "visits_90d", "app_user", "deal_share")
fml <- as.formula(paste("spend_30d ~", paste(feats, collapse = " + ")))
rf1 <- ranger(fml, data = tr[tr$coupon == 1, ], num.trees = 500, seed = 1)
rf0 <- ranger(fml, data = tr[tr$coupon == 0, ], num.trees = 500, seed = 1)
ho$cate <- predict(rf1, ho)$predictions - predict(rf0, ho)$predictions
cat(sprintf("T-learner: corr(pred, true) = %.2f; sd pred %.1f vs sd true %.1f\n",
  cor(ho$cate, ho$true_effect), sd(ho$cate), sd(ho$true_effect)))
cat(sprintf("Share predicted negative %.1f%% vs truly negative %.1f%%\n",
  100 * mean(ho$cate < 0), 100 * mean(ho$true_effect < 0)))
ho$quint <- ntile(ho$cate, 5)
cal <- ho %>% group_by(quint) %>% summarise(predicted = mean(cate),
  observed = mean(spend_30d[coupon == 1]) - mean(spend_30d[coupon == 0]),
  true = mean(true_effect), n = n())
print(cal %>% mutate(across(c(predicted, observed, true), ~ round(.x, 1))))
# Targeting: coupon to the 40 percent with the largest predicted effect
k <- ceiling(0.4 * nrow(ho))
top <- order(-ho$cate)[1:k]
cat(sprintf("True average effect: everyone %.2f; top 40%% by prediction %.2f; best possible 40%% %.2f\n",
  mean(ho$true_effect), mean(ho$true_effect[top]), mean(sort(ho$true_effect, decreasing = TRUE)[1:k])))
write.csv(data.frame(customer_id = ho$customer_id, cate_r = ho$cate), "data/cate_r.csv", row.names = FALSE)

res <- data.frame(
  quantity = c("naive_pct", "did_other_pct", "did_2026_pct", "twfe_app_pct", "gt_first30_pct",
    "synth_pct", "did_avg_donor_pct", "rd_global", "rd_bw100", "rd_bw400", "tlearner_corr"),
  value = c(pct(naive_gap), pct(ct[1]), pct(ct2[1]), pct(tw[1]), pct(cs_first30),
    pct(mean(gap[post])), pct(did_avg), coef(m_glob)["gold"], rd_tab[2, "est"], rd_tab[4, "est"],
    cor(ho$cate, ho$true_effect)))
write.csv(res, "data/r_results.csv", row.names = FALSE)
