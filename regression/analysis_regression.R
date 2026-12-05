# Chapter 4 analyses for Kestrel Valley Snacks (fictional, simulated data).
# Run from inside the regression/ folder: Rscript analysis_regression.R
suppressMessages({library(dplyr); library(ggplot2)})
options(width = 100)
weekly <- read.csv("data/weekly_sales.csv")
sy     <- read.csv("data/store_year.csv")
truth  <- read.csv("data/true_model.csv")
dir.create("figures", showWarnings = FALSE)
hr <- function(x) cat("\n==========", x, "==========\n")

# ---- 1. Opening case: store-level regression ----
hr("Opening case: store averages, price only")
m_open <- lm(log(avg_units) ~ log(avg_price), data = sy)
print(round(coef(summary(m_open)), 3))
cat("R-squared:", round(summary(m_open)$r.squared, 3), " n =", nrow(sy), "\n")

hr("Store averages: add income")
m_inc <- lm(log(avg_units) ~ log(avg_price) + log(income_k), data = sy)
print(round(coef(summary(m_inc)), 3))
cat("cor(log price, log income):", round(cor(log(sy$avg_price), log(sy$income_k)), 3), "\n")

hr("Influence: Cook's distance, top 3")
cd <- cooks.distance(m_inc)
top <- order(cd, decreasing = TRUE)[1:3]
print(data.frame(sy[top, c("store_id", "region", "income_k", "avg_units", "avg_price")], cooks_d = round(cd[top], 3)))
cat("residual of S121 (log points):", round(resid(m_inc)[sy$store_id == "S121"], 3), "\n")

hr("Store averages without flagship S121")
sy2 <- subset(sy, store_id != "S121")
m_inc2 <- lm(log(avg_units) ~ log(avg_price) + log(income_k), data = sy2)
print(round(coef(summary(m_inc2)), 3))

hr("Store averages without S121, add region (default reference)")
m_reg2 <- lm(log(avg_units) ~ log(avg_price) + log(income_k) + region, data = sy2)
print(round(coef(summary(m_reg2)), 3))

# ---- 2. Simple regression on weekly data ----
hr("Simple regression: weekly units on price")
m_simple <- lm(units ~ price, data = weekly)
print(summary(m_simple))

# ---- 3. Multiple regression in levels ----
hr("Multiple regression in levels")
m_lev <- lm(units ~ price + display + feature + ad_spend + income_k + region + holiday, data = weekly)
print(summary(m_lev))

# ---- 4. Log model, centered price, default region reference ----
weekly$lp <- log(weekly$price / 3.99)
weekly$li <- log(weekly$income_k / 65)
hr("Log model, default region reference (alphabetical: Midwest)")
m_log <- lm(log(units) ~ lp + display + feature + log1p(ad_spend) + li + region + holiday, data = weekly)
print(summary(m_log))
cat("levels(factor(region)):", levels(factor(weekly$region)), "\n")

hr("Log model with West as reference")
weekly$region_w <- relevel(factor(weekly$region), ref = "West")
m_logw <- lm(log(units) ~ lp + display + feature + log1p(ad_spend) + li + region_w + holiday, data = weekly)
print(round(coef(summary(m_logw)), 4))

# ---- 5. Interaction ----
hr("Log model with price x display interaction, West reference")
m_int <- lm(log(units) ~ lp * display + feature + log1p(ad_spend) + li + region_w + holiday, data = weekly)
print(round(coef(summary(m_int)), 4))
cat("R-squared:", round(summary(m_int)$r.squared, 4), " sigma:", round(summary(m_int)$sigma, 4), "\n")
est <- coef(m_int)
cmp <- data.frame(
  term = c("lp", "display", "feature", "lp:display", "log1p(ad_spend)", "li",
           "region_wNortheast", "region_wMidwest", "region_wSouth", "holiday"),
  truth_name = c("log_price", "display", "feature", "disp_x_price", "log1p_ad", "log_income",
                 "region_NE", "region_MW", "region_S", "holiday"))
cmp$estimate <- round(est[cmp$term], 3)
cmp$true <- truth$value[match(cmp$truth_name, truth$parameter)]
print(cmp)
cat("Price elasticity on display:", round(est["lp"] + est["lp:display"], 3), " (true -2.40)\n")
cat("Display lift at reference price, percent:", round(100 * (exp(est["display"]) - 1), 1), "\n")

hr("Same interaction with UNCENTERED log price")
m_unc <- lm(log(units) ~ log(price) * display + feature + log1p(ad_spend) + li + region_w + holiday, data = weekly)
print(round(coef(summary(m_unc))[c("log(price)", "display", "log(price):display"), ], 4))

# ---- 6. Advertising response and extrapolation ----
hr("Advertising: linear vs log1p, holding other terms at typical values")
m_adlin <- lm(log(units) ~ lp * display + feature + ad_spend + li + region_w + holiday, data = weekly)
m_adlev <- lm(units ~ price + display + feature + ad_spend + income_k + region + holiday, data = weekly)
cat("ad range in data:", range(weekly$ad_spend), "\n")
cat("levels-model ad coefficient (units per $100):", round(coef(m_adlev)["ad_spend"], 3), "\n")
base <- data.frame(lp = 0, price = 3.99, display = 0, feature = 0, li = 0, income_k = 65,
                   region_w = factor("West", levels = levels(weekly$region_w)), region = "West", holiday = 0)
grid <- data.frame(ad_spend = c(0, 20, 40, 80, 120))
nd <- cbind(base[rep(1, nrow(grid)), ], grid)
smear_int <- mean(exp(resid(m_int)))
tv <- truth$value; names(tv) <- truth$parameter
true_mean <- exp(tv["intercept"] + tv["log1p_ad"] * log1p(nd$ad_spend) + tv["sigma"]^2 / 2)
out <- data.frame(ad_spend = nd$ad_spend,
                  levels_model = round(predict(m_adlev, nd), 1),
                  log1p_model = round(exp(predict(m_int, nd)) * smear_int, 1),
                  truth = round(true_mean, 1))
print(out)
cat("Gain from 40 to 120, levels model:", round(out$levels_model[5] - out$levels_model[3], 1),
    " log1p model:", round(out$log1p_model[5] - out$log1p_model[3], 1),
    " truth:", round(out$truth[5] - out$truth[3], 1), "\n")
# chain: 120 stores x 52 weeks of gain, per $ of extra spend
extra_spend_week <- (120 - 40) * 100   # dollars per region-week
cat("Extra spend per region-week ($):", extra_spend_week, "\n")

# ---- 7. Diagnostics ----
hr("Residual spread: levels vs log model, by fitted-value fifth")
lev_res <- data.frame(fit = fitted(m_lev), res = resid(m_lev))
lev_res$q <- ntile(lev_res$fit, 5)
print(lev_res %>% group_by(q) %>% summarise(mean_fit = round(mean(fit)), sd_res = round(sd(res), 1), mean_res = round(mean(res), 1)))
log_res <- data.frame(fit = fitted(m_int), res = resid(m_int))
log_res$q <- ntile(log_res$fit, 5)
print(log_res %>% group_by(q) %>% summarise(mean_fit = round(mean(fit), 2), sd_res = round(sd(res), 3), mean_res = round(mean(res), 3)))

hr("Variance inflation factors (computed directly)")
X <- model.matrix(m_logw)[, -1]
vif <- sapply(colnames(X), function(j) { r2 <- summary(lm(X[, j] ~ X[, -which(colnames(X) == j)]))$r.squared; 1 / (1 - r2) })
print(round(vif, 2))
cat("cor(display, feature):", round(cor(weekly$display, weekly$feature), 3), "\n")

hr("Collinearity: display and feature estimated on 10 random samples of 400 weeks")
# The samples were drawn once with set.seed(4142) and stored as columns sample_1..sample_10
# (see add_sample_columns.R), so R and Python use the same rows.
sub <- t(sapply(1:10, function(i) {
  d <- weekly[weekly[[paste0("sample_", i)]] == 1, ]
  m <- lm(log(units) ~ lp + display + feature + log1p(ad_spend) + li + region_w + holiday, data = d)
  c(display = coef(m)[["display"]], feature = coef(m)[["feature"]], sum = coef(m)[["display"]] + coef(m)[["feature"]])
}))
print(round(sub, 3))
cat("range display:", round(range(sub[, 1]), 3), " range feature:", round(range(sub[, 2]), 3),
    " range sum:", round(range(sub[, 3]), 3), "\n")

# ---- 8. Prediction for a new store-week ----
hr("Prediction for a new store-week (West, income 70, price 3.49 on display with feature, ad 25, not holiday)")
newwk <- data.frame(lp = log(3.49 / 3.99), display = 1, feature = 1, ad_spend = 25, li = log(70 / 65),
                    region_w = factor("West", levels = levels(weekly$region_w)), holiday = 0)
ci <- predict(m_int, newwk, interval = "confidence")
pi <- predict(m_int, newwk, interval = "prediction")
print(round(rbind(confidence = ci, prediction = pi), 4))
cat("units, median (exp of log prediction):", round(exp(ci[1])), "\n")
cat("units, mean with smearing factor", round(smear_int, 4), ":", round(exp(ci[1]) * smear_int), "\n")
cat("confidence interval for typical units:", round(exp(ci[2:3]) * smear_int), "\n")
cat("95% range for this week's units:", round(exp(pi[2:3])), "\n")
mu_true <- tv["intercept"] + tv["log_price"] * newwk$lp + tv["display"] + tv["feature"] +
  tv["disp_x_price"] * newwk$lp + tv["log1p_ad"] * log1p(25) + tv["log_income"] * newwk$li
cat("true mean units:", round(exp(mu_true + tv["sigma"]^2 / 2)), " true median:", round(exp(mu_true)), "\n")

# ---- figures ----
p1d <- rbind(data.frame(model = "Units (levels)", fitted = fitted(m_lev), resid = resid(m_lev) / sd(resid(m_lev))),
             data.frame(model = "Log units", fitted = fitted(m_int), resid = resid(m_int) / sd(resid(m_int))))
set.seed(1); p1d <- p1d[sample(nrow(p1d), 3000), ]
g1 <- ggplot(p1d, aes(fitted, resid)) + geom_point(alpha = 0.25, size = 0.8) + geom_hline(yintercept = 0) +
  facet_wrap(~model, scales = "free_x") + labs(x = "Fitted value", y = "Residual (standardized)") + theme_minimal()
ggsave("figures/fig4_1_residuals.png", g1, width = 7, height = 3.2, dpi = 300)

ad_grid <- data.frame(ad_spend = seq(0, 120, by = 2))
ndg <- cbind(base[rep(1, nrow(ad_grid)), ], ad_grid)
p2d <- rbind(data.frame(ad = ad_grid$ad_spend, units = predict(m_adlev, ndg), line = "Straight-line model"),
             data.frame(ad = ad_grid$ad_spend, units = exp(predict(m_int, ndg)) * smear_int, line = "Model in log(1 + ad)"),
             data.frame(ad = ad_grid$ad_spend, units = exp(tv["intercept"] + tv["log1p_ad"] * log1p(ad_grid$ad_spend) + tv["sigma"]^2 / 2), line = "True response"))
g2 <- ggplot(p2d, aes(ad, units, linetype = line)) + geom_line() + annotate("rect", xmin = 0, xmax = 40, ymin = -Inf, ymax = Inf, alpha = 0.1) +
  labs(x = "Weekly local advertising (hundreds of dollars)", y = "Units per store-week", linetype = NULL) +
  annotate("text", x = 20, y = max(p2d$units), label = "range of the data", vjust = 1) + theme_minimal() + theme(legend.position = "bottom")
ggsave("figures/fig4_2_ad_extrapolation.png", g2, width = 6.5, height = 4, dpi = 300)

pg <- expand.grid(price = seq(2.79, 4.99, by = 0.05), display = c(0, 1))
pg$lp <- log(pg$price / 3.99); pg$feature <- pg$display; pg$ad_spend <- 20; pg$li <- 0; pg$holiday <- 0
pg$region_w <- factor("West", levels = levels(weekly$region_w))
pg$units <- exp(predict(m_int, pg)) * smear_int
pg$Display <- ifelse(pg$display == 1, "On display (with feature)", "Not on display")
g3 <- ggplot(pg, aes(price, units, linetype = Display)) + geom_line() + labs(x = "Shelf price ($)", y = "Predicted units per store-week", linetype = NULL) +
  theme_minimal() + theme(legend.position = "bottom")
ggsave("figures/fig4_3_interaction.png", g3, width = 6.5, height = 4, dpi = 300)
cat("\nfigures written\n")
