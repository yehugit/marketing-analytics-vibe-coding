# Chapter 21: reallocating a fixed weekly budget across the four channels.
source("mmm_functions.R")
d <- read.csv("data/larchmont_weekly.csv")
bay <- readRDS("data/bayes.rds")
truth <- read.csv("data/truth_params.csv")
tp <- setNames(truth$value, truth$param)
margin <- 0.45
avg <- c(tv = mean(d$tv), search = mean(d$search), social = mean(d$social), display = mean(d$display))
budget <- sum(avg)
hist_max <- c(tv = max(d$tv), search = max(d$search), social = max(d$social), display = max(d$display))
cat(sprintf("Average weekly spend: TV %.1f, search %.1f, social %.1f, display %.1f; total %.1f ($ thousands)\n",
            avg[1], avg[2], avg[3], avg[4], budget))
cat("Highest weekly spend observed:", round(hist_max, 1), "\n")

# Weekly sales produced by a steady weekly spend x (TV adstock settles at x / (1 - carryover))
weekly_hill <- function(x, q) c(
  tv = q$b_tv * hill(x[1] / (1 - q$lam), q$K_tv), search = q$b_search * hill(x[2], q$K_search),
  social = q$b_social * hill(x[3], q$K_social), display = q$b_display * hill(x[4], q$K_display))
q_true <- list(lam = tp["lam_tv"], b_tv = tp["b_tv"], K_tv = tp["K_tv"], b_search = tp["b_search"],
  K_search = tp["K_search"], b_social = tp["b_social"], K_social = tp["K_social"],
  b_display = tp["b_display"], K_display = tp["K_display"])
true_sales <- function(x) sum(weekly_hill(x, q_true))

# Optimize shares of the fixed budget (softmax keeps spend positive and the total fixed)
allocate <- function(f, lo = rep(0, 4), hi = rep(Inf, 4)) {
  obj <- function(z) { x <- budget * exp(z) / sum(exp(z))
    pen <- sum(pmax(0, lo - x)^2 + pmax(0, x - hi)^2) * 1e3
    -f(x) + pen }
  z <- optim(log(avg), obj, control = list(maxit = 20000, reltol = 1e-12))$par
  setNames(budget * exp(z) / sum(exp(z)), names(avg))
}

# ---- The assistant's model: square-root response curves --------------------
comp_sqrt <- function(p, d) { woy <- ((d$week - 1) %% 52) + 1
  base <- p[1] + p[2] * sin(2 * pi * woy / 52) + p[3] * cos(2 * pi * woy / 52) + p[4] * d$holiday + p[5] * d$price
  lam <- plogis(p[6])
  base + p[7] * sqrt(adstock(d$tv, lam)) + p[8] * sqrt(d$search) + p[9] * sqrt(d$social) + p[10] * sqrt(d$display) }
sse_sqrt <- function(p) sum((d$sales - comp_sqrt(p, d))^2)
f_sqrt <- optim(c(mean(d$sales), 0, 0, 100, -50, 0, 10, 10, 10, 10), sse_sqrt,
                method = "BFGS", control = list(maxit = 5000))
p_sqrt <- f_sqrt$par
r2 <- function(s) 1 - s / sum((d$sales - mean(d$sales))^2)
cat(sprintf("\nSquare-root model R-squared %.3f; calibrated saturation model R-squared %.3f\n",
            r2(f_sqrt$value), r2(sse(bay$p_bayes, d))))
weekly_sqrt <- function(x) { lam <- plogis(p_sqrt[6])
  c(tv = p_sqrt[7] * sqrt(x[1] / (1 - lam)), search = p_sqrt[8] * sqrt(x[2]),
    social = p_sqrt[9] * sqrt(x[3]), display = p_sqrt[10] * sqrt(x[4])) }

plan_sqrt <- allocate(function(x) sum(weekly_sqrt(x)))
q_bay <- unpack(bay$p_bayes)
plan_safe <- allocate(function(x) sum(weekly_hill(x, q_bay)), lo = 0.5 * avg, hi = pmin(1.5 * avg, hist_max))

report <- function(name, x, model_f) {
  pred_gain <- model_f(x) - model_f(avg)
  true_gain <- true_sales(x) - true_sales(avg)
  cat(sprintf("%-22s TV %6.1f  search %5.1f  social %5.1f  display %5.1f | predicted %+6.1f, true %+6.1f sales/week; true profit %+6.1f/week\n",
              name, x[1], x[2], x[3], x[4], pred_gain, true_gain, margin * true_gain))
}
cat("\nWeekly plans ($ thousands) and change in weekly sales versus the current plan\n")
report("Square-root, no limits", plan_sqrt, function(x) sum(weekly_sqrt(x)))
report("Calibrated, in range", plan_safe, function(x) sum(weekly_hill(x, q_bay)))
plan_best <- allocate(true_sales)
report("Best possible (truth)", plan_best, true_sales)

# Posterior uncertainty about the gain from the in-range plan
gain_draws <- apply(bay$draws, 1, function(p) { q <- unpack(p)
  sum(weekly_hill(plan_safe, q)) - sum(weekly_hill(avg, q)) })
cat(sprintf("\nIn-range plan, posterior gain in weekly sales: median %.1f, 90%% interval %.1f to %.1f; P(gain > 0) = %.2f\n",
            median(gain_draws), quantile(gain_draws, 0.05), quantile(gain_draws, 0.95), mean(gain_draws > 0)))
cat(sprintf("Annual profit gain (x52 x margin): median %.0f, 90%% interval %.0f to %.0f ($ thousands)\n",
            52 * margin * median(gain_draws), 52 * margin * quantile(gain_draws, 0.05), 52 * margin * quantile(gain_draws, 0.95)))
saveRDS(list(avg = avg, plan_sqrt = plan_sqrt, plan_safe = plan_safe, plan_best = plan_best,
             p_sqrt = p_sqrt, gain_draws = gain_draws), "data/allocation.rds")
