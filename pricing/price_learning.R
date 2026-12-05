# Chapter 12: learning demand while pricing, and segment prices.
# A fictional online candle shop. All data are invented.
# Run from the chapter folder (pricing).
dir.create("data", showWarnings = FALSE)

a <- 500; b <- 12; cost <- 10; sd_e <- 40        # true weekly demand q = a - b p + e
true_best <- (a / b + cost) / 2
true_profit <- function(p) (p - cost) * (a - b * p)
cat(sprintf("TRUE best price $%.2f, weekly profit $%.0f\n", true_best, true_profit(true_best)))

# least squares slope and intercept (same as coef(lm(q ~ p)), written out for speed)
ols <- function(x, y) {
  sx <- sum((x - mean(x))^2)
  slope <- if (sx > 0) sum((x - mean(x)) * (y - mean(y))) / sx else NA
  c(mean(y) - slope * mean(x), slope)
}
run <- function(weeks = 104, explore = 0, seed) {
  set.seed(seed)
  p <- c(30, 31)                                 # two opening weeks near the old list price
  q <- a - b * p + rnorm(2, 0, sd_e)
  for (t in 3:weeks) {
    cf <- ols(p, q)
    bh <- -cf[2]; ah <- cf[1]
    est <- if (is.finite(bh) && bh > 0) (ah / bh + cost) / 2 else 30
    est <- min(max(est, 15), 40)                 # keep prices in a sensible range
    pt <- est + explore * ifelse(t %% 2 == 0, 1, -1)
    p <- c(p, pt)
    q <- c(q, a - b * pt + rnorm(1, 0, sd_e))
  }
  cf <- ols(p, q)
  bh <- -cf[2]; ah <- cf[1]
  est <- if (is.finite(bh) && bh > 0) (ah / bh + cost) / 2 else 30
  c(final_guess = min(max(est, 15), 40),
    final_slope = bh,
    regret = sum(true_profit(true_best) - true_profit(p)),
    next_year = 52 * (true_profit(true_best) - true_profit(min(max(est, 15), 40))))
}
sims <- 1000
greedy <- t(sapply(1:sims, function(s) run(explore = 0, seed = 5000 + s)))
varied <- t(sapply(1:sims, function(s) run(explore = 2, seed = 5000 + s)))
summ <- function(m, lab) {
  cat(sprintf("%-22s median slope %.1f (true 12); best guess off by > $2 in %.0f%% of runs; median profit lost $%.0f; mean loss next year at final guess $%.0f\n",
              lab, median(m[, "final_slope"]),
              100 * mean(abs(m[, "final_guess"] - true_best) > 2), median(m[, "regret"]), mean(m[, "next_year"])))
}
summ(greedy, "Always the best guess:")
summ(varied, "Best guess +/- $2:")
saveRDS(list(greedy = greedy, varied = varied), "data/learning_results.rds")

# ---- segment prices (third-degree price discrimination) ----
set.seed(1203)
# two visitor types with different true demand; returning customers are less price sensitive
seg <- data.frame(segment = c("new visitors", "returning customers"),
                  a = c(320, 230), b = c(9, 4))
seg$best_price <- (seg$a / seg$b + cost) / 2
seg$profit <- (seg$best_price - cost) * (seg$a - seg$b * seg$best_price)
single <- optimize(function(p) sum((p - cost) * pmax(seg$a - seg$b * p, 0)), c(10, 60), maximum = TRUE)
print(seg, row.names = FALSE)
cat(sprintf("One price for everyone: $%.2f, weekly profit $%.0f; separate prices: $%.0f (+%.1f%%)\n",
            single$maximum, single$objective, sum(seg$profit), 100 * (sum(seg$profit) / single$objective - 1)))
