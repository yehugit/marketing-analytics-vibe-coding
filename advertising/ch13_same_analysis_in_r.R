# Chapter 13, "Same Analysis in R": the carryover estimation, the break-even
# search, the Monte Carlo simulation and the repeated geographic test of
# python/ch13_main.py, translated to R.
# Run from this folder: Rscript ch13_same_analysis_in_r.R
mossgrove <- read.csv("data/mossgrove_weekly.csv")

adstock <- function(spend, lambda) {
  stock <- numeric(length(spend)); stock[1] <- spend[1]
  for (t in 2:length(spend)) stock[t] <- spend[t] + lambda * stock[t - 1]
  stock
}
grid <- seq(0, 0.95, by = 0.01)
sse <- sapply(grid, function(l) {
  mossgrove$adstock <- adstock(mossgrove$spend, l)
  sum(resid(lm(sales ~ adstock + holiday, data = mossgrove))^2)
})
best <- grid[which.min(sse)]
mossgrove$adstock <- adstock(mossgrove$spend, best)
b <- coef(lm(sales ~ adstock + holiday, data = mossgrove))[["adstock"]]
print(round(c(lambda = best, beta = b, sales_per_dollar = b / (1 - best),
              roi = 0.35 * b / (1 - best) - 1), 3))

campaign_roi <- function(impressions, price_per_k, ctr, cvr, profit_per_order) {
  cost <- impressions / 1000 * price_per_k
  (impressions * ctr * cvr * profit_per_order - cost) / cost
}
be <- uniroot(function(ctr) campaign_roi(2e6, 6, ctr, 0.035, 22),
              interval = c(0, 0.05), tol = 1e-10)$root
cat(sprintf("Break-even click-through rate: %.4f%%\n", 100 * be))

set.seed(3034)
roi_draw <- campaign_roi(2e6, 6, rbeta(10000, 9 * 20, 991 * 20),
                         rbeta(10000, 35 * 2, 965 * 2), 22)
cat(sprintf("Monte Carlo: mean return %.1f%%, chance of a loss %.1f%%\n",
            100 * mean(roi_draw), 100 * mean(roi_draw < 0)))

# Geographic test: the full design and 2,000 repeats. Like the Python code,
# each repeat keeps every market's size, pre-period sales and drift (the drift
# column of the data) fixed and draws a new assignment and fresh noise.
geo <- read.csv("data/geo_full_test.csv")
gbr <- lm(test ~ pre + extra, data = geo, weights = 1 / pre)
ci <- confint(gbr)["extra", ]
cat(sprintf("Full test (20 vs 20 matched markets): $%.2f per $1, 95%% interval %.2f to %.2f\n",
            coef(gbr)[["extra"]], ci[1], ci[2]))
set.seed(1313)
rep_full <- replicate(2000, {
  treated <- rep(FALSE, nrow(geo))
  for (p in split(seq_len(nrow(geo)), geo$pair)) treated[p[sample(2, 1)]] <- TRUE
  extra <- ifelse(treated, geo$size * 0.06 * 6, 0)
  test <- geo$size * 6 * geo$drift + 1.20 * extra + rnorm(nrow(geo), 0, 0.03 * geo$size * 6)
  coef(lm(test ~ geo$pre + extra, weights = 1 / geo$pre))[["extra"]]
})
cat(sprintf("Across 2,000 repeats of the full design: middle 90%% %.2f to %.2f; share above break-even %.1f%%\n",
            quantile(rep_full, 0.05), quantile(rep_full, 0.95), 100 * mean(rep_full > 1 / 0.35)))
