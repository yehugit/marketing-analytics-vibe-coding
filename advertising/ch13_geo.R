# Chapter 13: a geographic experiment for an online video campaign
# Run from this folder. Mossgrove Coffee is fictional; all data are simulated.
set.seed(1313)
n_mk <- 40
size <- round(exp(rnorm(n_mk, log(60), 0.7)))          # weekly baseline sales, thousand $
mk <- data.frame(market = sprintf("G%02d", 1:n_mk), size = size)
true_roas <- 1.2                                          # $ of sales per $ of extra spend (truth)
margin <- 0.35
cat(sprintf("Break-even return: $%.2f of sales per $1 of spend\n", 1 / margin))

# Pre period: 8 weeks; test period: 6 weeks. Sales vary with market-specific shocks.
pre  <- mk$size * 8 * exp(rnorm(n_mk, 0, 0.05))
trend <- exp(rnorm(n_mk, 0.02, 0.06))                    # each market's own drift into the test period
spend_per_k <- 0.06                                       # extra spend: $60 per $1,000 of weekly baseline sales, per week

assign_and_measure <- function(treated) {
  extra <- ifelse(treated, mk$size * spend_per_k * 6, 0)           # thousand $ over 6 weeks
  test  <- mk$size * 6 * trend + true_roas * extra + rnorm(n_mk, 0, 0.03 * mk$size * 6)
  data.frame(mk, pre = pre, test = test, extra = extra, treated = treated)
}

# The small test the team ran: two treated and two control markets of similar size
small_ids <- c(5, 12, 23, 31)
d_all <- assign_and_measure(seq_len(n_mk) %in% c(5, 23))
d_small <- d_all[small_ids, ]
naive <- with(d_small, (sum(test[treated]) - sum(test[!treated]) * sum(pre[treated]) / sum(pre[!treated])) /
                       sum(extra[treated]))
cat(sprintf("Small test (2 vs 2 markets), scaled difference: $%.2f of sales per $1\n", naive))
write.csv(d_small, "data/geo_small_test.csv", row.names = FALSE)

# How much does that estimate vary? Repeat the 2-vs-2 test on many random draws of the same four markets
# plus fresh noise, with the truth fixed.
rep_small <- replicate(4000, {
  tr <- seq_len(n_mk) %in% sample(small_ids, 2)
  d <- assign_and_measure(tr)[small_ids, ]
  with(d, (sum(test[treated]) - sum(test[!treated]) * sum(pre[treated]) / sum(pre[!treated])) / sum(extra[treated]))
})
cat(sprintf("Across 4,000 repeats of a 2-vs-2 test: middle 90%% of estimates %.2f to %.2f; share above break-even %.1f%%\n",
            quantile(rep_small, 0.05), quantile(rep_small, 0.95), 100 * mean(rep_small > 1 / margin)))

# The proper design: all 40 markets, randomized within matched pairs (paired by pre-period size)
pairs <- split(order(pre), rep(1:20, each = 2))
treated <- rep(FALSE, n_mk)
for (p in pairs) treated[sample(p, 1)] <- TRUE
d <- assign_and_measure(treated)
# Store the matched pair and each market's drift, so that the Python and R
# repeats (python/ch13_main.py, ch13_same_analysis_in_r.R) hold the drift fixed
d$pair <- rep(1:20, each = 2)[order(unlist(pairs))]
d$drift <- trend
write.csv(d, "data/geo_full_test.csv", row.names = FALSE)
# Geo-based regression (Vaver and Koehler 2011): test-period sales on pre-period sales and extra spend,
# weighted by 1 / pre-period sales
gbr <- lm(test ~ pre + extra, data = d, weights = 1 / pre)
ci <- confint(gbr)["extra", ]
cat(sprintf("Full test (20 vs 20 matched markets): $%.2f per $1, 95%% interval %.2f to %.2f\n",
            coef(gbr)["extra"], ci[1], ci[2]))

rep_full <- replicate(2000, {
  tr <- rep(FALSE, n_mk); for (p in pairs) tr[sample(p, 1)] <- TRUE
  dd <- assign_and_measure(tr)
  coef(lm(test ~ pre + extra, data = dd, weights = 1 / pre))["extra"]
})
cat(sprintf("Across 2,000 repeats of the full design: middle 90%% %.2f to %.2f; share above break-even %.1f%%\n",
            quantile(rep_full, 0.05), quantile(rep_full, 0.95), 100 * mean(rep_full > 1 / margin)))

png("figures/fig13_geo.png", width = 1800, height = 1200, res = 300)
par(mfrow = c(1, 2), mar = c(4, 4, 2, 1))
hist(rep_small, breaks = 60, main = "2 vs 2 markets", xlab = "Estimated $ per $1", col = "grey85", las = 1)
abline(v = c(true_roas, 1 / margin), lty = c(1, 2))
hist(rep_full, breaks = 40, main = "20 vs 20 matched markets", xlab = "Estimated $ per $1", col = "grey85", las = 1,
     xlim = range(rep_small[abs(rep_small) < 15]))
abline(v = c(true_roas, 1 / margin), lty = c(1, 2))
dev.off()
