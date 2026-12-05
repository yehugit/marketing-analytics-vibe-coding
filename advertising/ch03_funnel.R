# Chapter 3: a campaign's return from its funnel, uncertainty, and break-even values

# Inputs for Mossgrove Coffee's proposed display campaign (illustrative)
campaign <- list(impressions = 2000000, price_per_k = 6.00,
                 ctr = 0.009, cvr = 0.035, profit_per_order = 22)

campaign_roi <- function(impressions, price_per_k, ctr, cvr, profit_per_order) {
  cost   <- impressions / 1000 * price_per_k
  orders <- impressions * ctr * cvr
  profit <- orders * profit_per_order
  (profit - cost) / cost
}

base <- do.call(campaign_roi, campaign)
cat(sprintf("Cost $%s, orders %.0f, return %.1f%%\n",
            format(2000000 / 1000 * 6, big.mark = ","),
            2000000 * 0.009 * 0.035, 100 * base))

# Compounding: improve each rate by 10 percent, then both
grid <- expand.grid(ctr = campaign$ctr * c(1, 1.1), cvr = campaign$cvr * c(1, 1.1))
grid$orders <- campaign$impressions * grid$ctr * grid$cvr
grid$return_pct <- 100 * campaign_roi(campaign$impressions, campaign$price_per_k,
                                      grid$ctr, grid$cvr, campaign$profit_per_order)
print(round(grid, 4))

# Uncertainty: the click-through and conversion rates are estimates.
# Draw plausible values from beta distributions centered on the estimates.
set.seed(3034)
n <- 10000
ctr_draw <- rbeta(n, 9 * 20, 991 * 20)       # mean 0.009, sd about 0.0007
cvr_draw <- rbeta(n, 35 * 2, 965 * 2)        # mean 0.035, sd about 0.0041
roi_draw <- campaign_roi(campaign$impressions, campaign$price_per_k,
                         ctr_draw, cvr_draw, campaign$profit_per_order)
cat(sprintf("\nMean return %.1f%%; 5th to 95th percentile %.1f%% to %.1f%%\n",
            100 * mean(roi_draw), 100 * quantile(roi_draw, 0.05), 100 * quantile(roi_draw, 0.95)))
cat(sprintf("Probability the campaign loses money: %.1f%%\n", 100 * mean(roi_draw < 0)))
cat(sprintf("sd of ctr draws %.5f, sd of cvr draws %.5f\n", sd(ctr_draw), sd(cvr_draw)))

png("figures/fig3_roi_simulation.png", width = 1800, height = 1000, res = 300)
par(mar = c(4, 4.5, 1, 1))
hist(100 * roi_draw, breaks = 50, col = "gray80", border = "white",
     xlab = "Return on the campaign (percent)", main = "")
abline(v = 0, lty = 2, lwd = 2)
dev.off()

# Working backward: the click-through rate at which the campaign breaks even
gap_ctr <- function(ctr) campaign_roi(campaign$impressions, campaign$price_per_k,
                                      ctr, campaign$cvr, campaign$profit_per_order) - 0
be_ctr <- uniroot(gap_ctr, interval = c(0, 0.05), tol = 1e-10)$root
cat(sprintf("\nBreak-even click-through rate: %.4f%%\n", 100 * be_ctr))

# The highest price per thousand impressions that still earns a 25 percent return
gap_price <- function(p) campaign_roi(campaign$impressions, p, campaign$ctr,
                                      campaign$cvr, campaign$profit_per_order) - 0.25
max_price <- uniroot(gap_price, interval = c(0.01, 50), tol = 1e-10)$root
cat(sprintf("Highest price per thousand for a 25%% return: $%.4f\n", max_price))

# A target (a 20,000 percent return) no click-through rate between 0 and 100 percent can reach
gap_absurd <- function(ctr) campaign_roi(campaign$impressions, campaign$price_per_k,
                                         ctr, campaign$cvr, campaign$profit_per_order) - 200
res <- try(uniroot(gap_absurd, interval = c(0, 1)), silent = TRUE)
cat(conditionMessage(attr(res, "condition")), "\n")
# Without bounds, the equation still has a "solution":
cat(sprintf("Unbounded solution for a 20,000%% return: ctr = %.1f%%\n",
            100 * uniroot(gap_absurd, interval = c(0, 10))$root))
