# Chapter 15: a quarterly quota plan that moves sales between months without raising them.
# Fictional sales force; all data simulated (seed 15152).
# Run from inside the distribution folder:  Rscript quota_timing.R
set.seed(15152)
dir.create("data", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

reps <- 40
months <- 1:24                         # year 1: salary plus annual commission; year 2: quarterly quota bonus
season <- rep(c(0.92, 0.95, 1.04, 1.00, 1.02, 1.05, 0.97, 0.96, 1.03, 1.01, 0.99, 1.06), 2)
growth <- 1 + 0.004 * (months - 1)     # underlying growth, 0.4% a month, the same in both years
base_rep <- rgamma(reps, shape = 20, rate = 20 / 85000)   # each rep's typical monthly orders, dollars

true_lift <- 0.00                      # the plan creates no new demand
pull_share <- 0.14                     # share of next month's orders pulled into a quarter-end month
discount_on_pulled <- 0.08             # extra discount given to close pulled-in orders

rows <- list()
for (r in 1:reps) {
  demand <- base_rep[r] * season * growth * exp(rnorm(24, 0, 0.06))
  booked <- demand
  disc <- rep(0, 24)
  for (m in 13:24) {
    if (m %% 3 == 0 && m < 24) {       # quarter-end months in year 2 (Mar, Jun, Sep); December pulls from next year
      pulled <- pull_share * demand[m + 1]
      booked[m] <- booked[m] + pulled; booked[m + 1] <- booked[m + 1] - pulled
      disc[m] <- disc[m] + discount_on_pulled * pulled
    }
    if (m == 24) {                     # December pulls from the following January (outside the data window)
      pulled <- pull_share * base_rep[r] * season[1] * (1 + 0.004 * 24)
      booked[m] <- booked[m] + pulled
      disc[m] <- disc[m] + discount_on_pulled * pulled
    }
  }
  booked[13:24] <- booked[13:24] * (1 + true_lift)
  rows[[r]] <- data.frame(rep = r, month = months, year = ifelse(months <= 12, 1, 2),
                          month_of_year = (months - 1) %% 12 + 1, orders = round(booked), discounts = round(disc))
}
d <- do.call(rbind, rows)
d$quarter_end <- d$month_of_year %% 3 == 0
write.csv(d, "data/quota_orders.csv", row.names = FALSE)

# ---- the planted error: compare quarter-end months before and after ----
qe <- aggregate(orders ~ year, data = d[d$quarter_end, ], sum)
cat(sprintf("Orders in quarter-end months: year 1 $%.2fM, year 2 $%.2fM, change %+.1f%%\n",
            qe$orders[1] / 1e6, qe$orders[2] / 1e6, 100 * (qe$orders[2] / qe$orders[1] - 1)))

# ---- the check: every month, and the whole year ----
tot <- aggregate(cbind(orders, discounts) ~ year, data = d, sum)
cat(sprintf("All orders:              year 1 $%.2fM, year 2 $%.2fM, change %+.1f%%\n",
            tot$orders[1] / 1e6, tot$orders[2] / 1e6, 100 * (tot$orders[2] / tot$orders[1] - 1)))
cat(sprintf("Underlying growth alone would give %+.1f%%\n",
            100 * (sum(growth[13:24] * season[13:24]) / sum(growth[1:12] * season[1:12]) - 1)))
cat(sprintf("Extra discounts in year 2: $%.2fM\n", (tot$discounts[2] - tot$discounts[1]) / 1e6))

bymonth <- aggregate(orders ~ year + month_of_year, data = d, sum)
w <- reshape(bymonth, idvar = "month_of_year", timevar = "year", direction = "wide")
w$change_pct <- round(100 * (w$orders.2 / w$orders.1 - 1), 1)
cat("\nOrders by month of year ($ thousands) and change\n")
print(data.frame(month = month.abb[w$month_of_year], year1 = round(w$orders.1 / 1e3),
                 year2 = round(w$orders.2 / 1e3), change_pct = w$change_pct), row.names = FALSE)

# month after a quarter end versus other months
d$after_qe <- d$month_of_year %in% c(4, 7, 10)
grp <- aggregate(orders ~ year + quarter_end + after_qe, data = d, sum)
cat("\n")
print(grp)

png("figures/fig15_6_quota.png", width = 1600, height = 900, res = 200)
par(mar = c(4, 4, 1, 1))
plot(1:12, w$change_pct, type = "h", lwd = 8, col = ifelse(w$month_of_year %% 3 == 0, "gray20", "gray65"),
     xaxt = "n", xlab = "", ylab = "Change from year 1 (percent)", ylim = range(c(-15, 20, w$change_pct)))
axis(1, 1:12, month.abb); abline(h = 0)
abline(h = 100 * (tot$orders[2] / tot$orders[1] - 1), lty = 2)
dev.off()
