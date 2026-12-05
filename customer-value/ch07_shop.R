# Chapter 7: customers who leave without telling you (Wrenfield online shop).
# BG/NBD model (Fader, Hardie and Lee 2005) estimated by maximum likelihood.
# Run from inside the ch07 folder:  Rscript ch07_shop.R
suppressPackageStartupMessages({library(dplyr); library(ggplot2)})
dir.create("figures", showWarnings = FALSE)

tx <- read.csv("data/shop_transactions.csv")
tx$date <- as.Date(tx$date)
start_date <- as.Date("2023-01-02")
cal_end <- 78; hold_end <- 130
tx$week <- as.numeric(tx$date - start_date) / 7

# ---- calibration summary: x (repeat purchases), t_x, T, in weeks ----
cal <- tx %>% filter(week < cal_end) %>%
  group_by(customer_id) %>%
  summarise(first = min(week), last = max(week), n = n(), .groups = "drop") %>%
  mutate(x = n - 1, t_x = last - first, T = cal_end - first)
hold <- tx %>% filter(week >= cal_end, week < hold_end) %>%
  count(customer_id, name = "hold_purchases")
cal <- cal %>% left_join(hold, by = "customer_id") %>%
  mutate(hold_purchases = coalesce(hold_purchases, 0L))
cat(sprintf("Customers: %d; repeat purchases in calibration: %d\n",
            nrow(cal), sum(cal$x)))

# ---- the planted error: "no purchase in 26 weeks means lost" ----
alive <- read.csv("data/shop_alive_at_cal_end.csv")
cal <- cal %>% left_join(alive, by = "customer_id") %>%
  mutate(lapsed = last < cal_end - 26)
lap <- cal %>% filter(lapsed)
cat(sprintf("Lapsed (no purchase in last 26 weeks): %d of %d (%.1f%%)\n",
            nrow(lap), nrow(cal), 100 * mean(cal$lapsed)))
cat(sprintf("Of the lapsed: still active (truth) %.1f%%; bought again in holdout %.1f%%\n",
            100 * mean(lap$alive_at_cal_end), 100 * mean(lap$hold_purchases > 0)))
cat(sprintf("Holdout purchases by lapsed customers: %d of %d total (%.1f%%)\n",
            sum(lap$hold_purchases), sum(cal$hold_purchases),
            100 * sum(lap$hold_purchases) / sum(cal$hold_purchases)))

# ---- BG/NBD log-likelihood and estimation ----
bgnbd_ll <- function(par, x, t_x, T) {
  r <- exp(par[1]); alpha <- exp(par[2]); a <- exp(par[3]); b <- exp(par[4])
  A1 <- lgamma(r + x) - lgamma(r) + r * log(alpha)
  A2 <- lbeta(a, b + x) - lbeta(a, b)
  A3 <- -(r + x) * log(alpha + T)
  A4 <- ifelse(x > 0,
               log(a) - log(pmax(b + x - 1, 1e-12)) - (r + x) * log(alpha + t_x),
               -Inf)
  # log of exp(A3) + exp(A4), computed stably
  m <- pmax(A3, A4)
  ll <- A1 + A2 + m + log(exp(A3 - m) + exp(A4 - m))
  sum(ll)
}
# parameters are estimated on the log scale; bounds keep the search in a
# sensible range (exp(-5) to exp(6))
fit <- optim(c(0, log(5), 0, 0), function(p) -bgnbd_ll(p, cal$x, cal$t_x, cal$T),
             method = "L-BFGS-B", lower = rep(-5, 4), upper = rep(6, 4))
est <- exp(fit$par); names(est) <- c("r", "alpha", "a", "b")
truth <- c(r = 0.80, alpha = 8, a = 0.90, b = 4.0)
print(round(rbind(estimate = est, truth = truth), 3))
cat(sprintf("Log-likelihood: %.2f\n", -fit$value))

# ---- conditional expectation and probability alive ----
h2f1 <- function(a, b, c, z, tol = 1e-10, max_terms = 10000) {
  term <- 1; s <- 1; j <- 0
  while (abs(term) > tol * abs(s) && j < max_terms) {
    term <- term * (a + j) * (b + j) / ((c + j) * (j + 1)) * z
    s <- s + term; j <- j + 1
  }
  s
}
p_alive <- function(p, x, t_x, T) {
  r <- p[1]; alpha <- p[2]; a <- p[3]; b <- p[4]
  ifelse(x == 0, 1,
         1 / (1 + (a / (b + x - 1)) * ((alpha + T) / (alpha + t_x))^(r + x)))
}
cond_exp <- function(p, t, x, t_x, T) {
  r <- p[1]; alpha <- p[2]; a <- p[3]; b <- p[4]
  hyp <- mapply(function(xi, Ti) h2f1(r + xi, b + xi, a + b + xi - 1,
                                      t / (alpha + Ti + t)), x, T)
  num <- (a + b + x - 1) / (a - 1) *
    (1 - ((alpha + T) / (alpha + T + t))^(r + x) * hyp)
  den <- 1 + (x > 0) * (a / (b + x - 1)) * ((alpha + T) / (alpha + t_x))^(r + x)
  num / den
}
cal$p_alive <- p_alive(est, cal$x, cal$t_x, cal$T)
cal$pred_hold <- cond_exp(est, hold_end - cal_end, cal$x, cal$t_x, cal$T)
cat(sprintf("Holdout purchases: predicted %.0f, actual %d\n",
            sum(cal$pred_hold), sum(cal$hold_purchases)))
cat(sprintf("Lapsed customers: mean P(alive) %.2f; predicted holdout purchases %.0f, actual %d\n",
            mean(cal$p_alive[cal$lapsed]), sum(cal$pred_hold[cal$lapsed]),
            sum(cal$hold_purchases[cal$lapsed])))

by_x <- cal %>% mutate(x_group = pmin(x, 7)) %>%
  group_by(x_group) %>%
  summarise(customers = n(), predicted = mean(pred_hold),
            actual = mean(hold_purchases), .groups = "drop")
print(as.data.frame(by_x), digits = 3, row.names = FALSE)

# ---- Figure 7.2: predicted vs actual holdout purchases by frequency ----
p <- ggplot(by_x, aes(x_group)) +
  geom_line(aes(y = actual, linetype = "Actual")) +
  geom_point(aes(y = actual)) +
  geom_line(aes(y = predicted, linetype = "Predicted")) +
  scale_x_continuous(breaks = 0:7, labels = c(0:6, "7+")) +
  scale_linetype_manual(values = c(Actual = "solid", Predicted = "dashed"), name = NULL) +
  labs(x = "Repeat purchases in the 78-week calibration period",
       y = "Purchases per customer, next 52 weeks") +
  theme_minimal(base_size = 12) + theme(legend.position = "top")
ggsave("figures/fig7_2_holdout.png", p, width = 6.5, height = 4, dpi = 300)

# ---- value of the customer base over the next three years ----
margin_per_order <- 12; disc <- 0.10
cum <- sapply(c(52, 104, 156), function(t) cond_exp(est, t, cal$x, cal$t_x, cal$T))
yearly <- cbind(cum[, 1], cum[, 2] - cum[, 1], cum[, 3] - cum[, 2])
value <- as.numeric(yearly %*% (margin_per_order / (1 + disc)^(1:3)))
cal$value3 <- value
cat(sprintf("Three-year value of the customer base: $%.0f; of which lapsed customers: $%.0f (%.1f%%)\n",
            sum(value), sum(value[cal$lapsed]), 100 * sum(value[cal$lapsed]) / sum(value)))
cat("Two customers with the same frequency:\n")
ex <- cal %>% filter(x == 4) %>% arrange(t_x) %>% slice(c(1, n())) %>%
  select(customer_id, x, t_x, T, p_alive, pred_hold, hold_purchases)
print(as.data.frame(ex), digits = 3, row.names = FALSE)
write.csv(cal %>% select(customer_id, x, t_x, T, hold_purchases),
          "data/shop_calibration_summary.csv", row.names = FALSE)
saveRDS(list(est = est, cal = cal, by_x = by_x), "data/shop_results.rds")

# ---- Judgment sweep: one customer's purchases to x, t_x, T ----
local({
  tr <- read.csv("data/shop_transactions.csv"); tr$date <- as.Date(tr$date)
  start <- as.Date("2023-01-02"); cal_end <- start + 78 * 7
  for (id in c(1873, 2883)) {
    d <- sort(tr$date[tr$customer_id == id]); w <- as.numeric(d - start) / 7
    cal <- d[d < cal_end]
    cat("customer", id, ": weeks", paste(round(w, 1), collapse = ", "), "\n")
    cat("  x =", length(cal) - 1, " t_x =", round(as.numeric(max(cal) - min(cal)) / 7, 1),
        " T =", round(as.numeric(cal_end - min(cal)) / 7, 1), " holdout =", sum(d >= cal_end), "\n")
  }
})
