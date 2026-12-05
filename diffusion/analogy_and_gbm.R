# (1) Forecasting by analogy: borrow p and q from an earlier product and
#     estimate only the market potential from nine months of data.
# (2) Generalized Bass model: a price cut changes timing, not the market potential.
# Run from inside the diffusion folder.
sales <- read.csv("data/copperline_monthly.csv")
truth <- read.csv("data/copperline_truth.csv")
bass_F <- function(t, p, q) (1 - exp(-(p + q) * t)) / (1 + (q / p) * exp(-(p + q) * t))
bass_n <- function(t, m, p, q) m * (bass_F(t, p, q) - bass_F(t - 1, p, q))

# Copperline's earlier smoke detector, fitted on its full history (invented values)
p_analog <- 0.0045; q_analog <- 0.17
d9 <- sales[sales$month <= 9, ]
fit_m <- nls(adopters ~ bass_n(month, m, p_analog, q_analog), data = d9,
             start = list(m = 100000))
m_hat <- coef(fit_m)["m"]
peak_analog <- log(q_analog / p_analog) / (p_analog + q_analog)
cat(sprintf("Analogy forecast from 9 months: m = %.0f (true %d), peak month %.1f (true %.1f)\n",
            m_hat, truth$m, peak_analog, truth$peak_month))

# sensitivity: what if the analogy is off by 25 percent in q?
for (qq in c(0.75, 1, 1.25) * q_analog) {
  f <- nls(adopters ~ bass_n(month, m, p_analog, qq), data = d9, start = list(m = 100000))
  cat(sprintf("  q = %.3f -> m = %.0f, peak month %.1f\n", qq, coef(f)["m"],
              log(qq / p_analog) / (p_analog + qq)))
}

# Generalized Bass: x(t) multiplies the hazard, x(t) = 1 + beta * (percent change
# in price that month). Compare a flat price with a price that falls 3 percent a month.
gbm_path <- function(months, m, p, q, x) {
  N <- 0; out <- numeric(months)
  for (t in seq_len(months)) {
    n_t <- (m - N) * (p + q * N / m) * x[t]
    out[t] <- n_t; N <- N + n_t
  }
  out
}
months <- 48
x_base <- rep(1, months)
x_cut <- rep(1 + (-1.5) * (-0.03), months)   # beta_price = -1.5, price change = -3% a month
base <- gbm_path(months, truth$m, truth$p, truth$q, x_base)
cut <- gbm_path(months, truth$m, truth$p, truth$q, x_cut)
cat(sprintf("\nGeneralized Bass, price falling 3 percent a month:\n  peak month %d -> %d\n",
            which.max(base), which.max(cut)))
cat(sprintf("  adopters by month 24: %.0f -> %.0f\n", sum(base[1:24]), sum(cut[1:24])))
cat(sprintf("  adopters by month 48: %.0f -> %.0f\n", sum(base), sum(cut)))
