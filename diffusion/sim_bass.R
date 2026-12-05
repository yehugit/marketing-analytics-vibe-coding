# Simulate monthly adoptions of a fictional product (Copperline leak sensor)
# from a Bass model with known parameters. Run from inside the diffusion folder.
set.seed(1101)

m_true <- 180000   # market potential (households)
p_true <- 0.004    # coefficient of innovation (monthly)
q_true <- 0.18     # coefficient of imitation (monthly)
months <- 48

bass_F <- function(t, p, q) (1 - exp(-(p + q) * t)) / (1 + (q / p) * exp(-(p + q) * t))

t <- 1:months
expected <- m_true * (bass_F(t, p_true, q_true) - bass_F(t - 1, p_true, q_true))
# multiplicative noise: supply hiccups, promotions, reporting
adopters <- round(expected * exp(rnorm(months, 0, 0.08)))

sales <- data.frame(
  month = t,
  date = seq(as.Date("2024-01-01"), by = "month", length.out = months),
  adopters = adopters,
  cumulative = cumsum(adopters)
)
dir.create("data", showWarnings = FALSE)
write.csv(sales, "data/copperline_monthly.csv", row.names = FALSE)

t_peak <- log(q_true / p_true) / (p_true + q_true)
truth <- data.frame(m = m_true, p = p_true, q = q_true, peak_month = t_peak)
write.csv(truth, "data/copperline_truth.csv", row.names = FALSE)
print(truth)
print(head(sales, 12))
