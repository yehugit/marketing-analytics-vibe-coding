# Figures for Chapter 11. Run from inside the diffusion folder after the other scripts.
suppressMessages(library(ggplot2))
sales <- read.csv("data/copperline_monthly.csv")
truth <- read.csv("data/copperline_truth.csv")
fits <- readRDS("data/fit_results.rds")
by_n <- read.csv("data/estimates_by_months.csv")
seed <- read.csv("data/seeding_results_r.csv")
bass_F <- function(t, p, q) (1 - exp(-(p + q) * t)) / (1 + (q / p) * exp(-(p + q) * t))
bass_n <- function(t, m, p, q) m * (bass_F(t, p, q) - bass_F(t - 1, p, q))
dir.create("figures", showWarnings = FALSE)

# Figure 11.1: the nine-month forecast against what happened
cf <- coef(fits$f9); t <- 1:48
curves <- rbind(
  data.frame(month = t, adopters = bass_n(t, cf["m"], cf["p"], cf["q"]), series = "Forecast from 9 months"),
  data.frame(month = t, adopters = bass_n(t, truth$m, truth$p, truth$q), series = "True expected adoptions"))
p1 <- ggplot() +
  geom_col(data = sales, aes(month, adopters), fill = "grey80") +
  geom_line(data = curves, aes(month, adopters, linetype = series), linewidth = 0.8) +
  geom_vline(xintercept = 9.5, linetype = "dotted") +
  labs(x = "Month since launch", y = "New adopters", linetype = NULL) +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/fig11_1_nine_month_forecast.png", p1, width = 6.5, height = 4, dpi = 300)

# Figure 11.2: estimated market potential by months of data
p2 <- ggplot(by_n[!is.na(by_n$m), ], aes(months, m / 1000)) +
  geom_point(size = 2) + geom_line() +
  geom_hline(yintercept = truth$m / 1000, linetype = "dashed") +
  labs(x = "Months of data used", y = "Estimated market potential (thousands)") +
  theme_minimal(base_size = 11)
ggsave("figures/fig11_2_estimates_by_months.png", p2, width = 6.5, height = 4, dpi = 300)

# Figure 11.3: dashboard metric versus incremental adopters by seeding strategy
long <- rbind(
  data.frame(strategy = seed$strategy, measure = "Dashboard: seeds' friends who adopted",
             value = seed$dashboard_adopting_friends),
  data.frame(strategy = seed$strategy, measure = "Incremental adopters",
             value = seed$incremental_adopters))
p3 <- ggplot(long, aes(strategy, value, fill = measure)) +
  geom_col(position = "dodge") + scale_fill_grey(start = 0.3, end = 0.7) +
  labs(x = NULL, y = "Adopters", fill = NULL) +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/fig11_3_seeding.png", p3, width = 6.5, height = 4, dpi = 300)
cat("figures written\n")
