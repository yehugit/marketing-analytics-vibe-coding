# Chapter 8 figures. Run from the ch08 folder after ch08_optimize.R.
suppressMessages(library(ggplot2))
dir.create("figures", showWarnings = FALSE)
d <- read.csv("data/cobbleford_weekly.csv")
p1 <- ggplot(d, aes(price, units, color = temp_f)) + geom_point(size = 2) +
  scale_color_gradient(low = "steelblue", high = "firebrick", name = "Temperature (F)") +
  labs(x = "Price per pint (dollars)", y = "Pints sold per week") + theme_minimal()
ggsave("figures/fig8_1_price_units.png", p1, width = 7, height = 4.5, dpi = 300)

r <- readRDS("data/optimize_results.rds"); k <- r$k
mu <- function(p) pmax(k[1] + k[2] * p + k[3] * (p >= 100), 0)
g <- data.frame(price = seq(60, 160, by = 0.05)); g$profit <- (g$price - 75) * mu(g$price)
p2 <- ggplot(g, aes(price, profit)) + geom_line() +
  geom_vline(xintercept = 100, linetype = "dashed") +
  annotate("point", x = 99.99, y = max(g$profit[g$price < 100])) +
  annotate("point", x = 117.71, y = (117.71 - 75) * mu(117.71)) +
  labs(x = "Machine price (dollars)", y = "Weekly machine profit (dollars)") + theme_minimal()
ggsave("figures/fig8_2_maker_profit.png", p2, width = 7, height = 4.5, dpi = 300)
cat("Saved figures\n")
