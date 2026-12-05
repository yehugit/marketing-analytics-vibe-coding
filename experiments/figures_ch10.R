# Chapter 10 figures. Run from this folder after analysis_ch10.R.
suppressMessages({library(dplyr); library(ggplot2)})
dir.create("figures", showWarnings = FALSE)

# Figure 10.1: share of no-effect tests declared winners, by day of first look
sim <- readRDS("data/peeking_sim.rds")$look_p
days <- ncol(sim)
first_cross <- apply(sim, 1, function(p) which(p < 0.05)[1])
cum_share <- sapply(1:days, function(d) mean(!is.na(first_cross) & first_cross <= d))
df1 <- data.frame(day = 1:days, share = 100 * cum_share)
g1 <- ggplot(df1, aes(day, share)) +
  geom_step(linewidth = 0.8) +
  geom_hline(yintercept = 5, linetype = "dashed") +
  annotate("text", x = 27, y = 6.5, label = "5% promised", hjust = 1, size = 3.5) +
  labs(x = "Day of the test", y = "Tests with no true effect declared winners (%)",
       title = "Checking daily and stopping at the first p < 0.05") +
  theme_minimal(base_size = 11)
ggsave("figures/fig10_1_peeking.png", g1, width = 6.5, height = 3.8, dpi = 300)

# Figure 10.2: coupon lift by region-by-age cell with 95% intervals
cp <- read.csv("data/coupon_test.csv")
cells <- cp %>% group_by(region, age_group, coupon) %>%
  summarise(n = n(), r = mean(bought), .groups = "drop") %>%
  group_by(region, age_group) %>%
  summarise(lift = 100 * (r[coupon == 1] - r[coupon == 0]),
            se = 100 * sqrt(sum(r * (1 - r) / n)), .groups = "drop") %>%
  mutate(cell = paste(region, age_group), lo = lift - 1.96 * se, hi = lift + 1.96 * se,
         flagged = lo > 0) %>%
  arrange(lift) %>% mutate(cell = factor(cell, levels = cell))
g2 <- ggplot(cells, aes(lift, cell)) +
  geom_vline(xintercept = 0, colour = "grey60") +
  geom_vline(xintercept = 1.5, linetype = "dashed") +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.25) +
  geom_point(aes(shape = flagged), size = 2.2) +
  scale_shape_manual(values = c(`FALSE` = 1, `TRUE` = 16),
                     labels = c("Interval includes 0", "Interval excludes 0"), name = NULL) +
  annotate("text", x = 1.6, y = 0.6, label = "true lift, every cell", hjust = 0, size = 3.2) +
  labs(x = "Lift in purchase rate (percentage points)", y = NULL,
       title = "Coupon lift in 20 region-by-age cells") +
  theme_minimal(base_size = 10) + theme(legend.position = "bottom")
ggsave("figures/fig10_2_cells.png", g2, width = 6.5, height = 5.2, dpi = 300)
cat("figures written\n")
