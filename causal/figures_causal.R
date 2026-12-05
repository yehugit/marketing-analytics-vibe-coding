# Chapter 17 figures. Run from inside the causal folder after analysis_causal.R.
suppressPackageStartupMessages({ library(dplyr); library(ggplot2) })
dir.create("figures", showWarnings = FALSE)
theme_set(theme_minimal(base_size = 11))

# Figure 17.1: quarterly gaps between remodeled stores and two comparison groups
rem <- read.csv("data/remodel.csv"); rem$log_sales <- log(rem$sales)
ev <- function(ctrl) {
  d <- rem %>% filter(group %in% c("remodel_2025", ctrl)) %>%
    mutate(q = floor((week - 53) / 13), treat = group == "remodel_2025")
  d %>% group_by(q, treat) %>% summarise(m = mean(log_sales), .groups = "drop") %>%
    tidyr::pivot_wider(names_from = treat, values_from = m) %>%
    mutate(gap = `TRUE` - `FALSE`) %>% mutate(gap = gap - gap[q == -1]) %>%
    mutate(comparison = ifelse(ctrl == "other", "All other stores", "Stores remodeled in 2026"))
}
e <- bind_rows(ev("other"), ev("remodel_2026"))
p1 <- ggplot(e, aes(q, gap, linetype = comparison)) + geom_hline(yintercept = 0, color = "grey60") +
  geom_vline(xintercept = -0.5, color = "grey60") + geom_line() + geom_point() +
  geom_hline(yintercept = 0.058, linetype = "dotted") +
  labs(x = "Quarter relative to remodel (quarter -1 = 0)", y = "Gap in log sales", linetype = NULL) +
  theme(legend.position = "bottom")
ggsave("figures/fig17_1_event_study.png", p1, width = 6.5, height = 4, dpi = 300)

# Figure 17.2: Westbury and its synthetic control
sp <- read.csv("data/synth_path.csv")
p2 <- ggplot(sp, aes(week)) + geom_line(aes(y = westbury, linetype = "Westbury")) +
  geom_line(aes(y = synthetic, linetype = "Synthetic Westbury")) +
  geom_vline(xintercept = 78.5, color = "grey60") +
  labs(x = "Week", y = "Log weekly sales", linetype = NULL) + theme(legend.position = "bottom")
ggsave("figures/fig17_2_synthetic.png", p2, width = 6.5, height = 4, dpi = 300)

# Figure 17.3: binned next-year spend around the gold threshold, with two fits
gs <- read.csv("data/gold_status.csv"); gs$x <- gs$spend_2025 - 1000
bins <- gs %>% filter(abs(x) <= 600) %>% mutate(b = floor(x / 25) * 25 + 12.5) %>%
  group_by(b) %>% summarise(y = mean(spend_2026), gold = first(gold))
glob <- lm(spend_2026 ~ gold + x, data = gs)
grid <- data.frame(x = seq(-600, 600, 5)); grid$gold <- as.integer(grid$x >= 0)
grid$global <- predict(glob, grid)
s <- gs[abs(gs$x) <= 200, ]
loc <- lm(spend_2026 ~ gold * x, data = s, weights = 1 - abs(s$x) / 200)
g2 <- grid[abs(grid$x) <= 200, ]; g2$local <- predict(loc, g2)
p3 <- ggplot() + geom_point(data = bins, aes(b, y), color = "grey35") +
  geom_line(data = grid, aes(x, global, group = gold, linetype = "One straight line, all members")) +
  geom_line(data = g2, aes(x, local, group = gold, linetype = "Separate lines within $200")) +
  geom_vline(xintercept = 0, color = "grey60") +
  labs(x = "2025 spend minus $1,000", y = "Average 2026 spend ($)", linetype = NULL) +
  theme(legend.position = "bottom")
ggsave("figures/fig17_3_discontinuity.png", p3, width = 6.5, height = 4, dpi = 300)
cat("Figures written\n")
