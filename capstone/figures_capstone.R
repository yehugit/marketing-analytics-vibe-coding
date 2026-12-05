# Chapter 21 figures, ggplot versions. Run after mmm_capstone.R, bayes_capstone.R, allocate_capstone.R.
# Writes figures/*_r.png so the matplotlib figures used in the book (from python/ch21_main.py) are kept.
suppressMessages(library(ggplot2))
source("mmm_functions.R")
d <- read.csv("data/larchmont_weekly.csv"); d$date <- as.Date(d$date)
bay <- readRDS("data/bayes.rds"); al <- readRDS("data/allocation.rds")

# Figure 21.1: weekly sales and search spending move together through the seasons
sc <- max(d$sales) / max(d$search)
g1 <- ggplot(d, aes(date)) + geom_line(aes(y = sales, colour = "Sales")) +
  geom_line(aes(y = search * sc, colour = "Search spending (right axis)")) +
  scale_y_continuous("Weekly sales ($ thousands)", sec.axis = sec_axis(~ . / sc, name = "Search spending ($ thousands)")) +
  scale_colour_manual(NULL, values = c("Sales" = "grey30", "Search spending (right axis)" = "#2b6cb0")) +
  labs(x = NULL) + theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/fig21_1_search_follows_demand_r.png", g1, width = 7, height = 3.6, dpi = 200)

# Figure 21.2: three search curves, shown as the change in weekly sales from moving
# search away from its average level; rug marks show the weeks actually observed
q <- unpack(bay$p_bayes); ps <- al$p_sqrt; x0 <- mean(d$search)
x <- seq(1, 150, length.out = 300)
truth <- read.csv("data/truth_params.csv"); tp <- setNames(truth$value, truth$param)
hs <- function(x, b, K) b * x / (x + K)
curves <- rbind(
  data.frame(spend = x, gain = ps[8] * (sqrt(x) - sqrt(x0)), model = "Square-root curve (not calibrated)"),
  data.frame(spend = x, gain = hs(x, q$b_search, q$K_search) - hs(x0, q$b_search, q$K_search),
             model = "Calibrated saturation curve"),
  data.frame(spend = x, gain = hs(x, tp["b_search"], tp["K_search"]) - hs(x0, tp["b_search"], tp["K_search"]),
             model = "True curve"))
g2 <- ggplot(curves, aes(spend, gain)) +
  geom_hline(yintercept = 0, colour = "grey80") +
  geom_vline(xintercept = c(x0, al$plan_sqrt["search"]), colour = "grey60", linetype = "dotted") +
  annotate("text", x = x0, y = 75, label = "average", hjust = 1.1, size = 3.2, colour = "grey40") +
  annotate("text", x = al$plan_sqrt["search"], y = 75, label = "square-root plan", hjust = -0.05, size = 3.2, colour = "grey40") +
  geom_line(aes(linetype = model, colour = model), linewidth = 0.8) +
  geom_rug(data = d, aes(x = search), inherit.aes = FALSE, sides = "b", alpha = 0.4) +
  scale_colour_manual(NULL, values = c("#c05621", "grey40", "black")) +
  scale_linetype_manual(NULL, values = c("dashed", "solid", "dotted")) +
  labs(x = "Weekly search spending ($ thousands); ticks mark observed weeks",
       y = "Change in weekly sales from search\n($ thousands, relative to average spending)") +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/fig21_2_search_curves_r.png", g2, width = 7, height = 4.2, dpi = 200)
cat("Figures written\n")
