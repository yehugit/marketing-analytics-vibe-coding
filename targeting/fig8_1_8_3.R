# fig8_1_8_3.R -- Figure 8.1 (gains chart) and Figure 8.3 (incremental profit by
# number mailed). Run after targeting_models.R. Plain ASCII.
suppressPackageStartupMessages({library(dplyr); library(ggplot2)})
r <- readRDS("data/targeting_models.rds")
g <- bind_rows(r$g_l %>% mutate(model = "Logistic regression"),
               r$g_r %>% mutate(model = "Random forest"))
g0 <- data.frame(decile = 0, cum_share = 0, model = unique(g$model))
p2 <- ggplot(bind_rows(g0, g), aes(decile * 10, cum_share * 100, linetype = model)) +
  geom_line() + geom_point(size = 1.5) +
  geom_abline(slope = 1, intercept = 0, colour = "grey60") +
  labs(x = "Percent of mailed customers contacted, highest scores first",
       y = "Percent of orders captured", linetype = NULL) +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/fig8_1_gains.png", p2, width = 6, height = 4, dpi = 300)
c3 <- readRDS("data/profit_curves.rds")
p3 <- ggplot(c3, aes(n_mailed, profit, linetype = ranking)) + geom_line() +
  geom_hline(yintercept = 0, colour = "grey60") +
  labs(x = "Customers mailed, in order of the ranking", y = "True incremental profit ($)",
       linetype = NULL) +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/fig8_3_profit_curves.png", p3, width = 6, height = 4, dpi = 300)
