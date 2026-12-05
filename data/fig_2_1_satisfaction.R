# Figure 2.1: satisfaction scores as exported, by channel (grayscale for print)
suppressPackageStartupMessages({library(dplyr); library(readr); library(ggplot2)})
orders <- read_csv("data/orders.csv", show_col_types = FALSE) %>% distinct()
p <- orders %>%
  filter(!is.na(satisfaction)) %>%
  count(channel, satisfaction) %>%
  ggplot(aes(x = factor(satisfaction), y = n)) +
  geom_col(fill = "gray40", width = 0.7) +
  facet_wrap(~ channel) +
  labs(x = "Satisfaction value in the export file", y = "Number of orders") +
  theme_bw(base_size = 11)
ggsave("figures/fig_2_1_satisfaction.png", p, width = 6, height = 3, dpi = 300)
