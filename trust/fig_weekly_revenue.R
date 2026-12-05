# Chapter 1, Figure 1.1: weekly revenue by region, Tallgrass Hardware.
suppressPackageStartupMessages({library(readr); library(dplyr); library(ggplot2)})
sales  <- read_csv("data/tallgrass_sales.csv", show_col_types = FALSE)
stores <- read_csv("data/tallgrass_stores.csv", show_col_types = FALSE)
weekly <- sales %>% left_join(stores, by = "store_id") %>%
  mutate(week = as.Date(cut(date, "week", start.on.monday = TRUE))) %>%
  group_by(region, week) %>% summarize(revenue = sum(revenue, na.rm = TRUE) / 1e6, .groups = "drop")
p <- ggplot(weekly, aes(week, revenue, linetype = region)) +
  geom_line() +
  labs(x = NULL, y = "Weekly revenue (millions of dollars)", linetype = "Region") +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/fig1_1_weekly_revenue.png", p, width = 6.5, height = 3.6, dpi = 300)
