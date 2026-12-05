# Exercise 2.B (planted error): revenue by channel and loyalty tier
# An assistant wrote this code to report revenue by channel. Run it, then
# decide whether the result can be trusted.
suppressPackageStartupMessages({library(dplyr); library(readr)})
orders <- read_csv("data/orders_clean.csv", show_col_types = FALSE)
lines  <- read_csv("data/order_lines.csv", show_col_types = FALSE)
order_detail <- lines %>% left_join(orders, by = "order_id")
order_detail %>%
  group_by(channel) %>%
  summarise(revenue = sum(order_total))
