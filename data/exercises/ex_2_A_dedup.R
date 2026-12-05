# Exercise 2.A (planted error): removing duplicate orders
# An assistant wrote this code to remove duplicate orders. Run it, then decide
# whether the result can be trusted.
suppressPackageStartupMessages({library(dplyr); library(readr)})
orders <- read_csv("exercises/data/orders_ex_A.csv", show_col_types = FALSE)
orders_dedup <- orders %>%
  distinct(customer_id, order_date, order_total, .keep_all = TRUE)
nrow(orders_dedup)
sum(orders_dedup$order_total)
