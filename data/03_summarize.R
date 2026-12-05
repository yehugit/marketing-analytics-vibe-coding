# Chapter 2, Section "Counting and Summarizing by Group"
suppressPackageStartupMessages({library(dplyr); library(readr)})
options(width = 72)

customers <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
orders    <- read_csv("data/orders_clean.csv", show_col_types = FALSE)

# how many customers in each loyalty tier? (COUNTIF in a spreadsheet)
customers %>% count(loyalty_tier, sort = TRUE)

# orders and revenue by channel (COUNTIFS, SUMIFS, AVERAGEIFS)
orders %>%
  group_by(channel) %>%
  summarise(orders = n(),
            revenue = sum(order_total),
            avg_order = mean(order_total))

# a conditional count: how many customers placed 10 or more orders?
orders %>% count(customer_id, name = "n_orders") %>%
  summarise(customers_with_orders = n(),
            heavy_buyers = sum(n_orders >= 10),
            share_heavy = mean(n_orders >= 10))
