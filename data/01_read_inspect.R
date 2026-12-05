# Chapter 2, Section "Reading and Inspecting Data"
suppressPackageStartupMessages({library(dplyr); library(readr)})
options(width = 72)

customers <- read_csv("data/customers.csv", show_col_types = FALSE)
orders    <- read_csv("data/orders.csv", show_col_types = FALSE)

# what did R think each column was?
glimpse(customers)
glimpse(orders)

# ranges and missing values
summary(customers$age)
table(orders$satisfaction, orders$channel, useNA = "ifany")

# is order_id unique, as a key should be?
orders %>% count(order_id) %>% filter(n > 1) %>% nrow()
nrow(orders); n_distinct(orders$order_id)
