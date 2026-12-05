# Builds the extra file used by Exercise 2.A. Run from the chapter folder.
suppressPackageStartupMessages({library(dplyr); library(readr)})
set.seed(2026)
orders <- read_csv("data/orders.csv", show_col_types = FALSE)
# 40 customers legitimately placed a second, identical order on the same day
# (for example, a second gift card); each has its own order number
repeats <- orders %>% distinct(order_id, .keep_all = TRUE) %>%
  slice_sample(n = 40) %>%
  mutate(order_id = sprintf("O%05d", 14000 + row_number()),
         satisfaction = ifelse(channel == "Store", 0, NA))
write_csv(bind_rows(orders, repeats) %>% arrange(order_date, order_id),
          "exercises/data/orders_ex_A.csv", na = "")
