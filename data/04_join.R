# Chapter 2, Section "Joining Tables"
suppressPackageStartupMessages({library(dplyr); library(readr)})
options(width = 72)

customers <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
orders    <- read_csv("data/orders_clean.csv", show_col_types = FALSE)
lines     <- read_csv("data/order_lines.csv", show_col_types = FALSE)
products  <- read_csv("data/products.csv", show_col_types = FALSE)
web_cats  <- read_csv("data/web_categories.csv", show_col_types = FALSE)

# ---- one-to-many: each order has one customer ----
nrow(orders)
orders_cust <- orders %>% left_join(customers, by = "customer_id")
nrow(orders_cust)

# revenue by region; note the NA group
orders_cust %>%
  group_by(region) %>%
  summarise(revenue = sum(order_total)) %>%
  mutate(share = revenue / sum(revenue))

# ---- PLANTED ERROR: revenue by category using the website's category list ----
nrow(lines)
lines_cat <- lines %>%
  left_join(web_cats, by = "product_id", relationship = "many-to-many")
nrow(lines_cat)
lines_cat %>%
  group_by(category) %>%
  summarise(revenue = sum(line_total)) %>%
  arrange(desc(revenue))

# ---- checks that expose it ----
sum(lines$line_total)
sum(lines_cat$line_total)
web_cats %>% count(product_id) %>% filter(n > 1) %>% nrow()

# ---- corrected: one category per product, from the product master ----
lines %>%
  left_join(products %>% select(product_id, primary_category), by = "product_id") %>%
  group_by(primary_category) %>%
  summarise(revenue = sum(line_total)) %>%
  mutate(share = revenue / sum(revenue)) %>%
  arrange(desc(revenue))
