# Chapter 2: the same analysis in R, as printed in the chapter ("Same Analysis in R").
# Run from the chapter folder:  Rscript ch02_translation.R
# The full R scripts for each section are 01_read_inspect.R to 07_consent.R.
suppressPackageStartupMessages({library(dplyr); library(readr); library(lubridate)})
options(cli.unicode = FALSE)   # plain-text messages
customers <- read_csv("data/customers.csv", show_col_types = FALSE)
orders    <- read_csv("data/orders.csv", show_col_types = FALSE)
lines     <- read_csv("data/order_lines.csv", show_col_types = FALSE)
web_cats  <- read_csv("data/web_categories.csv", show_col_types = FALSE)
visits    <- read_csv("data/consent_visits.csv", show_col_types = FALSE)
cat("customers with tier None:", sum(customers$loyalty_tier == "None", na.rm = TRUE), "\n")
customers <- customers %>%
  mutate(signup_date = as.Date(parse_date_time(signup_date, orders = c("Ymd", "mdY", "BdY"))),
         age = na_if(age, -99))
cat("signup dates parsed:", sum(!is.na(customers$signup_date)), "\n")
orders_dedup <- distinct(orders)
cat("orders after removing duplicates:", nrow(orders_dedup), "\n")
print(as.data.frame(orders_dedup %>% group_by(channel) %>%   # 0 kept, no na.rm
        summarize(avg_satisfaction = round(mean(satisfaction), 2))))
orders_clean <- orders_dedup %>%
  mutate(satisfaction = if_else(satisfaction %in% 1:5, satisfaction, NA_real_))
print(as.data.frame(orders_clean %>% group_by(channel) %>%
        summarize(avg_satisfaction = round(mean(satisfaction, na.rm = TRUE), 2))))
by_region <- orders_clean %>% left_join(customers, by = "customer_id") %>%
  group_by(region) %>% summarize(revenue = round(sum(order_total))) %>%
  mutate(share_pct = round(100 * revenue / sum(revenue), 1))
print(as.data.frame(by_region))
lines_cat <- left_join(lines, web_cats, by = "product_id")
cat("sum of category revenue:", round(sum(lines_cat$line_total)), "\n")
ev <- read_csv("data/web_events.csv", show_col_types = FALSE) %>%
  filter(!grepl("bot", user_agent, ignore.case = TRUE)) %>% arrange(user_id, timestamp)
s120 <- ev %>% group_by(user_id) %>%        # gaps within each visitor
  mutate(gap_min = as.numeric(difftime(timestamp, lag(timestamp), units = "mins")),
         session_id = paste(user_id, cumsum(is.na(gap_min) | gap_min > 120), sep = "-")) %>%
  ungroup()
print(as.data.frame(s120 %>% group_by(device, session_id) %>%
        summarize(bought = any(event_type == "purchase"), .groups = "drop") %>%
        group_by(device) %>% summarize(conversion = round(100 * mean(bought), 2))))
rates <- visits %>% group_by(returning) %>% summarize(rate = mean(consented))
print(as.data.frame(visits %>% filter(consented) %>% left_join(rates, by = "returning") %>%
        group_by(channel) %>% summarize(weighted_orders = round(sum(purchase / rate)))))
