# Chapter 2, Section "Cleaning: Types, Dates, Missing Values, Duplicates"
suppressPackageStartupMessages({library(dplyr); library(readr); library(lubridate)})
options(width = 72)

customers <- read_csv("data/customers.csv", show_col_types = FALSE)
orders    <- read_csv("data/orders.csv", show_col_types = FALSE)

# ---- dates stored in three formats ----
customers <- customers %>%
  mutate(signup_date = parse_date_time(signup_date,
                                       orders = c("Ymd", "mdY", "BdY")),
         signup_date = as.Date(signup_date))
sum(is.na(customers$signup_date))
range(customers$signup_date)

# ---- a missing-value code that looks like a number ----
customers <- customers %>% mutate(age = na_if(age, -99))
summary(customers$age)

# ---- duplicate rows from the export ----
orders_dedup <- orders %>% distinct()
nrow(orders); nrow(orders_dedup); n_distinct(orders_dedup$order_id)

# ---- PLANTED ERROR: average satisfaction by channel, zeros kept ----
orders_dedup %>%
  group_by(channel) %>%
  summarise(avg_satisfaction = mean(satisfaction, na.rm = TRUE),
            responses = sum(!is.na(satisfaction)))

# ---- corrected: 0 is not on the 1-to-5 scale; it means "no response" ----
orders_clean <- orders_dedup %>%
  mutate(satisfaction = if_else(satisfaction %in% 1:5, satisfaction, NA_real_))
orders_clean %>%
  group_by(channel) %>%
  summarise(avg_satisfaction = mean(satisfaction, na.rm = TRUE),
            responses = sum(!is.na(satisfaction)),
            response_rate = mean(!is.na(satisfaction)))

# ---- satisfaction is ordinal: check the distribution beside the average ----
orders_clean %>%
  filter(!is.na(satisfaction)) %>%
  group_by(channel) %>%
  summarise(top_two = mean(satisfaction >= 4),
            bottom_two = mean(satisfaction <= 2))

# ---- loyalty_tier is ordinal: give it its natural order, not alphabetical ----
customers <- customers %>%
  mutate(loyalty_tier = factor(loyalty_tier, levels = c("None", "Silver", "Gold"),
                               ordered = TRUE))
count(customers, loyalty_tier)

write_csv(customers, "data/customers_clean.csv", na = "")
write_csv(orders_clean, "data/orders_clean.csv", na = "")
