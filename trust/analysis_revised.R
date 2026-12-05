# Chapter 1: the revised analysis. Same quarter a year apart, and a check
# on how many store-days actually reported revenue.
suppressPackageStartupMessages({library(readr); library(dplyr); library(tidyr)})

sales  <- read_csv("data/tallgrass_sales.csv", show_col_types = FALSE)
stores <- read_csv("data/tallgrass_stores.csv", show_col_types = FALSE)

q1 <- sales %>%
  left_join(stores, by = "store_id") %>%
  filter(format(date, "%m") %in% c("01", "02", "03")) %>%
  mutate(year = format(date, "%Y"))

# Step 1: count rows and reported days
days <- q1 %>%
  group_by(region, year) %>%
  summarize(rows = n(), reported_days = sum(!is.na(revenue)), .groups = "drop")
cat("Rows and reported store-days, first quarter:\n")
print(as.data.frame(days))

# Step 2: which stores are missing days, and when
gaps <- q1 %>%
  filter(is.na(revenue)) %>%
  group_by(store_id, region) %>%
  summarize(first = min(date), last = max(date), days = n(), .groups = "drop")
cat("\nStore-days with no revenue recorded:\n")
print(as.data.frame(gaps))

# Step 3: year-over-year change in revenue per reported store-day
yoy <- q1 %>%
  group_by(region, year) %>%
  summarize(per_day = mean(revenue, na.rm = TRUE), .groups = "drop") %>%
  pivot_wider(names_from = year, values_from = per_day, names_prefix = "y") %>%
  mutate(change_pct = round(100 * (y2026 / y2025 - 1), 1))
cat("\nRevenue per reported store-day, first quarter (dollars):\n")
print(as.data.frame(yoy %>% mutate(y2025 = round(y2025), y2026 = round(y2026))))

tot <- q1 %>% group_by(year) %>% summarize(per_day = mean(revenue, na.rm = TRUE))
cat("\nAll stores, change in revenue per reported store-day:",
    round(100 * (tot$per_day[2] / tot$per_day[1] - 1), 1), "percent\n")

# Step 4: like-for-like comparison. Drop the same calendar days in both
# years for any store missing them in either year.
q1 <- q1 %>% mutate(md = format(date, "%m-%d"))
missing_keys <- q1 %>% filter(is.na(revenue)) %>% distinct(store_id, md)
matched <- q1 %>% anti_join(missing_keys, by = c("store_id", "md"))
like <- matched %>%
  group_by(region, year) %>%
  summarize(revenue = sum(revenue), .groups = "drop") %>%
  pivot_wider(names_from = year, values_from = revenue, names_prefix = "y") %>%
  mutate(change_pct = round(100 * (y2026 / y2025 - 1), 1))
cat("\nLike-for-like revenue, first quarter (millions of dollars):\n")
print(as.data.frame(like %>% mutate(y2025 = round(y2025 / 1e6, 2), y2026 = round(y2026 / 1e6, 2))))
tl <- matched %>% group_by(year) %>% summarize(revenue = sum(revenue))
cat("\nAll stores, like-for-like change:",
    round(100 * (tl$revenue[2] / tl$revenue[1] - 1), 1), "percent\n")
