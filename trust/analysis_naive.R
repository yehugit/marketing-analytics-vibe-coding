# Chapter 1: the analysis an assistant might write for "why did revenue drop?"
# This version contains the planted errors discussed in the chapter.
library(readr)
library(dplyr)

sales  <- read_csv("data/tallgrass_sales.csv", show_col_types = FALSE)
stores <- read_csv("data/tallgrass_stores.csv", show_col_types = FALSE)

sales <- sales %>%
  left_join(stores, by = "store_id") %>%
  mutate(quarter = paste0(format(date, "%Y"), "Q", (as.integer(format(date, "%m")) - 1) %/% 3 + 1))

by_region <- sales %>%
  filter(quarter %in% c("2025Q4", "2026Q1")) %>%
  group_by(region, quarter) %>%
  summarize(revenue = sum(revenue, na.rm = TRUE), store_days = n(), .groups = "drop")

comparison <- by_region %>%
  select(-store_days) %>%
  tidyr::pivot_wider(names_from = quarter, values_from = revenue) %>%
  mutate(change_pct = round(100 * (`2026Q1` / `2025Q4` - 1), 1)) %>%
  arrange(change_pct)

total <- by_region %>% group_by(quarter) %>% summarize(revenue = sum(revenue))
cat("Total change, Q1 2026 vs Q4 2025:",
    round(100 * (total$revenue[total$quarter == "2026Q1"] /
                 total$revenue[total$quarter == "2025Q4"] - 1), 1), "percent\n\n")
print(as.data.frame(comparison %>% mutate(across(starts_with("20"), ~ round(.x / 1e6, 2)))))
cat("\nStore-days by region and quarter:\n")
print(as.data.frame(by_region %>% select(region, quarter, store_days)))
