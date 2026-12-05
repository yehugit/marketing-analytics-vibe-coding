# Chapter 3: price a media plan whose prices differ by medium
library(dplyr, warn.conflicts = FALSE)

prices <- read.csv("data/media_prices.csv")

price_plan <- function(plan) {
  plan %>%
    mutate(price_per_k = case_when(
             medium == "Social feed" ~ 1.00,
             medium == "Short video" ~ 2.00,
             medium == "Podcast"     ~ 1.50,
             .default = 0),
           cost = exposures_k * price_per_k)
}

# The clean plan
plan <- read.csv("data/media_plan.csv")
clean <- price_plan(plan)
cat("Clean plan:\n")
print(clean %>% group_by(medium) %>%
        summarise(days = n(), exposures_k = sum(exposures_k), cost = sum(cost)))
cat("Total cost:", sum(clean$cost), "\n\n")

# The agency's copy of the same plan, priced the same way
agency <- read.csv("data/media_plan_agency.csv")
priced <- price_plan(agency)
cat("Agency plan, default 0:\n")
print(priced %>% group_by(medium) %>%
        summarise(days = n(), exposures_k = sum(exposures_k), cost = sum(cost)))
cat("Total cost:", sum(priced$cost), "\n\n")

# Safer: look prices up in the price table and refuse to total until every
# row has matched a price
joined <- agency %>% left_join(prices, by = "medium") %>%
  mutate(cost = exposures_k * price_per_k)
cat("Rows with no matching price:", sum(is.na(joined$price_per_k)), "\n")
print(joined %>% filter(is.na(price_per_k)) %>% count(medium))
cat("sum(cost):", sum(joined$cost), "\n")
cat("sum(cost, na.rm = TRUE):", sum(joined$cost, na.rm = TRUE), "\n")

# Running total of spending, clean plan
clean <- clean %>% mutate(running_total = cumsum(cost))
print(head(clean, 6))
