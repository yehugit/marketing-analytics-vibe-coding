# Chapter 4: summaries by group, seasonal patterns, hidden opposite patterns,
# row and column percentages. Ferncastle Outfitters (fictional, simulated data).
suppressPackageStartupMessages({library(dplyr); library(tidyr)})
options(width = 100)

customers <- read.csv("data/ferncastle_customers.csv")
trips     <- read.csv("data/ferncastle_trips.csv")
monthly   <- read.csv("data/ferncastle_monthly.csv")

cat("\n== Customers by income band and children (counts) ==\n")
print(customers %>% count(has_kids, income_band) %>%
        pivot_wider(names_from = income_band, values_from = n))

cat("\n== Seasonal ratio: summer (Jun-Aug) over winter (Dec-Feb) ==\n")
seasonal <- monthly %>%
  mutate(season = case_when(month %in% 6:8 ~ "summer",
                            month %in% c(12, 1, 2) ~ "winter",
                            TRUE ~ "other")) %>%
  group_by(group, season) %>% summarise(units = sum(units), .groups = "drop") %>%
  pivot_wider(names_from = season, values_from = units) %>%
  mutate(ratio = round(summer / winter, 2))
print(seasonal)

cat("\n== Units by year and group ==\n")
print(monthly %>% group_by(year, group) %>% summarise(units = sum(units), .groups = "drop") %>%
        pivot_wider(names_from = group, values_from = units))

cat("\n== Dec share of gift card units ==\n")
print(monthly %>% filter(group == "Gift cards") %>%
        summarise(dec_share = round(sum(units[month == 12]) / sum(units), 3)))

cat("\n== Trip spend by age group (the flat average) ==\n")
trips <- trips %>% mutate(age_group = cut(age, breaks = c(24, 34, 44, 54, 65),
                                          labels = c("25-34", "35-44", "45-54", "55-65")))
print(trips %>% group_by(age_group) %>%
        summarise(bookings = n(), avg_spend = round(mean(trip_spend))))

cat("\n== Trip spend by age group and party (the hidden patterns) ==\n")
print(trips %>% group_by(age_group, party) %>%
        summarise(avg_spend = round(mean(trip_spend)), .groups = "drop") %>%
        pivot_wider(names_from = party, values_from = avg_spend))
print(trips %>% count(age_group, party) %>% pivot_wider(names_from = party, values_from = n))
cat("Overall by party:\n")
print(trips %>% group_by(party) %>% summarise(n = n(), avg_spend = round(mean(trip_spend))))
cat("Correlation of age and spend, all / solo / family:\n")
print(round(c(all = cor(trips$age, trips$trip_spend),
              solo = with(subset(trips, party == "Solo"), cor(age, trip_spend)),
              family = with(subset(trips, party == "Family"), cor(age, trip_spend))), 3))

cat("\n== Family tent purchase: row percentages ==\n")
tent <- customers %>% group_by(has_kids, income_band) %>%
  summarise(households = n(), buyers = sum(bought_family_tent == "Yes"), .groups = "drop") %>%
  mutate(buy_rate = round(100 * buyers / households, 1))
print(tent)
cat("By children only:\n")
print(customers %>% group_by(has_kids) %>%
        summarise(households = n(), buyers = sum(bought_family_tent == "Yes")) %>%
        mutate(buy_rate = round(100 * buyers / households, 1),
               share_of_buyers = round(100 * buyers / sum(buyers), 1)))
cat("By income only:\n")
print(customers %>% group_by(income_band) %>%
        summarise(households = n(), buyers = sum(bought_family_tent == "Yes")) %>%
        mutate(buy_rate = round(100 * buyers / households, 1)))

cat("\n== Gift cards: December 2024, January 2025, December 2025 ==\n")
print(monthly %>% filter(group == "Gift cards",
                         (year == 2024 & month == 12) | (year == 2025 & month %in% c(1, 12))))
