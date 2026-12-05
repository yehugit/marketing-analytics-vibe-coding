# Chapter 14: data structure checks for the promotion analysis
# Run from inside this folder: Rscript data_structure.R
suppressMessages({library(dplyr); library(tidyr); library(readr)})

sw <- read_csv("data/store_weeks.csv", show_col_types = FALSE)
p  <- read_csv("data/panel_purchases.csv", show_col_types = FALSE)

# ---- store file: one row per store, week, and brand (long) ----
cat("store_weeks rows:", nrow(sw), "\n")

# ---- reshape to one row per store and week, with Cindervale's lags built within store ----
wide <- sw %>%
  select(store, week, brand, promo, units) %>%
  pivot_wider(names_from = brand, values_from = c(promo, units)) %>%
  arrange(store, week) %>%
  group_by(store) %>%
  mutate(post1 = lag(promo_Cindervale, 1, default = 0),
         post2 = lag(promo_Cindervale, 2, default = 0)) %>%
  ungroup()
cat("rows after reshaping to one per store-week:", nrow(wide), "\n")

# show a few weeks around store 1's first Cindervale promotion
first_promo <- min(wide$week[wide$store == 1 & wide$promo_Cindervale == 1])
wide %>%
  filter(store == 1, week >= first_promo - 1, week <= first_promo + 3) %>%
  select(store, week, units_Cindervale, promo_Cindervale, post1, post2) %>%
  print()

# ---- panel file: one row per purchase; weeks without a purchase are absent ----
hh_weeks_possible <- n_distinct(p$household) * n_distinct(sw$week)
hh_weeks_with_purchase <- p %>% distinct(household, week) %>% nrow()
cat("households:", n_distinct(p$household), " weeks:", n_distinct(sw$week), "\n")
cat("purchase rows:", nrow(p), "\n")
cat("household-weeks possible:", hh_weeks_possible, "\n")
cat("household-weeks with a purchase:", hh_weeks_with_purchase,
    " share:", round(hh_weeks_with_purchase / hh_weeks_possible, 3), "\n")

# one household's first weeks, as purchases and as household-weeks
h1 <- p %>% filter(household == 1) %>% arrange(week)
print(head(h1, 4))
hw <- tibble(household = 1, week = 1:8) %>%
  left_join(h1 %>% group_by(household, week) %>%
              summarise(bags = sum(bags), brand = first(brand), .groups = "drop"),
            by = c("household", "week")) %>%
  mutate(bought = as.integer(!is.na(bags)), bags = coalesce(bags, 0))
print(hw)

# ---- incidence by household-week, in Cindervale promotion weeks vs other weeks ----
promo_sw <- sw %>% filter(brand == "Cindervale") %>% select(store, week, cind_promo = promo)
hh_store <- p %>% distinct(household, store)
hhw <- hh_store %>%
  tidyr::crossing(week = sort(unique(sw$week))) %>%
  left_join(p %>% distinct(household, week) %>% mutate(bought = 1L), by = c("household", "week")) %>%
  mutate(bought = coalesce(bought, 0L)) %>%
  left_join(promo_sw, by = c("store", "week"))
cat("household-week rows built:", nrow(hhw), "\n")
hhw %>% group_by(cind_promo) %>%
  summarise(household_weeks = n(), incidence = round(mean(bought), 3)) %>% print()

# the version an assistant gets from the purchase rows alone
p %>% left_join(promo_sw, by = c("store", "week")) %>%
  summarise(share_of_purchases_in_promo_weeks = round(mean(cind_promo), 3)) %>% print()
cat("share of store-weeks with a Cindervale promotion:", round(mean(promo_sw$cind_promo), 3), "\n")
