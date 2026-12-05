# panel_evidence.R
# What the household panel shows about Cindervale's promotion buyers.
# Run from the chapter folder (promotions).

suppressPackageStartupMessages(library(dplyr))
p <- read.csv("data/panel_purchases.csv") %>% arrange(household, week)

p <- p %>% group_by(household) %>%
  mutate(prev_brand = lag(brand), weeks_since = week - lag(week),
         weeks_to_next = lead(week) - week) %>% ungroup()

cind <- p %>% filter(brand == "Cindervale", !is.na(prev_brand))
ev <- cind %>% group_by(on_promo) %>%
  summarise(purchases = n(),
            prev_other_brand = mean(prev_brand != "Cindervale"),
            bags_per_trip = mean(bags),
            weeks_since_last = mean(weeks_since),
            weeks_to_next = mean(weeks_to_next, na.rm = TRUE))
cat("== Cindervale purchases, by whether the bag was on promotion ==\n")
print(as.data.frame(ev), digits = 3)

# Households' share of Cindervale volume bought on promotion
hh <- p %>% filter(brand == "Cindervale") %>% group_by(household) %>%
  summarise(deal_bags = sum(bags * on_promo), all_bags = sum(bags)) %>%
  mutate(deal_share = deal_bags / all_bags)
cat("\nShare of Cindervale buyers who bought only on promotion:",
    round(mean(hh$deal_share == 1), 3), "\n")
cat("Share of Cindervale bags bought on promotion:",
    round(sum(hh$deal_bags) / sum(hh$all_bags), 3), "\n")

el <- read.csv("data/true_elasticity_shares.csv")
tr <- read.csv("data/true_decomposition.csv"); tv <- setNames(tr$value, tr$quantity)
cat("\n== Two decompositions of the same promotions (true model) ==\n")
out <- data.frame(
  view = c("Elasticity shares (Gupta-style)", "", "",
           "Unit shares of the bump (van Heerde-style)", "", ""),
  component = c(el$component, "switching from other brands",
                "borrowed from later weeks", "category expansion"),
  share = c(el$share, round(c(tv["switching"], tv["acceleration"], tv["expansion"]) / tv["gross_bump"], 3)))
print(out, row.names = FALSE)
