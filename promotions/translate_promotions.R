# translate_promotions.R
# R translation of the bump, baseline, and post-promotion regressions in
# python/ch14_main.py (the "Same Analysis in R" section of Chapter 14).
# Run from inside the promotions/ folder:  Rscript translate_promotions.R
suppressPackageStartupMessages({library(dplyr); library(tidyr)})

sw <- read.csv("data/store_weeks.csv")
truth <- read.csv("data/true_decomposition.csv")
tv <- setNames(truth$value, truth$quantity)

wide <- sw %>% select(store, week, brand, units, promo) %>%
  pivot_wider(names_from = brand, values_from = c(units, promo))
names(wide) <- gsub(" ", "_", names(wide))
wide <- wide %>% rename(focal_promo = promo_Cindervale) %>%
  mutate(category = units_Cindervale + units_Driftwood + units_Alder_Hill + units_Marlow_Select)

focal <- sw %>% filter(brand == "Cindervale") %>% arrange(store, week) %>%
  group_by(store) %>%
  mutate(after = lag(promo, 1, default = 0) + lag(promo, 2, default = 0) + lag(promo, 3, default = 0),
         keep = promo == 0 & after == 0) %>% ungroup()

# First version: rows put in time order, lags and baseline without care
b <- wide %>% arrange(week) %>%
  mutate(post1 = lag(focal_promo, 1, default = 0),
         post2 = lag(focal_promo, 2, default = 0),
         post3 = lag(focal_promo, 3, default = 0),
         post4 = lag(focal_promo, 4, default = 0),
         post5 = lag(focal_promo, 5, default = 0))
focal <- focal %>% group_by(store) %>%
  mutate(base_runmed = as.numeric(runmed(ifelse(keep, units, NA), 9))) %>% ungroup()

# Corrected: lags within each store in week order; median of clean weeks only
a <- wide %>% arrange(store, week) %>% group_by(store) %>%
  mutate(post1 = lag(focal_promo, 1, default = 0),
         post2 = lag(focal_promo, 2, default = 0),
         post3 = lag(focal_promo, 3, default = 0),
         post4 = lag(focal_promo, 4, default = 0),
         post5 = lag(focal_promo, 5, default = 0)) %>% ungroup()
focal <- focal %>% group_by(store) %>%
  mutate(base_centered = sapply(week, function(w)
    median(units[abs(week - w) <= 4 & keep]))) %>% ungroup()

rhs <- paste("~ focal_promo + post1 + post2 + post3 + post4 + post5",
             "+ promo_Driftwood + promo_Alder_Hill + factor(store)")
terms <- c("focal_promo", "post1", "post2", "post3", "post4", "post5")
n_ev <- sum(focal$promo)
summ <- function(df) {
  f <- coef(lm(as.formula(paste("units_Cindervale", rhs)), data = df))[terms]
  k <- coef(lm(as.formula(paste("category", rhs)), data = df))[terms]
  c(lift_per_promotion = f[[1]], dip_five_weeks = sum(f[-1]),
    net_per_promotion = sum(f), category_net_all = sum(k) * n_ev)
}
out <- data.frame(r_corrected = summ(a), r_first_version = summ(b),
                  truth = c(NA, NA, tv[["focal_net"]] / n_ev, tv[["expansion"]]))
print(round(out, 1))

pw <- focal$promo == 1
cat("\nBump, centered median of clean weeks:",
    round(sum((focal$units - focal$base_centered)[pw])), "\n")
cat("Bump, runmed() on the masked weeks:",
    round(sum((focal$units - focal$base_runmed)[pw])), "\n")
cat("True gross bump:", tv[["gross_bump"]], "\n")
