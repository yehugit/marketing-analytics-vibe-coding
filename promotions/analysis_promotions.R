# analysis_promotions.R
# Measures Cindervale's promotion bump, the post-promotion dip, where the
# extra sales came from, and whether the promotions paid.
# Run from the chapter folder (promotions).

suppressPackageStartupMessages({library(dplyr); library(tidyr); library(ggplot2)})
sw <- read.csv("data/store_weeks.csv")

# ---------------------------------------------------------------- naive bump
focal <- sw %>% filter(brand == "Cindervale") %>% arrange(store, week)
naive <- focal %>% group_by(store) %>%
  mutate(baseline = mean(units[promo == 0])) %>%
  filter(promo == 1) %>% ungroup() %>%
  summarise(events = n(), promo_units = sum(units),
            baseline_units = sum(baseline), bump = sum(units - baseline))
cat("\n== Naive bump ==\n"); print(as.data.frame(naive))

# moving-median baseline: centered 9-week window, promotion weeks and the
# three weeks after each promotion excluded from the window
centered_median <- function(x, keep, k = 9) {
  h <- (k - 1) / 2; n <- length(x)
  sapply(seq_len(n), function(i) {
    w <- max(1, i - h):min(n, i + h)
    median(x[w][keep[w]])
  })
}
mm <- focal %>% group_by(store) %>%
  mutate(after = lag(promo, 1, 0) + lag(promo, 2, 0) + lag(promo, 3, 0),
         keep = promo == 0 & after == 0,
         base_mm = centered_median(units, keep)) %>% ungroup()
bump_mm <- sum((mm$units - mm$base_mm)[mm$promo == 1])
cat("Bump with centered moving-median baseline:", round(bump_mm), "\n")

# ------------------------------------------- lead and lag promotion indicators
add_lags <- function(df, flag) {
  df %>% arrange(store, week) %>% group_by(store) %>%
    mutate(post1 = lag(.data[[flag]], 1, default = 0),
           post2 = lag(.data[[flag]], 2, default = 0),
           post3 = lag(.data[[flag]], 3, default = 0),
           post4 = lag(.data[[flag]], 4, default = 0),
           post5 = lag(.data[[flag]], 5, default = 0)) %>% ungroup()
}
fp <- focal %>% select(store, week, focal_promo = promo)
wide <- sw %>% select(store, week, brand, units, promo) %>%
  pivot_wider(names_from = brand, values_from = c(units, promo))
names(wide) <- gsub(" ", "_", names(wide))
wide <- wide %>% left_join(fp, by = c("store", "week")) %>%
  mutate(category = units_Cindervale + units_Driftwood + units_Alder_Hill + units_Marlow_Select)
wide <- add_lags(wide, "focal_promo")

fit_one <- function(y) {
  f <- as.formula(paste(y, "~ focal_promo + post1 + post2 + post3 + post4 + post5 + promo_Driftwood + promo_Alder_Hill + factor(store)"))
  co <- coef(lm(f, data = wide))
  co[c("focal_promo", "post1", "post2", "post3", "post4", "post5")]
}
ys <- c("units_Cindervale", "units_Driftwood", "units_Alder_Hill", "units_Marlow_Select", "category")
eff <- sapply(ys, fit_one)
cat("\n== Effect of a Cindervale promotion, bags per store (regressions) ==\n")
print(round(eff, 1))

n_ev <- sum(focal$promo)
est <- c(
  gross_bump   = eff["focal_promo", "units_Cindervale"] * n_ev,
  switching    = -sum(eff["focal_promo", ys[2:4]]) * n_ev,
  acceleration = -sum(eff[c("post1", "post2", "post3", "post4", "post5"), "category"]) * n_ev,
  expansion    = sum(eff[, "category"]) * n_ev,
  focal_net    = sum(eff[, "units_Cindervale"]) * n_ev)
truth <- read.csv("data/true_decomposition.csv")
tv <- setNames(truth$value, truth$quantity)
comp <- data.frame(source = names(est), estimate = round(est),
                   truth = as.numeric(tv[names(est)]))
cat("\n== Decomposition: regression estimate vs truth (bags, all events) ==\n")
print(comp, row.names = FALSE)
cat("Shares of the gross bump (truth): switching", round(tv["switching"] / tv["gross_bump"], 3),
    " acceleration", round(tv["acceleration"] / tv["gross_bump"], 3),
    " expansion", round(tv["expansion"] / tv["gross_bump"], 3), "\n")

# -------------------------------------- who gave up the sales (retailer view)
retail_margin <- c(Cindervale = 2.29, Driftwood = 2.19, `Alder Hill` = 2.39, `Marlow Select` = 2.89)
# true two-year change in each brand's bags, from the reader truth file
by_brand <- data.frame(brand = c("Cindervale", "Driftwood", "Alder Hill", "Marlow Select"),
                       delta = as.numeric(tv[c("change_Cindervale", "change_Driftwood",
                                               "change_AlderHill", "change_MarlowSelect")]))
cat("\n== True change in units over two years, by brand ==\n"); print(as.data.frame(by_brand))
cat("Category bags over two years (observed):", sum(sw$units), "\n")

# ------------------------------------------------------- profitability
# Manufacturer: wholesale 6.70, variable cost 3.10, trade deal 2.50 off per bag
# bought on deal. Retailer passes through 2.25 (Cindervale 8.99 -> 6.74) and
# forward buys two extra weeks of baseline volume at the deal price.
mfr_margin <- 6.70 - 3.10; deal <- 2.50; fwd_weeks <- 2
base_wk <- mean(focal$units[focal$promo == 0])
promo_units_A <- sum(focal$units[focal$promo == 1])
fwd_units <- fwd_weeks * base_wk * n_ev
naive_mfr <- mfr_margin * naive$bump - deal * promo_units_A
true_mfr  <- mfr_margin * tv["focal_net"] - deal * (promo_units_A + fwd_units)
cat("\n== Manufacturer: incremental profit over two years ==\n")
cat("Naive (bump x margin, deal on promo-week units):", round(naive_mfr), "\n")
cat("True (net units, deal also on forward-bought units):", round(true_mfr), "\n")
cat("Forward-bought bags:", round(fwd_units), " baseline bags per store-week:", round(base_wk, 1), "\n")

# retailer: margin change by brand + better margin on Cindervale bought on deal
# (promo-week units earn 6.74 - 4.20 = 2.54; forward-bought units resold at
# 8.99 earn 4.79 instead of 2.29)
ret_delta_units <- setNames(by_brand$delta, by_brand$brand)
ret_true <- sum(retail_margin[names(ret_delta_units)] * ret_delta_units) +
  (2.54 - 2.29) * promo_units_A + (4.79 - 2.29) * fwd_units
naive_ret <- retail_margin["Cindervale"] * naive$bump
cat("\n== Retailer: incremental profit over two years ==\n")
cat("Brand team's claim (every bump bag is new category volume):", round(naive_ret), "\n")
cat("True (switching from higher-margin store brand, forward buying):", round(ret_true), "\n")
cat("  of which forward buying:", round((4.79 - 2.29) * fwd_units), "\n")
cat("  of which category margin change:", round(sum(retail_margin[names(ret_delta_units)] * ret_delta_units)), "\n")

# ------------------------------------------------------------ Figure 14.1
dir.create("figures", showWarnings = FALSE)
s1 <- focal %>% filter(store == 1) %>%
  inner_join(read.csv("data/store1_cindervale_without_promotions.csv"), by = "week") %>%
  select(week, observed = units, without_promotions = units_without_promotions) %>%
  pivot_longer(-week, names_to = "series", values_to = "bags")
pw <- focal %>% filter(store == 1, promo == 1) %>% pull(week)
g <- ggplot(s1, aes(week, bags, linetype = series)) +
  geom_vline(xintercept = pw, colour = "grey80") + geom_line() +
  labs(x = "Week", y = "Cindervale bags sold, store 1", linetype = NULL) +
  scale_linetype_discrete(labels = c(observed = "Observed", without_promotions = "Without promotions (simulation truth)")) +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave("figures/fig14_1_bump_and_dip.png", g, width = 7, height = 3.6, dpi = 200)
cat("\nFigure saved.\n")
