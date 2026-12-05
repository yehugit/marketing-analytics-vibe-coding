# ch06_baskets.R -- market basket analysis with pair support, confidence, and lift
suppressPackageStartupMessages(library(dplyr))
lines    <- read.csv("data/order_lines.csv")
products <- read.csv("data/products.csv", stringsAsFactors = FALSE)
n_baskets <- n_distinct(lines$order_id)
cat("Baskets:", n_baskets, " mean items:", round(nrow(lines) / n_baskets, 2), "\n")

item_support <- lines %>% distinct(order_id, product_id) %>%
  count(product_id, name = "n_item") %>% mutate(supp_item = n_item / n_baskets)

pairs <- lines %>% distinct(order_id, product_id) %>%
  inner_join(lines %>% distinct(order_id, product_id), by = "order_id",
             suffix = c("_a", "_b"), relationship = "many-to-many") %>%
  filter(product_id_a != product_id_b) %>%
  count(product_id_a, product_id_b, name = "n_both")

rules <- pairs %>%
  left_join(item_support %>% select(product_id_a = product_id, n_a = n_item), by = "product_id_a") %>%
  left_join(item_support %>% select(product_id_b = product_id, n_b = n_item), by = "product_id_b") %>%
  mutate(support    = n_both / n_baskets,
         confidence = n_both / n_a,
         lift       = confidence / (n_b / n_baskets)) %>%
  left_join(products %>% select(product_id_a = product_id, a = product), by = "product_id_a") %>%
  left_join(products %>% select(product_id_b = product_id, b = product), by = "product_id_b")

cat("\nTop rules by lift, no minimum support:\n")
print(rules %>% arrange(desc(lift)) %>% select(a, b, n_both, support, confidence, lift) %>%
        head(4) %>% mutate(across(where(is.numeric), ~ round(.x, 3))))
cat("\nTop rules by lift, support at least 1 percent:\n")
print(rules %>% filter(support >= 0.01) %>% arrange(desc(lift)) %>%
        select(a, b, n_both, support, confidence, lift) %>% head(4) %>%
        mutate(across(where(is.numeric), ~ round(.x, 3))))
fp <- rules %>% filter(a == "Fresh pasta", b == "Pasta sauce")
cat("\nFresh pasta -> Pasta sauce: support", round(fp$support, 4), " confidence",
    round(fp$confidence, 3), " lift", round(fp$lift, 2), "\n")
cat("Pasta sauce baskets:", item_support$n_item[item_support$product_id == 13],
    " Fresh pasta baskets:", item_support$n_item[item_support$product_id == 12], "\n")

# ---- the display experiment ----
dt <- read.csv("data/display_test.csv")
print(dt %>% group_by(display_together) %>% summarise(weeks = n(), mean_units = mean(sauce_units)))
tt <- t.test(sauce_units ~ display_together, data = dt)
cat("Difference (display minus no display):", round(unname(tt$estimate[2] - tt$estimate[1]), 1),
    " 95% CI:", round(sort(-tt$conf.int), 1), " p =", round(tt$p.value, 3), "\n")
write.csv(rules, "data/pair_rules.csv", row.names = FALSE)
