# ch06_rfm.R -- recency, frequency, and monetary scores for Thistlewood Pantry
suppressPackageStartupMessages(library(dplyr))
orders  <- read.csv("data/orders.csv", stringsAsFactors = FALSE)
orders$order_date <- as.Date(orders$order_date)
mailing <- read.csv("data/test_mailing.csv", stringsAsFactors = FALSE)
analysis_date <- as.Date("2025-09-30")

cust <- orders %>%
  group_by(customer_id) %>%
  summarise(last_order  = max(order_date),
            first_order = min(order_date),
            n_orders    = n(),
            spend       = sum(order_total),
            .groups = "drop") %>%
  mutate(recency_days = as.numeric(analysis_date - last_order),
         years        = as.numeric(analysis_date - first_order) / 365.25,
         orders_per_year = n_orders / years,
         spend_per_year  = spend / years)

cat("Customers:", nrow(cust), "\n")
print(table(pmin(cust$n_orders, 10)))

# ---- assistant's first version: frequency scored on the count of orders ----
score_v1 <- function(d) {
  d %>% mutate(R = ntile(-recency_days, 5),
               F = ntile(n_orders, 5),
               M = ntile(spend, 5))
}
v1a <- score_v1(cust)                              # file in customer_id order
set.seed(1)
v1b <- score_v1(cust[sample(nrow(cust)), ]) %>% arrange(customer_id)  # same file, other row order
cat("F score changes with row order:", sum(v1a$F != v1b$F), "\n")
print(table(n_orders = pmin(v1a$n_orders, 6), F = v1a$F))

# ---- cell response and mailing decision ----
cost <- 1.00; profit <- 18
breakeven <- cost / profit
cat("Break-even response rate:", round(breakeven, 4), "\n")
decide <- function(scored) {
  scored %>% inner_join(mailing, by = "customer_id") %>%
    filter(mailed == 1) %>%
    group_by(R, F, M) %>%
    summarise(n = n(), resp = sum(ordered), .groups = "drop") %>%
    mutate(rate = resp / n, mail = rate > breakeven)
}
cells_a <- decide(v1a); cells_b <- decide(v1b)
dec_a <- v1a %>% left_join(cells_a %>% select(R, F, M, mail), by = c("R","F","M"))
dec_b <- v1b %>% left_join(cells_b %>% select(R, F, M, mail), by = c("R","F","M"))
dec_a$mail[is.na(dec_a$mail)] <- FALSE; dec_b$mail[is.na(dec_b$mail)] <- FALSE
cat("Customers whose mailing decision flips:", sum(dec_a$mail != dec_b$mail), "\n")
cat("Mailed under A:", sum(dec_a$mail), " under B:", sum(dec_b$mail), "\n")

# ---- corrected version: frequency and value per year since first order ----
score_v2 <- function(d) {
  d %>% mutate(R = ntile(-recency_days, 5),
               F = ntile(orders_per_year, 5),
               M = ntile(spend_per_year, 5))
}
v2 <- score_v2(cust)
v2b <- score_v2(cust[sample(nrow(cust)), ]) %>% arrange(customer_id)
cat("v2: F changes with row order:", sum(v2$F != v2b$F),
    " R changes:", sum(v2$R != v2b$R), "\n")
cat("distinct values: recency", n_distinct(cust$recency_days),
    " orders/yr", n_distinct(cust$orders_per_year), "\n")
cells2 <- decide(v2)
cat("cells with customers:", nrow(cells2), " cells marked mail:", sum(cells2$mail),
    " cells under 20 customers:", sum(cells2$n < 20), "\n")
dec2 <- v2 %>% left_join(cells2 %>% select(R,F,M,mail), by = c("R","F","M")) %>%
  inner_join(mailing, by = "customer_id")
dec2$mail[is.na(dec2$mail)] <- FALSE
tm <- dec2 %>% filter(mailed == 1)
cat("Mailed group: n", nrow(tm), " responses", sum(tm$ordered),
    " rate", round(mean(tm$ordered), 4), "\n")
sel <- tm %>% filter(mail)
cat("Chosen cells: n", nrow(sel), " responses", sum(sel$ordered),
    " share of responders", round(sum(sel$ordered)/sum(tm$ordered), 3), "\n")
cat("Profit mail chosen (test):", sum(sel$ordered) * profit - nrow(sel) * cost,
    " mail all:", sum(tm$ordered) * profit - nrow(tm) * cost, "\n")

# ---- response by recency score, mailed versus held out ----
byR <- dec2 %>% group_by(R, mailed) %>% summarise(n = n(), rate = mean(ordered), .groups = "drop")
print(as.data.frame(byR))
saveRDS(list(cust = cust, v2 = v2, cells2 = cells2), "data/rfm_results.rds")

# ---- Judgment sweep: roll-up example and the short-tenure problem with rates ----
local({
  od <- read.csv("data/orders.csv"); od$order_date <- as.Date(od$order_date)
  ad <- as.Date("2025-09-30")
  print(od[od$customer_id == "C00046", ][order(od$order_date[od$customer_id == "C00046"]), ])
  cs <- aggregate(cbind(n_orders = order_id) ~ customer_id, data = od, FUN = length)
  fo <- aggregate(order_date ~ customer_id, data = od, FUN = min)
  cs <- merge(cs, fo, by = "customer_id")
  cs$years <- as.numeric(ad - cs$order_date) / 365.25
  cs$opy <- cs$n_orders / cs$years
  cs$F <- dplyr::ntile(cs$opy, 5)
  cs$F_floor <- dplyr::ntile(cs$n_orders / pmax(cs$years, 0.5), 5)
  cat("tenure under 3 months:", sum(cs$years < 0.25), " with one order:", sum(cs$years < 0.25 & cs$n_orders == 1), "\n")
  cat("top fifth with tenure under 3 months:", sum(cs$F == 5 & cs$years < 0.25),
      " after a half-year floor:", sum(cs$F_floor == 5 & cs$years < 0.25),
      " customers changing score:", sum(cs$F != cs$F_floor), "\n")
  print(head(cs[order(-cs$opy), ], 3))
})
