# control_size_repeats.R -- how much of the achievable incremental profit does the
# uplift model recover when the test holds out 20 percent versus 50 percent of
# customers? Redraws the October test mailing many times (same customers, same
# purchase histories), refits the propensity and uplift models each time, and
# scores each targeting rule against the true incremental response.
# Run from the chapter folder. The true values come from data/truth_customers_reader.csv.
# Plain ASCII.
suppressPackageStartupMessages(library(dplyr))
orders  <- read.csv("data/orders.csv", stringsAsFactors = FALSE)
orders$order_date <- as.Date(orders$order_date)
lines   <- read.csv("data/order_lines.csv")
products <- read.csv("data/products.csv", stringsAsFactors = FALSE)
truth <- read.csv("data/truth_customers_reader.csv", stringsAsFactors = FALSE)
analysis_date <- as.Date("2025-09-30")
n_reps <- as.integer(Sys.getenv("N_REPS", "40"))

cat_share <- lines %>%
  inner_join(products %>% select(product_id, category), by = "product_id") %>%
  inner_join(orders %>% select(order_id, customer_id), by = "order_id") %>%
  group_by(customer_id) %>%
  summarise(share_pasta    = mean(category == "Pasta and Sauces"),
            share_cookware = mean(category == "Cookware"), .groups = "drop")
base <- orders %>% group_by(customer_id) %>%
  summarise(last_order = max(order_date), first_order = min(order_date),
            n_orders = n(), spend = sum(order_total), .groups = "drop") %>%
  mutate(recency_days    = as.numeric(analysis_date - last_order),
         tenure_years    = as.numeric(analysis_date - first_order) / 365.25,
         orders_per_year = n_orders / tenure_years,
         avg_order       = spend / n_orders,
         lrec = log1p(recency_days), lfreq = log(orders_per_year)) %>%
  left_join(cat_share, by = "customer_id") %>%
  inner_join(truth %>% select(customer_id, p_base, p_lift), by = "customer_id") %>%
  arrange(customer_id)

fml <- ordered ~ recency_days + tenure_years + orders_per_year + n_orders +
  avg_order + share_pasta + share_cookware
profit <- 18; cost <- 1
value <- function(sel, d) sum(d$p_lift[sel]) * profit - sum(sel) * cost
top30 <- function(s) rank(-s, ties.method = "first") <= 0.3 * length(s)

one_test <- function(mail_seed, hold_share) {
  d <- base
  set.seed(mail_seed)                       # the same draws ch06_simulate.R makes
  d$mailed  <- rbinom(nrow(d), 1, 1 - hold_share)
  d$ordered <- rbinom(nrow(d), 1, pmin(d$p_base + d$mailed * d$p_lift, 0.95))
  set.seed(808)                             # the same split targeting_models.R makes
  d <- d %>% group_by(mailed) %>%
    mutate(half = ifelse(sample(n()) <= n() / 2, "build", "eval")) %>% ungroup()
  b <- d %>% filter(half == "build")
  logit <- glm(fml, data = b %>% filter(mailed == 1), family = binomial)
  m_int <- glm(ordered ~ (lrec + lfreq + I(lrec^2)) * mailed, data = b, family = binomial)
  d1 <- d; d1$mailed <- 1; d0 <- d; d0$mailed <- 0
  up <- predict(m_int, d1, type = "response") - predict(m_int, d0, type = "response")
  prop <- predict(logit, d, type = "response")
  c(top30_propensity  = value(top30(prop), d),
    top30_interaction = value(top30(up), d),
    interaction_above = value(up > cost / profit, d))
}

res <- bind_rows(lapply(c(0.2, 0.5), function(h)
  bind_rows(lapply(seq_len(n_reps), function(k)
    data.frame(hold_share = h, mail_seed = k, t(one_test(k, h)))))))
write.csv(res, "data/control_size_repeats_r.csv", row.names = FALSE)  # R bonus; the chapter uses python/control_size_repeats.py
cat("True best rule earns", round(value(base$p_lift > cost / profit, base)), "\n")
for (h in c(0.2, 0.5)) {
  r <- res %>% filter(hold_share == h)
  cat("\nHeld out:", h * 100, "percent,", nrow(r), "redrawn tests\n")
  out <- sapply(r[, c("top30_propensity", "top30_interaction", "interaction_above")],
                function(x) c(mean = mean(x), median = median(x), sd = sd(x),
                              p10 = unname(quantile(x, 0.1)), p90 = unname(quantile(x, 0.9))))
  print(round(out))
  cat("Share of tests where the uplift model's top 30 percent beats the propensity top 30 percent:",
      round(mean(r$top30_interaction > r$top30_propensity), 2), "\n")
}
