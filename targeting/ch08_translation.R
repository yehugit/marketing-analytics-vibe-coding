# ch08_translation.R -- the chapter's main analyses translated from Python to R
# (section "Same Analysis in R"). Run from the chapter folder: Rscript ch08_translation.R
# Reads the stored split (data/test_mailing.csv, column half). Plain ASCII.
suppressPackageStartupMessages({library(dplyr); library(randomForest)})
options(dplyr.summarise.inform = FALSE)

# ---- shown in the chapter: scores, cells, propensity and uplift models ----
orders  <- read.csv("data/orders.csv"); orders$order_date <- as.Date(orders$order_date)
lines   <- read.csv("data/order_lines.csv"); products <- read.csv("data/products.csv")
mailing <- read.csv("data/test_mailing.csv")             # half: "build" or "eval"
day <- as.Date("2025-09-30")

cust <- orders %>% group_by(customer_id) %>%
  summarise(recency_days = as.numeric(day - max(order_date)),
            tenure_years = as.numeric(day - min(order_date)) / 365.25,
            n_orders = n(), spend = sum(order_total)) %>%
  mutate(orders_per_year = n_orders / tenure_years, avg_order = spend / n_orders,
         F_count = ntile(n_orders, 5), R = ntile(-recency_days, 5),
         F = ntile(orders_per_year, 5), M = ntile(spend / tenure_years, 5))
shares <- lines %>% inner_join(products, by = "product_id") %>%
  inner_join(orders, by = "order_id") %>% group_by(customer_id) %>%
  summarise(share_pasta = mean(category == "Pasta and Sauces"),
            share_cookware = mean(category == "Cookware"))
feat <- cust %>% inner_join(mailing, by = "customer_id") %>%
  inner_join(shares, by = "customer_id") %>%
  mutate(lrec = log1p(recency_days), lfreq = log(orders_per_year))

mailed <- filter(feat, mailed == 1)
cells <- mailed %>% group_by(R, F, M) %>% summarise(rate = mean(ordered)) %>%
  filter(rate > 1 / 18)
chosen <- semi_join(mailed, cells, by = c("R", "F", "M"))
cat("One-order customers by count-based F score:", table(cust$F_count[cust$n_orders == 1]), "\n")
cat("Test profit, chosen cells:", 18 * sum(chosen$ordered) - nrow(chosen), "\n")

fml <- ordered ~ recency_days + tenure_years + orders_per_year + n_orders +
  avg_order + share_pasta + share_cookware
bt <- filter(feat, half == "build", mailed == 1)
et <- filter(feat, half == "eval", mailed == 1)
logit <- glm(fml, data = bt, family = binomial)
set.seed(11)
rf <- randomForest(update(fml, factor(.) ~ .), data = bt, ntree = 500, nodesize = 25)
auc <- function(s, y) (mean(rank(s)[y == 1]) - (sum(y) + 1) / 2) / sum(1 - y)
cat("Coefficient on recency_days:", round(coef(logit)["recency_days"], 5),
    " AUC logistic:", round(auc(predict(logit, et), et$ordered), 3),
    " random forest:", round(auc(predict(rf, et, type = "prob")[, 2], et$ordered), 3), "\n")

ba <- filter(feat, half == "build"); ev <- filter(feat, half == "eval")
m_t <- glm(fml, data = filter(ba, mailed == 1), family = binomial)
m_c <- glm(fml, data = filter(ba, mailed == 0), family = binomial)
m_int <- glm(ordered ~ (lrec + lfreq + I(lrec^2)) * mailed, data = ba, family = binomial)
up <- function(m, d) predict(m, mutate(d, mailed = 1), type = "response") -
  predict(m, mutate(d, mailed = 0), type = "response")
qini30 <- function(s) { top <- ev[order(-s)[1:900], ]
  sum(top$ordered * top$mailed) -
    sum(top$ordered * (1 - top$mailed)) * sum(top$mailed) / sum(1 - top$mailed) }
set.seed(3)
cat("Incremental orders, top 30 percent: two-model",
    round(qini30(predict(m_t, ev, type = "response") - predict(m_c, ev, type = "response")), 1),
    " interaction", round(qini30(up(m_int, ev)), 1),
    " propensity", round(qini30(predict(logit, ev)), 1),
    " random", round(qini30(runif(nrow(ev))), 1), "\n")
# ---- end of the part shown in the chapter ----

# ---- recommenders: held-out hit rates ----
pl <- lines %>% inner_join(orders, by = "order_id")
holdout <- function(cut, end) {
  tr <- pl %>% filter(order_date < cut) %>% distinct(customer_id, product_id)
  te <- pl %>% filter(order_date >= cut, order_date <= end) %>%
    distinct(customer_id, product_id) %>% filter(customer_id %in% tr$customer_id) %>%
    anti_join(tr, by = c("customer_id", "product_id"))
  ids <- sort(unique(tr$customer_id))
  B <- matrix(0, length(ids), 30); B[cbind(match(tr$customer_id, ids), tr$product_id)] <- 1
  new <- split(te$product_id, factor(te$customer_id, levels = ids))
  list(B = B, new = new, rows = which(lengths(new) > 0))
}
hit_rate <- function(sc, h) {
  sc[h$B == 1] <- -Inf
  mean(sapply(h$rows, function(i) any(order(-sc[i, ])[1:3] %in% h$new[[i]])))
}
h <- holdout(as.Date("2025-04-01"), day); B <- h$B
nb <- sqrt(colSums(B)); S <- crossprod(B) / outer(nb, nb); diag(S) <- 0
set.seed(2)
cat("Customers evaluated:", length(h$rows),
    " hit rates: item-based", round(hit_rate(B %*% S, h), 3),
    " best sellers", round(hit_rate(matrix(colSums(B), nrow(B), 30, byrow = TRUE), h), 3),
    " random", round(hit_rate(matrix(runif(nrow(B) * 30), nrow(B)), h), 3), "\n")

svd_fit <- function(B) {
  mu <- colMeans(B); s <- svd(sweep(B, 2, mu))
  function(k) sweep(s$u[, seq_len(k), drop = FALSE] %*% diag(s$d[seq_len(k)], k) %*%
                      t(s$v[, seq_len(k), drop = FALSE]), 2, mu, "+")
}
hv <- holdout(as.Date("2024-10-01"), as.Date("2025-03-31"))
ranks <- c(0, 2, 4, 6, 8, 12, 20, 29)
fv <- svd_fit(hv$B)
k <- ranks[which.max(sapply(ranks, function(k) hit_rate(fv(k), hv)))]
cat("Rank chosen on validation data:", k,
    " held-out hit rate:", round(hit_rate(svd_fit(B)(k), h), 3), "\n")

# ---- association rules and the display test ----
bk <- distinct(lines, order_id, product_id); nbk <- n_distinct(bk$order_id)
ni <- count(bk, product_id)$n
pairs <- inner_join(bk, bk, by = "order_id", relationship = "many-to-many") %>%
  filter(product_id.x != product_id.y) %>% count(product_id.x, product_id.y) %>%
  mutate(lift = n / ni[product_id.x] / (ni[product_id.y] / nbk))
cat("Product pairs:", nrow(pairs) / 2, " lift, fresh pasta to pasta sauce:",
    round(pairs$lift[pairs$product_id.x == 12 & pairs$product_id.y == 13], 2), "\n")
dt <- read.csv("data/display_test.csv")
tt <- t.test(sauce_units ~ display_together, data = dt)
cat("Display minus no display:", round(diff(tt$estimate), 1),
    " 95% CI:", round(sort(-tt$conf.int), 1), " p =", round(tt$p.value, 3), "\n")
