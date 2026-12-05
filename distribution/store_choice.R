# Chapter 15: store choice with a gravity (Huff) model.
# Fictional home-goods chain; all data simulated (seed 15151).
# Run from inside the distribution folder:  Rscript store_choice.R
set.seed(15151)
dir.create("data", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# ---- the market: a 24 x 24 mile region cut into 1-mile tracts ----
g <- expand.grid(x = 0:23 + 0.5, y = 0:23 + 0.5)
# households: denser toward the center, lumpy
cx <- 12; cy <- 12
g$hh <- round(400 * exp(-((g$x - cx)^2 + (g$y - cy)^2) / 120) + rgamma(nrow(g), 2, 0.02))
spend_per_hh <- 1200                     # yearly category spending, dollars
g$spend <- g$hh * spend_per_hh

stores <- data.frame(
  store = c("Own: Northgate", "Own: Riverside", "Own: Elm Park", "Rival: Hartley", "Rival: Bayline"),
  x     = c(8, 17, 6, 13, 19),
  y     = c(17, 15, 6, 10, 5),
  sqft  = c(40, 35, 30, 60, 45),          # selling space, thousands of square feet
  own   = c(TRUE, TRUE, TRUE, FALSE, FALSE))

# ---- true model ----
alpha_true <- 1.0
lambda_true <- 2.0
dist_mat <- function(g, s) {
  d <- sqrt(outer(g$x, s$x, "-")^2 + outer(g$y, s$y, "-")^2)
  pmax(d, 0.5)                             # a shopper in the same tract still travels
}
huff <- function(s, D, alpha, lambda) {
  u <- sweep(-lambda * log(D), 2, alpha * log(s$sqft), "+")
  u <- u - apply(u, 1, max)
  e <- exp(u); e / rowSums(e)
}
D <- dist_mat(g, stores)
P_true <- huff(stores, D, alpha_true, lambda_true)

# ---- observed data: loyalty-card trips, 60 sampled trips per tract ----
trips <- t(apply(P_true, 1, function(p) rmultinom(1, 60, p)))
colnames(trips) <- stores$store
obs <- cbind(g[, c("x", "y", "hh")], trips)
write.csv(obs, "data/huff_trips.csv", row.names = FALSE)
write.csv(stores, "data/huff_stores.csv", row.names = FALSE)

# ---- estimate alpha and lambda by maximum likelihood ----
negll <- function(par) {
  P <- huff(stores, D, par[1], par[2])
  -sum(trips * log(P))
}
fit <- optim(c(1, 1), negll, method = "L-BFGS-B", lower = c(0.01, 0.01), upper = c(5, 5), hessian = TRUE)
se <- sqrt(diag(solve(fit$hessian)))
cat(sprintf("Estimated alpha %.3f (se %.3f), lambda %.3f (se %.3f); true 1.0 and 2.0\n",
            fit$par[1], se[1], fit$par[2], se[2]))

# ---- the proposed new store ----
new <- data.frame(store = "Own: Millbrook (new)", x = 11, y = 14, sqft = 35, own = TRUE)
stores2 <- rbind(stores, new)
D2 <- dist_mat(g, stores2)

revenue <- function(s, D, alpha, lambda) {
  P <- huff(s, D, alpha, lambda)
  setNames(colSums(P * g$spend), s$store)
}
scenario <- function(alpha, lambda) {
  before <- revenue(stores, D, alpha, lambda)
  after  <- revenue(stores2, D2, alpha, lambda)
  own_before <- sum(before[stores$own]); own_after <- sum(after[stores2$own])
  newrev <- after[new$store]
  c(new_store = newrev, own_gain = own_after - own_before,
    cannibalized = newrev - (own_after - own_before),
    share_cannibalized = (newrev - (own_after - own_before)) / newrev)
}
res <- rbind(
  "lambda = 1 (default)" = scenario(1, 1),
  "estimated"            = scenario(fit$par[1], fit$par[2]),
  "true"                 = scenario(alpha_true, lambda_true))
res_print <- data.frame(model = rownames(res),
  new_store_sales = format(round(res[, 1] / 1e6, 2), nsmall = 2),
  net_gain_to_chain = format(round(res[, 2] / 1e6, 2), nsmall = 2),
  taken_from_own_stores = format(round(res[, 3] / 1e6, 2), nsmall = 2),
  pct_cannibalized = round(100 * res[, 4]))
cat("\nNew store, $ millions per year\n")
print(res_print, row.names = FALSE)

# where the new store's sales come from, by existing store (true model)
src <- function(alpha, lambda) {
  b <- revenue(stores, D, alpha, lambda); a <- revenue(stores2, D2, alpha, lambda)
  round((b - a[stores$store]) / 1e6, 2)
}
cat("\nSales lost by each existing store when the new store opens ($ millions)\n")
print(rbind(default = src(1, 1), true = src(alpha_true, lambda_true)))

# trade area: tracts where the new store would win at least 30% of spending (true model)
P2 <- huff(stores2, D2, alpha_true, lambda_true)
ta <- P2[, ncol(P2)] >= 0.30
P2d <- huff(stores2, D2, 1, 1)
cat(sprintf("\nTracts with at least 30%% share for the new store: true model %d, lambda = 1 model %d\n",
            sum(ta), sum(P2d[, ncol(P2d)] >= 0.30)))

# figure: share of spending captured by the new store, true vs default decay
png("figures/fig15_2_huff.png", width = 1600, height = 800, res = 200)
par(mfrow = c(1, 2), mar = c(3, 3, 3, 1))
for (k in 1:2) {
  P <- if (k == 1) P2 else P2d
  z <- matrix(P[, ncol(P)], 24, 24)
  image(0:23 + 0.5, 0:23 + 0.5, z, col = gray.colors(20, 0.95, 0.2), zlim = c(0, 0.8),
        main = if (k == 1) "True decay (lambda = 2)" else "Default decay (lambda = 1)", xlab = "", ylab = "")
  points(stores2$x, stores2$y, pch = ifelse(stores2$own, 19, 17), cex = 1.3)
  text(new$x, new$y + 1, "new", cex = 0.8)
}
dev.off()
saveRDS(list(fit = fit, se = se, res = res), "data/huff_results.rds")
