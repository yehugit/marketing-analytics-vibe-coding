# Chapter 15: the same analysis in R (translation of python/ch15_main.py).
# Run from the distribution folder:  Rscript r/ch15_translation.R
# The first block (down to "---- the rest ----") is the excerpt shown in the
# chapter's section on the same analysis in R. Plain ASCII only.
source("ch09_functions.R")   # routing, curve and plan helpers (tour_len, two_opt, held_karp, resp, fit_one, best_plan, value)
cities <- read.csv("data/cities.csv")
W <- sum(cities$truckloads)
gc_miles <- function(lat1, lon1, lat2, lon2) {
  r <- pi / 180
  a <- sin((lat2 - lat1) * r / 2)^2 +
       cos(lat1 * r) * cos(lat2 * r) * sin((lon2 - lon1) * r / 2)^2
  2 * 3958.8 * asin(pmin(1, sqrt(a)))
}
total_dist <- function(p, dist = gc_miles)
  sum(cities$truckloads * dist(p[1], p[2], cities$lat, cities$lon))
total_dist3 <- function(p) {
  d <- sapply(1:3, function(j) gc_miles(p[2 * j - 1], p[2 * j], cities$lat, cities$lon))
  sum(cities$truckloads * apply(d, 1, min))
}

# ---- excerpt shown in the chapter ----
cog <- c(sum(cities$truckloads * cities$lat), sum(cities$truckloads * cities$lon)) / W
one <- optim(cog, total_dist)                      # Nelder-Mead, R's default
cat(sprintf("Best single site: %.2f, %.2f  mean miles %.1f\n", one$par[1], one$par[2], one$value / W))
set.seed(93)
three <- t(replicate(40, {
  st <- c(rbind(runif(3, 28, 46), runif(3, -122, -75)))
  o <- optim(st, total_dist3, control = list(maxit = 6000))
  c(o$par, o$value / W)
}))
table(round(three[, 7]))

# ---- the rest ----
cat("\n---- the rest of the translation ----\n")
total_dist2 <- function(p, dist = gc_miles)
  sum(cities$truckloads * pmin(dist(p[1], p[2], cities$lat, cities$lon),
                               dist(p[3], p[4], cities$lat, cities$lon)))
set.seed(92)
two <- t(replicate(40, {
  st <- c(runif(1, 28, 46), runif(1, -122, -75), runif(1, 28, 46), runif(1, -122, -75))
  o <- optim(st, total_dist2, control = list(maxit = 4000)); c(o$par, o$value / W)
}))
cat(sprintf("Two centers: best mean %.1f, starts within a mile of it %d of 40, worst %.1f\n",
            min(two[, 5]), sum(two[, 5] - min(two[, 5]) < 1), max(two[, 5])))
cat(sprintf("Three centers: best mean %.1f, starts within half a mile of it %d of 40, distinct stops %d, worst %.0f%% above\n",
            min(three[, 7]), sum(three[, 7] - min(three[, 7]) < 0.5), length(unique(round(three[, 7]))),
            100 * (max(three[, 7]) / min(three[, 7]) - 1)))

# routing
rt <- read.csv("data/route_stops.csv"); n <- nrow(rt)
D <- outer(1:n, 1:n, function(i, j) gc_miles(rt$lat[i], rt$lon[i], rt$lat[j], rt$lon[j]))
nn <- nearest_neighbor(D); ex <- held_karp(D)
set.seed(94)
ms <- sapply(1:20, function(r) tour_len(two_opt(c(1, sample(2:n)), D), D))
cat(sprintf("Tours: nearest neighbor %.0f, after 2-opt %.0f, exact %.0f; random 2-opt starts reaching it %d of 20, worst %.0f\n",
            tour_len(nn, D), tour_len(two_opt(nn, D), D), ex$length, sum(abs(ms - ex$length) < 0.5), max(ms)))
D49 <- outer(1:49, 1:49, function(i, j) gc_miles(cities$lat[i], cities$lon[i], cities$lat[j], cities$lon[j]))
set.seed(95)
len49 <- sapply(1:30, function(r) tour_len(two_opt(c(1, sample(2:49)), D49), D49))
cat(sprintf("49 cities, 30 random 2-opt starts: %d distinct tours, %.0f to %.0f miles\n",
            length(unique(round(len49))), min(len49), max(len49)))

# response curves and the call plan
hist <- read.csv("data/call_history.csv"); truth <- read.csv("data/accounts_truth.csv")
accts <- unique(hist$account)
fits <- lapply(accts, function(a) fit_one(hist[hist$account == a, ]))
est <- t(sapply(fits, coef)); rownames(est) <- accts
print(round(est, 2))
pred <- sapply(fits, function(f) predict(f, newdata = data.frame(calls = 0:10)))
tru  <- sapply(seq_along(accts), function(j) with(truth[j, ], resp(0:10, low, high, shape, half)))
plan <- best_plan(pred, 40, kmax = 10)
cat(sprintf("Tallow and Rye fitted margin at 8 calls $%.0f; plan %s; margin from calls $%.0f\n",
            pred[9, accts == "Tallow and Rye"], paste(plan, collapse = ","),
            value(plan, tru) - value(rep(0, 10), tru)))

# Huff model, and the exponential form of distance decay
trips_df <- read.csv("data/huff_trips.csv", check.names = FALSE)
stores <- read.csv("data/huff_stores.csv")
trips <- as.matrix(trips_df[, stores$store])
dmat <- function(s) pmax(sqrt(outer(trips_df$x, s$x, "-")^2 + outer(trips_df$y, s$y, "-")^2), 0.5)
huff <- function(s, D, alpha, lambda, form = "power") {
  dterm <- if (form == "power") log(D) else D
  u <- sweep(-lambda * dterm, 2, alpha * log(s$sqft), "+")
  e <- exp(u - apply(u, 1, max)); e / rowSums(e)
}
Dh <- dmat(stores)
negll <- function(par, form = "power") -sum(trips * log(huff(stores, Dh, par[1], par[2], form)))
fit <- optim(c(1, 1), negll, method = "L-BFGS-B", lower = c(0.01, 0.01), upper = c(5, 5))
fit_e <- optim(c(1, 1), negll, form = "exp", method = "L-BFGS-B", lower = c(0.01, 0.01), upper = c(5, 5))
new <- data.frame(store = "Own: Millbrook (new)", x = 11, y = 14, sqft = 35, own = TRUE)
stores2 <- rbind(stores, new); D2 <- dmat(stores2)
newrev <- function(p, form) sum(huff(stores2, D2, p[1], p[2], form)[, 6] * trips_df$hh * 1200) / 1e6
cat(sprintf("Huff: alpha %.3f, lambda %.3f; new store sales $%.2fM\n", fit$par[1], fit$par[2], newrev(fit$par, "power")))
cat(sprintf("Exponential form: decay %.3f per mile; new store sales $%.2fM; log-likelihood %.1f vs %.1f\n",
            fit_e$par[2], newrev(fit_e$par, "exp"), -fit_e$value, -fit$value))

# territories, sales force size, leads
u <- read.csv("data/counties.csv")
acc <- read.csv("data/salesforce_accounts.csv")
gain <- function(k, j) acc$lift[j] * k / (acc$half[j] + k)
alloc_margin <- function(budget) {
  k <- rep(0, nrow(acc)); total <- 0
  nextgain <- gain(1, seq_len(nrow(acc))) - gain(0, seq_len(nrow(acc)))
  for (c in seq_len(budget)) {
    j <- which.max(nextgain); if (nextgain[j] <= 0) break
    total <- total + nextgain[j]; k[j] <- k[j] + 1
    nextgain[j] <- if (k[j] >= 12) -Inf else gain(k[j] + 1, j) - gain(k[j], j)
  }
  total
}
m <- sapply(0:24 * 80, alloc_margin)
cat(sprintf("Sales force: best size %d reps, margin at 9 reps $%.0f\n", (0:24)[which.max(m - 14000 * 0:24)], m[10]))
leads <- read.csv("data/leads.csv")
train <- leads[leads$arrival <= 18, ]; test <- leads[leads$arrival > 18, ]
m_clean <- glm(won ~ log(employees) + fit_industry + web_visits + contacts + source,
               data = train, family = binomial)
p <- predict(m_clean, test, type = "response")
r <- rank(p); n1 <- sum(test$won); n0 <- sum(1 - test$won)
cat(sprintf("Lead score without meetings: AUC %.3f\n", (sum(r[test$won == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)))
print(round(coef(m_clean), 3))

# the same two slips in R
gc_bug <- function(lat1, lon1, lat2, lon2) {   # latitudes left in degrees inside cos()
  r <- pi / 180
  a <- sin((lat2 - lat1) * r / 2)^2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) * r / 2)^2
  2 * 3958.8 * asin(pmin(1, sqrt(a)))
}
cat("Degrees slip: "); print(tryCatch(suppressWarnings(optim(cog, total_dist, dist = gc_bug)$par),
                                      error = function(e) paste("error:", conditionMessage(e))))
d <- hist[hist$account == "Tallow and Rye", ]
cat("Curve fit with no starting values: ")
print(tryCatch(withCallingHandlers(
  coef(nls(margin ~ low + (high - low) * calls^shape / (half + calls^shape), data = d)),
  warning = function(w) { cat("[warning]", conditionMessage(w), "\n"); invokeRestart("muffleWarning") }),
  error = function(e) paste("error:", conditionMessage(e))))
