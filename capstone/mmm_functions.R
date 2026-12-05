# Shared functions for the Chapter 21 marketing mix model.
adstock <- function(x, lam) { a <- numeric(length(x)); a[1] <- x[1]
  for (t in 2:length(x)) a[t] <- x[t] + lam * a[t - 1]; a }
hill <- function(x, K) x / (x + K)

# Unpack a parameter vector on the unconstrained scale
unpack <- function(p) list(
  a0 = p[1], s1 = p[2], s2 = p[3], hol = p[4], price = p[5],
  lam = plogis(p[6]),
  b_tv = exp(p[7]), K_tv = exp(p[8]),
  b_search = exp(p[9]), K_search = exp(p[10]),
  b_social = exp(p[11]), K_social = exp(p[12]),
  b_display = exp(p[13]), K_display = exp(p[14]))

components <- function(p, d, season = TRUE) {
  q <- unpack(p)
  woy <- ((d$week - 1) %% 52) + 1
  seas <- if (season) q$s1 * sin(2 * pi * woy / 52) + q$s2 * cos(2 * pi * woy / 52) else 0
  list(base = q$a0 + seas + q$hol * d$holiday + q$price * d$price,
       tv = q$b_tv * hill(adstock(d$tv, q$lam), q$K_tv),
       search = q$b_search * hill(d$search, q$K_search),
       social = q$b_social * hill(d$social, q$K_social),
       display = q$b_display * hill(d$display, q$K_display))
}
predict_mmm <- function(p, d, season = TRUE) Reduce(`+`, components(p, d, season))

sse <- function(p, d, season = TRUE) sum((d$sales - predict_mmm(p, d, season))^2)

start_values <- function(d) c(mean(d$sales), 0, 0, 100, -50, qlogis(0.5),
  log(300), log(150), log(100), log(60), log(150), log(80), log(100), log(80))

# Bounds: saturation points K are kept between a quarter of and four times each
# channel's average spending, so a channel cannot turn into a constant that
# competes with the intercept (a weak prior written as a bound).
bounds <- function(d) {
  m <- c(mean(adstock(d$tv, 0.6)), mean(d$search), mean(d$social), mean(d$display))
  list(lower = c(-Inf, -Inf, -Inf, -Inf, -Inf, qlogis(0.01),
                 rbind(log(1), log(0.25 * m))),
       upper = c(Inf, Inf, Inf, Inf, Inf, qlogis(0.95),
                 rbind(log(3000), log(4 * m))))
}

fit_mmm <- function(d, season = TRUE, penalty = function(p) 0, starts = 5, seed = 1, sigma = 35) {
  set.seed(seed)
  best <- NULL
  for (s in 1:starts) {
    p0 <- start_values(d)
    if (s > 1) p0[6:14] <- p0[6:14] + rnorm(9, 0, 0.5)
    obj <- function(p) sse(p, d, season) / (2 * sigma^2) + penalty(p)
    b <- bounds(d)
    f <- optim(p0, obj, method = "L-BFGS-B", lower = b$lower, upper = b$upper,
               control = list(maxit = 5000))
    if (is.null(best) || f$value < best$value) best <- f
  }
  best
}

summarize_fit <- function(p, d, season = TRUE) {
  cc <- components(p, d, season)
  spend <- c(tv = sum(d$tv), search = sum(d$search), social = sum(d$social), display = sum(d$display))
  contrib <- c(tv = sum(cc$tv), search = sum(cc$search), social = sum(cc$social), display = sum(cc$display))
  data.frame(channel = names(spend), contribution = contrib, spend = spend,
             per_dollar = contrib / spend, row.names = NULL)
}
