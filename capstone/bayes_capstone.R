# Chapter 21: a Bayesian version of the mix model, calibrated with two geo experiments.
source("mmm_functions.R")
d <- read.csv("data/larchmont_weekly.csv")
geo <- read.csv("data/geo_experiments.csv")
fits <- readRDS("data/fits.rds")
# Residual spread of the season model, used as the noise scale in the likelihood
sigma <- sqrt(sse(fits$full, d) / (nrow(d) - 14))
cat(sprintf("Residual standard deviation of the season model: %.1f\n", sigma))

# ---- 2. Bayesian calibration -------------------------------------------
# Priors: the experiments say how much search and social add per week at their
# average spending. A weak prior keeps TV carryover near 0.5 (sd 0.2 on the 0-1 scale).
geo_term <- function(p) {
  q <- unpack(p)
  s_hat <- q$b_search * hill(geo$avg_weekly_spend[1], q$K_search)
  o_hat <- q$b_social * hill(geo$avg_weekly_spend[2], q$K_social)
  0.5 * ((s_hat - geo$estimate[1]) / geo$std_error[1])^2 +
  0.5 * ((o_hat - geo$estimate[2]) / geo$std_error[2])^2 +
  0.5 * ((q$lam - 0.5) / 0.2)^2
}
f_bayes <- fit_mmm(d, season = TRUE, penalty = geo_term, starts = 5, sigma = sigma)
p_bayes <- f_bayes$par
cat("\nCalibrated model (posterior mode)\n")
sb <- summarize_fit(p_bayes, d)
print(transform(sb, per_dollar = round(per_dollar, 2), contribution = round(contribution)))

# Posterior draws by random-walk Metropolis sampling. Proposals use the
# curvature of the log posterior at its mode; draws outside the bounds are rejected.
obj <- function(p) sse(p, d) / (2 * sigma^2) + geo_term(p)
H <- optimHess(p_bayes, obj)
e <- eigen((H + t(H)) / 2, symmetric = TRUE)
V <- e$vectors %*% diag(1 / pmax(e$values, 1e-2)) %*% t(e$vectors)
L <- t(chol(0.01 * V))
b <- bounds(d)
inside <- function(p) all(p >= b$lower & p <= b$upper)
set.seed(2124)
n_iter <- 60000
cur <- p_bayes; cur_val <- obj(cur)
keep <- matrix(NA, n_iter, length(cur)); acc <- 0
for (it in 1:n_iter) {
  prop <- cur + as.numeric(L %*% rnorm(length(cur)))
  if (inside(prop)) {
    pv <- obj(prop)
    if (log(runif(1)) < cur_val - pv) { cur <- prop; cur_val <- pv; acc <- acc + 1 }
  }
  keep[it, ] <- cur
}
cat(sprintf("\nMetropolis acceptance rate %.2f\n", acc / n_iter))
draws <- keep[seq(20001, n_iter, by = 20), ]
per_dollar_draws <- t(apply(draws, 1, function(p) summarize_fit(p, d)$per_dollar))
colnames(per_dollar_draws) <- c("tv", "search", "social", "display")
sp <- c(sum(d$social), sum(d$display))
per_dollar_draws <- cbind(per_dollar_draws,
  social_plus_display = (per_dollar_draws[, "social"] * sp[1] + per_dollar_draws[, "display"] * sp[2]) / sum(sp))
cat("Posterior 90% intervals, sales per dollar (5th, 50th, 95th percentiles)\n")
print(t(apply(per_dollar_draws, 2, function(x) round(quantile(x, c(0.05, 0.5, 0.95)), 2))))
saveRDS(list(p_bayes = p_bayes, draws = draws, sigma = sigma), "data/bayes.rds")
