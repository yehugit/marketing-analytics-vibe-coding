# Fit the Bass model to Copperline's monthly adoptions with nls,
# using different amounts of history. Run from inside the diffusion folder.
sales <- read.csv("data/copperline_monthly.csv")
truth <- read.csv("data/copperline_truth.csv")

bass_F <- function(t, p, q) (1 - exp(-(p + q) * t)) / (1 + (q / p) * exp(-(p + q) * t))
bass_n <- function(t, m, p, q) m * (bass_F(t, p, q) - bass_F(t - 1, p, q))
peak_month <- function(p, q) log(q / p) / (p + q)

fit_first <- function(n_months, data = sales, start = NULL) {
  d <- data[data$month <= n_months, ]
  # start: market potential at twice the adopters so far, typical p and q
  if (is.null(start)) start <- list(m = 2 * max(d$cumulative), p = 0.01, q = 0.2)
  tryCatch(
    nls(adopters ~ bass_n(month, m, p, q), data = d, start = start,
        algorithm = "port", lower = c(m = max(d$cumulative), p = 1e-6, q = 1e-6),
        upper = c(m = 1e7, p = 1, q = 3),
        control = list(maxiter = 1000)),
    error = function(e) NULL)
}

# ---- the first answer: nine months of data ----
f9 <- fit_first(9)
est9 <- coef(f9)
se9 <- summary(f9)$coefficients[, "Std. Error"]
cat("Nine months of data\n")
print(round(cbind(estimate = est9, std_error = se9), 4))
cat(sprintf("Implied peak month: %.1f\n", peak_month(est9["p"], est9["q"])))
cat(sprintf("Naive 95%% interval for m: %.0f to %.0f\n",
            est9["m"] - 1.96 * se9["m"], est9["m"] + 1.96 * se9["m"]))

# ---- the same model with more history ----
cat("\nEstimates by months of data used\n")
rows <- lapply(c(9:15, 18, 24, 36, 48), function(n) {
  f <- fit_first(n)
  if (is.null(f)) return(data.frame(months = n, m = NA, p = NA, q = NA, peak = NA))
  cf <- coef(f)
  data.frame(months = n, m = round(cf["m"]), p = round(cf["p"], 4),
             q = round(cf["q"], 3), peak = round(peak_month(cf["p"], cf["q"]), 1))
})
by_n <- do.call(rbind, rows); rownames(by_n) <- NULL
print(by_n)
cat("\nTruth: m =", truth$m, " p =", truth$p, " q =", truth$q,
    " peak =", round(truth$peak_month, 1), "\n")
write.csv(by_n, "data/estimates_by_months.csv", row.names = FALSE)

# ---- how stable is a nine-month estimate? 300 simulated launches ----
set.seed(2202)
t <- 1:48
expected <- bass_n(t, truth$m, truth$p, truth$q)
reps <- t(sapply(1:300, function(r) {
  a <- round(expected * exp(rnorm(48, 0, 0.08)))
  d <- data.frame(month = t, adopters = a, cumulative = cumsum(a))
  out <- c()
  for (n in c(9, 18, 36)) {
    f <- fit_first(n, data = d)
    out <- c(out, if (is.null(f)) NA else coef(f)["m"])
  }
  out
}))
colnames(reps) <- c("m_9", "m_18", "m_36")
summ <- apply(reps, 2, function(x) c(
  converged = mean(!is.na(x)),
  median_ratio = median(x / truth$m, na.rm = TRUE),
  p10_ratio = quantile(x / truth$m, 0.10, na.rm = TRUE),
  p90_ratio = quantile(x / truth$m, 0.90, na.rm = TRUE)))
cat("\nEstimated m divided by true m, across 300 simulated launches\n")
print(round(summ, 2))
saveRDS(list(f9 = f9, by_n = by_n, reps = reps), "data/fit_results.rds")
