# Chapter 21, "Same Analysis in R": the season mix model translated from python/ch21_main.py.
# Run from the capstone folder: Rscript ch21_same_analysis_in_r.R
d <- read.csv("data/larchmont_weekly.csv")
ch <- c("tv", "search", "social", "display")
adstock <- function(x, lam) { a <- x; for (t in 2:length(x)) a[t] <- x[t] + lam * a[t - 1]; a }
woy <- (d$week - 1) %% 52 + 1
components <- function(p) {
  lam <- plogis(p[6]); b <- exp(p[c(7, 9, 11, 13)]); K <- exp(p[c(8, 10, 12, 14)])
  x <- cbind(adstock(d$tv, lam), d$search, d$social, d$display)
  list(base = p[1] + p[2] * sin(2 * pi * woy / 52) + p[3] * cos(2 * pi * woy / 52) +
         p[4] * d$holiday + p[5] * d$price,
       ch = sweep(x / sweep(x, 2, K, "+"), 2, b, "*"))
}
sse <- function(p) { m <- components(p); sum((d$sales - m$base - rowSums(m$ch))^2) }
report <- function(label, p) {
  r2 <- 1 - sse(p) / sum((d$sales - mean(d$sales))^2)
  per_dollar <- paste(sprintf("%.2f", colSums(components(p)$ch) / colSums(d[ch])), collapse = " ")
  cat(sprintf("%-29s R2 %.3f carryover %.2f per dollar %s\n", label, r2, plogis(p[6]), per_dollar))
}
p0 <- c(mean(d$sales), 0, 0, 100, -50, 0, log(c(300, 150, 100, 60, 150, 80, 100, 80)))
m <- c(mean(adstock(d$tv, 0.6)), colMeans(d[ch[-1]]))
lower <- c(rep(-Inf, 5), qlogis(0.01), rbind(0, log(0.25 * m)))    # K between a quarter of
upper <- c(rep(Inf, 5), qlogis(0.95), rbind(log(3000), log(4 * m)))  # and four times average spend
set.seed(1); best <- NULL
for (s in 1:5) {                                   # five starting points, keep the best
  start <- p0; if (s > 1) start[6:14] <- start[6:14] + rnorm(9, 0, 0.5)
  f <- optim(start, function(p) sse(p) / (2 * 35^2), method = "L-BFGS-B",
             lower = lower, upper = upper, control = list(maxit = 5000))
  if (is.null(best) || f$value < best$value) best <- f
}
report("Bounded, 5 starts (faithful)", best$par)
f_def <- optim(p0, sse)                            # the first version: defaults, one start, no bounds
report("optim defaults, no bounds", f_def$par)
cat("   K values:", signif(exp(f_def$par[c(8, 10, 12, 14)]), 3), " convergence code:", f_def$convergence)
cat("\n")
