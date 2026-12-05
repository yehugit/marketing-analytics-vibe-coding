# Chapter 11, Same Analysis in R: the Bass fit from python/ch11_main.py translated into R.
# Run from inside the diffusion folder: Rscript ch11_same_analysis_in_r.R
sales <- read.csv("data/copperline_monthly.csv")
bass_F <- function(t, p, q) (1 - exp(-(p + q) * t)) / (1 + (q / p) * exp(-(p + q) * t))
bass_n <- function(t, m, p, q) m * (bass_F(t, p, q) - bass_F(t - 1, p, q))

for (n in c(18, 48)) {
  d <- sales[sales$month <= n, ]
  fit <- nls(adopters ~ bass_n(month, m, p, q), data = d,
             start = list(m = 2 * max(d$cumulative), p = 0.01, q = 0.2),
             algorithm = "port", lower = c(m = max(d$cumulative), p = 1e-6, q = 1e-6),
             upper = c(m = 1e7, p = 1, q = 3))
  est <- coef(fit)
  cat(sprintf("%d months: m = %.0f, p = %.4f, q = %.3f, peak month %.1f\n", n,
              est["m"], est["p"], est["q"], log(est["q"] / est["p"]) / (est["p"] + est["q"])))
}

# ---- checks reported in the section (not shown in the chapter) ----
# nine months, and the twelve-month fit that Python sends to the upper bound
for (n in c(9, 12)) {
  d <- sales[sales$month <= n, ]
  r <- tryCatch({
    f <- nls(adopters ~ bass_n(month, m, p, q), data = d,
             start = list(m = 2 * max(d$cumulative), p = 0.01, q = 0.2),
             algorithm = "port", lower = c(m = max(d$cumulative), p = 1e-6, q = 1e-6),
             upper = c(m = 1e7, p = 1, q = 3))
    se <- summary(f)$coefficients["m", "Std. Error"]
    sprintf("m = %.0f, interval %.0f to %.0f", coef(f)["m"],
            coef(f)["m"] - 1.96 * se, coef(f)["m"] + 1.96 * se)
  }, error = function(e) paste("ERROR:", conditionMessage(e)))
  cat(n, "months:", r, "\n")
}
# no starting values: what R does
for (n in c(18, 48)) {
  d <- sales[sales$month <= n, ]
  r <- withCallingHandlers(
    tryCatch(nls(adopters ~ bass_n(month, m, p, q), data = d),
             error = function(e) paste("ERROR:", conditionMessage(e))),
    warning = function(w) { cat("WARNING:", conditionMessage(w), "\n"); invokeRestart("muffleWarning") })
  cat(n, "months, no starting values:", if (is.character(r)) r else round(coef(r), 4), "\n")
}
# the Stridewell logit models: same person-week file, same estimates as Python
users <- read.csv("data/stridewell_users.csv")
edges <- read.csv("data/stridewell_friendships.csv")
latent <- read.csv("data/stridewell_latent.csv")$enthusiasm
nbrs <- split(c(edges$V2, edges$V1), c(edges$V1, edges$V2))
pw <- do.call(rbind, lapply(1:20, function(w) {
  aw <- users$adopt_week_b
  at_risk <- which(is.na(aw) | aw >= w)
  fa <- vapply(at_risk, function(i) { f <- nbrs[[as.character(i)]]; any(!is.na(aw[f]) & aw[f] < w) }, logical(1))
  data.frame(user = at_risk, friend_adopted = fa, adopted = !is.na(aw[at_risk]) & aw[at_risk] == w)
}))
pw$enthusiasm <- latent[pw$user]
cat("World B, true enthusiasm control:\n")
print(round(coef(summary(glm(adopted ~ friend_adopted + enthusiasm, binomial, pw)))[2, 1:2], 3))
