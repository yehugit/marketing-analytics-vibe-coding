# What R does when nls gets no starting values. Run from inside the diffusion folder.
sales <- read.csv("data/copperline_monthly.csv")
bass_F <- function(t, p, q) (1 - exp(-(p + q) * t)) / (1 + (q / p) * exp(-(p + q) * t))
bass_n <- function(t, m, p, q) m * (bass_F(t, p, q) - bass_F(t - 1, p, q))
for (n in c(18, 48)) {
  d <- sales[sales$month <= n, ]
  r <- withCallingHandlers(
    tryCatch(nls(adopters ~ bass_n(month, m, p, q), data = d),
             error = function(e) paste("ERROR:", conditionMessage(e))),
    warning = function(w) { cat("WARNING:", conditionMessage(w), "\n"); invokeRestart("muffleWarning") })
  cat(n, "months:", if (is.character(r)) r else round(coef(r), 4), "\n")
}
# Note: q is also the name of R's built-in quit function, so nls does not
# treat q as a parameter to estimate and the model fails.
