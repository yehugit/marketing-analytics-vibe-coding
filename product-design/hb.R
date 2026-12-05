# Chapter 10: hierarchical Bayes conjoint in R (Same Analysis in R).
# Run from the chapter folder: Rscript hb.R   (several minutes)
# Uses bayesm (tested with 3.1.6, R 4.3.3).
library(bayesm)
set.seed(1)
cbc <- read.csv("data/cbc_choices.csv")
cbc$price_usd <- as.numeric(gsub("[$,]", "", cbc$price))
X <- cbind(rivetta  = cbc$brand == "Rivetta",   corwin   = cbc$brand == "Corwin",
           range70  = cbc$range == 70,          range100 = cbc$range == 100,
           middrive = cbc$motor == "Mid-drive", light    = cbc$weight == 50) * 1
X <- cbind(X, price100 = cbc$price_usd / 100)
# one list entry per rider: the chosen bike in each task (1-3) and the 36 x 7 design
lgtdata <- lapply(split(seq_len(nrow(cbc)), cbc$resp), function(r) {
  ch <- matrix(cbc$chosen[r], ncol = 3, byrow = TRUE)
  list(y = max.col(ch), X = X[r, ])
})
fit_hb <- function(prior) {
  out <- rhierMnlRwMixture(Data = list(p = 3, lgtdata = lgtdata), Prior = prior,
                           Mcmc = list(R = 20000, keep = 10, nprint = 0))
  b <- out$betadraw[, , 1001:2000]                       # drop the first half as burn-in
  apply(b, c(1, 2), mean)                                # each rider's posterior mean
}
truth <- read.csv("data/true_individual.csv")
report <- function(bhat, label) {
  w_hb <- -bhat[, 4] / bhat[, 7] * 100
  cat(label, "\n")
  print(round(rbind(mean = colMeans(bhat), true_mean = colMeans(truth[, 3:9])), 3))
  cat(sprintf("Median WTP 100 vs 40 miles: $%.0f\n\n", median(w_hb)))
}
invisible(capture.output(b_default <- fit_hb(list(ncomp = 1))))            # package defaults
invisible(capture.output(b_tight <- fit_hb(list(ncomp = 1, nu = 10, V = 10 * 0.1 * diag(7)))))
report(b_default, "Default prior")
report(b_tight, "Prior spread scaled to 0.1")
