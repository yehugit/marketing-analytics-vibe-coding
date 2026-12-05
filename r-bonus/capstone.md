# Chapter 21. Marketing Mix Modeling: Putting It All Together

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

Mix models are as often built in R as in Python: Meta's Robyn is an R package, while Meridian is a Python library. The season model translates directly: the same adstock and saturation functions, the same season, holiday, and price terms, and the same squared-error objective.

> **Prompt**
>
> Translate the season mix model to R. Fit it to data/larchmont_weekly.csv and print R-squared, TV carryover, and each channel's sales per dollar so I can compare with the Python results.

The assistant's first version left R's optimizer at its defaults: one starting point, no bounds on the parameters, and a search that stops after 500 steps. A faithful translation keeps the Python version's choices, bounding each half-saturation point between a quarter and four times the channel's average spending and taking the best of five starting points:

```r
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
```

```text
Bounded, 5 starts (faithful)  R2 0.956 carryover 0.59 per dollar 2.66 2.65 1.60 0.01
optim defaults, no bounds     R2 0.744 carryover 1.00 per dollar 0.00 4.31 0.00 2.02
   K values: 3.91e+18 1.11e+11 1.39e+15 5.47e+10  convergence code: 1
```

Table 21.4. The season mix model in R and Python, compared with the true values. Sales per dollar by channel.

| Quantity | Python | R, faithful | R, defaults | True |
|---|---|---|---|---|
| R-squared | 0.956 | 0.956 | 0.744 |  |
| TV carryover | 0.59 | 0.59 | 1.00 | 0.60 |
| TV | 2.66 | 2.66 | 0.00 | 2.64 |
| Search | 2.65 | 2.65 | 4.31 | 0.93 |
| Social | 1.61 | 1.60 | 0.00 | 1.74 |
| Display | 0.00 | 0.01 | 2.02 | 0.32 |

The faithful translation matches Python to within 0.01 on every channel, with the same R-squared and carryover. The small gaps come from the two optimizers stopping at slightly different points on a nearly flat surface, and they fall on social and display, the pair whose split the bootstrap showed to be unstable: tiny changes in the fitting route move credit between the two.

The default version fails outright, and for a reason worth knowing. The search ran out of steps far from the best fit: the R-squared is 0.744 instead of 0.956, the carryover sits at its ceiling of 1.00, and every half-saturation point has run off to an absurd value, television's near 4 x 10^18. Television's curve has collapsed to zero, so it gets no credit at all, while search's has become a straight line and its return jumps to $4.31. The only warning is the convergence code of 1, which means the search stopped at its step limit, not at a solution. Python's defaults fail more quietly, as Exercise 9 shows: the fit looks fine, but the curves no longer saturate. A convergence code, or a message such as "converged: False", is the kind of warning an assistant's summary is likely to omit, so ask for it.

The most important row is search. Every version, in both languages, puts search near $2.50 per dollar or above, against a true value of $0.93. A correct translation reproduces the model, including its bias. Agreement between two languages shows that the code does what was intended; it cannot show that the model is right.

The bootstrap and the Metropolis sampler are harder to compare, because the two languages draw different random numbers from the same seed. The R versions in the capstone folder (bootstrap_capstone.R and bayes_capstone.R) agree with the Python results on the middle values and differ in the tails. The R bootstrap put display between $0.00 and $2.03, against $0.00 to $2.28 here. The R sampler, run for 60,000 steps rather than 200,000, put television's median at $2.88 against $2.83 and display's upper limit at $0.48 against $0.38. The posterior modes, found by optimization rather than by random draws, agree to within $0.02 on every channel. Python's own 60,000-step runs moved by as much from one seed to the next, which is why the chapter's sampler runs longer. Gaps like these are a reason to run more refits or a longer chain, not a sign that either language is wrong.
