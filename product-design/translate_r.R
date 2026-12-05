# Same pooled conjoint model in R: a faithful translation and a tempting shortcut.
# Run from this folder: Rscript translate_r.R
cbc <- read.csv("data/cbc_choices.csv")
cbc$price_usd <- as.numeric(gsub("[$,]", "", cbc$price))      # "$1,500" becomes 1500
X <- cbind(rivetta  = cbc$brand == "Rivetta",   corwin   = cbc$brand == "Corwin",
           range70  = cbc$range == 70,          range100 = cbc$range == 100,
           middrive = cbc$motor == "Mid-drive", light    = cbc$weight == 50) * 1
X <- cbind(X, price100 = cbc$price_usd / 100)
task_id <- paste(cbc$resp, cbc$task)                         # one choice per respondent per task
neg_ll <- function(b) {
  v  <- as.vector(X %*% b)
  ev <- exp(v - ave(v, task_id, FUN = max))
  p  <- ev / ave(ev, task_id, FUN = sum)                     # normalize within each task
  -sum(log(p[cbc$chosen == 1]))
}
faithful <- optim(rep(0, ncol(X)), neg_ll, method = "BFGS", control = list(maxit = 500))$par
# Shortcut: treat each row as a separate yes/no outcome
shortcut <- coef(glm(cbc$chosen ~ X, family = binomial))[-1]
print(data.frame(term = colnames(X), faithful_optim = round(faithful, 4),
                 binary_glm = round(shortcut, 4), row.names = NULL))
wtp <- function(b) -b[4] / b[7] * 100
cat(sprintf("WTP 100 vs 40 miles: faithful $%.0f, binary shortcut $%.0f\n", wtp(faithful), wtp(shortcut)))
# Base-market shares (Commute 70, Rivetta Range 100, Corwin Basic)
mk <- rbind(c(0, 0, 1, 0, 1, 0, 15), c(1, 0, 0, 1, 0, 1, 24), c(0, 1, 0, 0, 0, 0, 9))
shares <- function(b) { v <- as.vector(mk %*% b); round(100 * exp(v) / sum(exp(v)), 1) }
cat("Base-market shares, faithful:", shares(faithful), "\n")
cat("Base-market shares, binary shortcut:", shares(shortcut), "\n")
# Text labels as a factor: which level becomes the base?
cat("Factor levels, first is the base:", levels(factor(cbc$price)), "\n")
