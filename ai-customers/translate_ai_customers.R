# Chapter 20: R translation of the Python survey and conjoint analysis (section "Same Analysis in R").
# Run from this folder: Rscript translate_ai_customers.R
suppressMessages(library(dplyr))
ss <- read.csv("data/synthetic_survey.csv"); pilot <- read.csv("data/human_pilot.csv")
w <- ss$wtp_answer
cat(sprintf("Synthetic mean %.3f, standard error %.4f\n", mean(w), sd(w) / sqrt(length(w))))
grid <- seq(2.49, 6.49, by = 0.25)
best <- function(w) grid[which.max((grid - 1.80) * sapply(grid, function(p) mean(w >= p)))]
cat(sprintf("Recommended price, synthetic survey: %.2f\n", best(w)))

# calibration to the 200-person pilot, spread restored with 50 random draws per persona
cells <- function(d) d %>% group_by(age, income) %>% summarise(m = mean(wtp_answer), n = n(), .groups = "drop")
cmp <- inner_join(cells(ss), cells(pilot), by = c("age", "income"), suffix = c("_syn", "_pilot"))
fit <- lm(m_pilot ~ m_syn, data = cmp, weights = n_pilot)
cm <- predict(fit, newdata = data.frame(m_syn = ave(w, ss$age, ss$income)))
set.seed(20)
cal <- rep(cm, each = 50) + rnorm(50 * length(w), 0, sqrt(max(var(pilot$wtp_answer) - var(cm), 0)))
cat(sprintf("Calibrated: gap 18-34 minus 55+ %.2f, price %.2f\n",
  mean(cal[rep(ss$age == "18-34", each = 50)]) - mean(cal[rep(ss$age == "55+", each = 50)]), best(cal)))

# conjoint: conditional logit, each task a choice among the options shown together
fit_mnl <- function(d) {
  X <- as.matrix(d[, c("size16", "sweet", "organic", "price")])
  grp <- paste(d$resp, d$task)
  nll <- function(b) {
    v <- as.vector(X %*% b)
    -sum((v - ave(v, grp, FUN = function(z) log(sum(exp(z)))))[d$chosen == 1])
  }
  setNames(optim(rep(0, 4), nll, method = "BFGS")$par, colnames(X))
}
d <- read.csv("data/cbc_human.csv")
b <- fit_mnl(d)
P <- data.frame(size16 = c(1, 0, 1), sweet = c(1, 0, 1), organic = c(1, 0, 0), price = c(4.49, 3.49, 3.99))
u <- as.matrix(P) %*% b
cat(sprintf("Conditional logit: organic WTP %.3f; shares %s\n", -b["organic"] / b["price"],
  paste(sprintf("%.3f", exp(u) / sum(exp(u))), collapse = ", ")))

# the row-level shortcut: each option as a separate yes-or-no row
g <- glm(chosen ~ size16 + sweet + organic + price, family = binomial, data = d)
pr <- predict(g, newdata = P, type = "response")
cat(sprintf("Row-level logistic: organic WTP %.3f; probabilities %s (sum %.3f)\n",
  -coef(g)["organic"] / coef(g)["price"], paste(sprintf("%.3f", pr), collapse = ", "), sum(pr)))
