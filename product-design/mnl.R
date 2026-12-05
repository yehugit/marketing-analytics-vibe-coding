# Conditional (multinomial) logit for choice-based conjoint, hand-coded with optim.
# Run from this folder: Rscript mnl.R
cbc <- read.csv("data/cbc_choices.csv")
# Price arrives as a text label ("$900", "$1,500", "$2,400"); parse it into dollars.
cbc$price_usd <- as.numeric(gsub("[$,]", "", cbc$price))

design_matrix <- function(d, price = c("dollars", "dummies", "labels")) {
  price <- match.arg(price)
  X <- cbind(rivetta  = d$brand == "Rivetta",
             corwin   = d$brand == "Corwin",
             range70  = d$range == 70,
             range100 = d$range == 100,
             middrive = d$motor == "Mid-drive",
             light    = d$weight == 50)
  X <- X * 1
  if (price == "dollars") X <- cbind(X, price100 = d$price_usd / 100)
  if (price == "dummies") X <- cbind(X, p1500 = (d$price_usd == 1500) * 1, p2400 = (d$price_usd == 2400) * 1)
  if (price == "labels") {   # what model.matrix does with the text labels: alphabetical base level
    f <- factor(d$price)
    M <- model.matrix(~ f)[, -1, drop = FALSE]
    colnames(M) <- paste0("price", levels(f)[-1])
    X <- cbind(X, M)
  }
  X
}

# Log-likelihood: each task is one choice among its alternatives
task_id <- paste(cbc$resp, cbc$task)
neg_ll <- function(b, X, y, task, w = NULL) {
  v  <- as.vector(X %*% b)
  ev <- exp(v - ave(v, task, FUN = max))
  p  <- ev / ave(ev, task, FUN = sum)
  ll <- log(p[y == 1])
  if (is.null(w)) -sum(ll) else -sum(w * ll)
}
fit_mnl <- function(X, y = cbc$chosen, task = task_id, w = NULL) {
  o <- optim(rep(0, ncol(X)), neg_ll, X = X, y = y, task = task, w = w,
             method = "BFGS", hessian = TRUE, control = list(maxit = 500))
  se <- sqrt(diag(solve(o$hessian)))
  data.frame(term = colnames(X), estimate = o$par, se = se, row.names = NULL)
}

X_dol <- design_matrix(cbc, "dollars")
X_dum <- design_matrix(cbc, "dummies")
X_lab <- design_matrix(cbc, "labels")
m_dol <- fit_mnl(X_dol)
m_dum <- fit_mnl(X_dum)
m_lab <- fit_mnl(X_lab)
saveRDS(list(m_dol = m_dol, m_dum = m_dum, m_lab = m_lab), "data/mnl_fits.rds")

cat("Pooled model, price in $100s\n"); print(m_dol, digits = 3)
cat("\nPooled model, price levels as dummies (base $900)\n"); print(m_dum, digits = 3)
cat("\nPooled model, price labels as a factor (R picks the base)\n"); print(m_lab, digits = 3)
cat("Factor levels in R order:", levels(factor(cbc$price)), "\n")

# Willingness to pay for the 100-mile battery over the 40-mile battery
wtp_dol <- -m_dol$estimate[m_dol$term == "range100"] / m_dol$estimate[m_dol$term == "price100"] * 100
# The planted error: treat the $2,400 coefficient as the lowest-to-highest price range
b_top   <- m_lab$estimate[m_lab$term == "price$2,400"]
dpp_lab <- (2400 - 900) / abs(b_top)
wtp_lab <- m_lab$estimate[m_lab$term == "range100"] * dpp_lab
pw_d    <- setNames(m_dum$estimate, m_dum$term)
dpp_dum <- (2400 - 900) / abs(pw_d["p2400"])
cat(sprintf("\nWTP for 100 vs 40 miles, price in dollars: $%.0f\n", wtp_dol))
cat(sprintf("Dollars per utility point, labels model (assumed base $900): $%.0f\n", dpp_lab))
cat(sprintf("WTP for 100 vs 40 miles, labels model: $%.0f\n", wtp_lab))
cat(sprintf("Dollars per utility point, correct dummies (base $900): $%.0f; WTP $%.0f\n",
            dpp_dum, pw_d["range100"] * dpp_dum))
truth <- read.csv("data/true_partworths.csv")
cat(sprintf("True ratio of average part-worths: $%.0f\n",
            -truth$range100[3] / truth$price100[3] * 100))

# Attribute importance from the dummy-coded model
pw <- setNames(m_dum$estimate, m_dum$term)
rng <- c(Brand  = diff(range(c(0, pw[["rivetta"]], pw[["corwin"]]))),
         Range  = diff(range(c(0, pw[["range70"]], pw[["range100"]]))),
         Motor  = abs(pw[["middrive"]]),
         Weight = abs(pw[["light"]]),
         Price  = diff(range(c(0, pw[["p1500"]], pw[["p2400"]]))))
cat("\nAttribute importance (percent of summed ranges)\n")
print(round(100 * rng / sum(rng), 1))
