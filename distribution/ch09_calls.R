# Chapter 9: allocating a Wexcombe representative's sales calls.
# Run from inside the ch09 folder:  Rscript ch09_calls.R
source("ch09_functions.R")
hist <- read.csv("data/call_history.csv")
truth <- read.csv("data/accounts_truth.csv")   # known true response (worked example)
budget <- 40; kmax <- 10
accts <- unique(hist$account)

# ---- 1. estimate each account's response curve from the 24-month test ----
fits <- lapply(accts, function(a) fit_one(hist[hist$account == a, ]))
est <- t(sapply(fits, coef)); rownames(est) <- accts
print(round(est, 2))

# predicted and true margin tables, 0..kmax calls
pred <- sapply(fits, function(f) predict(f, newdata = data.frame(calls = 0:kmax)))
tru  <- sapply(seq_along(accts), function(j)
  with(truth[j, ], resp(0:kmax, low, high, shape, half)))
colnames(pred) <- colnames(tru) <- accts

# ---- 2. best plan: dynamic programming over accounts ----
plan_est  <- best_plan(pred, budget)
plan_true <- best_plan(tru, budget)

# ---- 3. the planted error: allocate by average margin per call ----
avg_per_call <- tapply(hist$margin, hist$account, sum) / tapply(hist$calls, hist$account, sum)
avg_per_call <- avg_per_call[accts]
share <- avg_per_call / sum(avg_per_call)
# calls in proportion to average margin per call, capped at kmax, whole numbers
plan_avg <- pmin(kmax, floor(share * budget))
while (sum(plan_avg) < budget) {
  open <- which(plan_avg < kmax)
  j <- open[which.max((share * budget - plan_avg)[open])]
  plan_avg[j] <- plan_avg[j] + 1
}

plan_even <- rep(budget / length(accts), length(accts))

out <- data.frame(account = accts, avg_per_call = round(avg_per_call),
                  even = plan_even, by_average = as.integer(plan_avg),
                  marginal = plan_est, true_best = plan_true)
print(out, row.names = FALSE)
base <- value(rep(0, length(accts)), tru)
for (nm in c("even", "by_average", "marginal", "true_best")) {
  p <- out[[nm]]
  cat(sprintf("%-10s calls %2d  true margin $%s  margin from calls $%s\n", nm, sum(p),
              format(round(value(p, tru)), big.mark = ","), format(round(value(p, tru) - base), big.mark = ",")))
}
# marginal check: last call made vs best call not made (estimated curves)
mg <- function(tab, plan) {
  last <- sapply(seq_along(plan), function(j) if (plan[j] == 0) NA else tab[plan[j] + 1, j] - tab[plan[j], j])
  nxt  <- sapply(seq_along(plan), function(j) if (plan[j] == kmax) NA else tab[plan[j] + 2, j] - tab[plan[j] + 1, j])
  data.frame(account = colnames(tab), calls = plan, last_call = round(last), next_call = round(nxt))
}
print(mg(pred, plan_est), row.names = FALSE)
saveRDS(list(est = est, pred = pred, tru = tru, out = out), "data/calls_results.rds")
