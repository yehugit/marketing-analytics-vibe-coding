# Chapter 21 review check for the in-range allocation (plan_safe):
# convergence, bound satisfaction, and which channels have equal marginal
# returns (only those strictly inside their bounds). Run from the capstone folder
# after allocate_capstone.R. Plain ASCII output.
source("mmm_functions.R")
d <- read.csv("data/larchmont_weekly.csv")
bay <- readRDS("data/bayes.rds")
al <- readRDS("data/allocation.rds")
avg <- al$avg; budget <- sum(avg)
hist_max <- c(tv = max(d$tv), search = max(d$search), social = max(d$social), display = max(d$display))
lo <- 0.5 * avg; hi <- pmin(1.5 * avg, hist_max)
q_bay <- unpack(bay$p_bayes)
weekly_hill <- function(x, q) c(
  tv = q$b_tv * hill(x[1] / (1 - q$lam), q$K_tv), search = q$b_search * hill(x[2], q$K_search),
  social = q$b_social * hill(x[3], q$K_social), display = q$b_display * hill(x[4], q$K_display))
f <- function(x) sum(weekly_hill(x, q_bay))

# 1. Rerun the same penalty-based search and report its convergence code
obj <- function(z) { x <- budget * exp(z) / sum(exp(z))
  -f(x) + sum(pmax(0, lo - x)^2 + pmax(0, x - hi)^2) * 1e3 }
o <- optim(log(avg), obj, control = list(maxit = 20000, reltol = 1e-12))
x_pen <- setNames(budget * exp(o$par) / sum(exp(o$par)), names(avg))
cat(sprintf("Penalty search: convergence code %d (0 = converged), %d function evaluations\n",
            o$convergence, o$counts[1]))
cat("Plan ($ thousands):", sprintf("%s %.2f", names(x_pen), x_pen), "\n")
cat(sprintf("Budget used: %.3f of %.3f\n", sum(x_pen), budget))
viol <- setNames(pmax(0, lo - x_pen) + pmax(0, x_pen - hi), names(avg))
cat("Bound violation by channel (dollars a week):", sprintf("%s %.0f", names(viol), 1000 * viol), "\n")
cat("Lower bounds:", sprintf("%.2f", lo), " Upper bounds:", sprintf("%.2f", hi), "\n")

# 2. Marginal returns at the plan
mr <- sapply(1:4, function(k) { h <- 0.01; u <- x_pen; u[k] <- u[k] + h; v <- x_pen; v[k] <- v[k] - h
  (f(u) - f(v)) / (2 * h) })
names(mr) <- names(avg)
status <- ifelse(x_pen - lo < 0.05, "at lower bound", ifelse(hi - x_pen < 0.05, "at upper bound", "interior"))
print(data.frame(channel = names(avg), spend = round(x_pen, 2), marginal_return = round(mr, 3), status = status),
      row.names = FALSE)

# 3. Independent check with a solver that handles the bounds and the budget
#    directly (sequential quadratic programming, no penalty).
suppressPackageStartupMessages(library(nloptr))
num_grad <- function(g, x, h = 1e-4) sapply(seq_along(x), function(k) {
  u <- x; u[k] <- u[k] + h; v <- x; v[k] <- v[k] - h; (g(u) - g(v)) / (2 * h) })
s <- nloptr(x0 = unname(avg), eval_f = function(x) -f(x), eval_grad_f = function(x) -num_grad(f, x),
  lb = unname(lo), ub = unname(hi),
  eval_g_eq = function(x) sum(x) - budget, eval_jac_g_eq = function(x) matrix(1, 1, 4),
  opts = list(algorithm = "NLOPT_LD_SLSQP", xtol_rel = 1e-10, maxeval = 5000))
x3 <- setNames(s$solution, names(avg))
cat(sprintf("Constrained solver: status %d (%s)\n", s$status, s$message))
cat("Plan ($ thousands):", sprintf("%s %.2f", names(x3), x3), "\n")
cat(sprintf("Model gain in weekly sales: penalty plan %.2f, constrained plan %.2f\n",
            f(x_pen) - f(avg), f(x3) - f(avg)))
