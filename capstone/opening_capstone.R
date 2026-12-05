# Chapter 21 opening case: the plan built on the model without season terms.
source("mmm_functions.R")
d <- read.csv("data/larchmont_weekly.csv")
fits <- readRDS("data/fits.rds")
truth <- read.csv("data/truth_params.csv"); tp <- setNames(truth$value, truth$param)
avg <- c(mean(d$tv), mean(d$search), mean(d$social), mean(d$display))
plan <- avg + c(0, 30, 0, -30)
wk <- function(x, q) c(q$b_tv * hill(x[1] / (1 - q$lam), q$K_tv), q$b_search * hill(x[2], q$K_search),
  q$b_social * hill(x[3], q$K_social), q$b_display * hill(x[4], q$K_display))
q_ns <- unpack(fits$noseason)
q_t <- list(lam = tp["lam_tv"], b_tv = tp["b_tv"], K_tv = tp["K_tv"], b_search = tp["b_search"], K_search = tp["K_search"],
  b_social = tp["b_social"], K_social = tp["K_social"], b_display = tp["b_display"], K_display = tp["K_display"])
pred <- sum(wk(plan, q_ns)) - sum(wk(avg, q_ns)); tru <- sum(wk(plan, q_t)) - sum(wk(avg, q_t))
cat(sprintf("Move $30k/week from display to search: model without season predicts %+.1f sales/week (%+.0f per year); truth %+.1f (%+.0f per year)\n",
            pred, 52 * pred, tru, 52 * tru))
cat(sprintf("Profit at 45%% margin: predicted %+.0f, true %+.0f per year ($ thousands)\n", 0.45 * 52 * pred, 0.45 * 52 * tru))
