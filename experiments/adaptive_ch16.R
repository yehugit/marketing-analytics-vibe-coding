# Chapter 16: adaptive experiments and valid sequential testing.
# Cobblemere Supply is a fictional retailer; all data are invented.
# Run from this folder: Rscript adaptive_ch16.R
# Writes results to data/ and figures/; prints every number the chapter quotes.

suppressPackageStartupMessages({library(dplyr); library(ggplot2)})
dir.create("data", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# ===============================================================
# Part 1. Four banner headlines: fixed test, epsilon-greedy, Thompson
# ===============================================================
true_rate <- c(A = 0.030, B = 0.033, C = 0.036, D = 0.034)
K <- length(true_rate); best <- which.max(true_rate)
batches <- 40; batch_size <- 1000

thompson_probs <- function(clicks, shows, draws = 2000) {
  sims <- sapply(seq_len(K), function(k)
    rbeta(draws, 1 + clicks[k], 1 + shows[k] - clicks[k]))
  tabulate(max.col(sims), nbins = K) / draws
}

run_policy <- function(policy, eps = 0.10) {
  clicks <- shows <- rep(0, K)
  log <- vector("list", batches)
  for (b in seq_len(batches)) {
    if (policy == "fixed") {
      p <- rep(1 / K, K)
    } else if (policy == "egreedy") {
      rate <- ifelse(shows > 0, clicks / pmax(shows, 1), 0)
      lead <- which(rate == max(rate)); lead <- lead[sample.int(length(lead), 1)]
      p <- rep(eps / K, K); p[lead] <- p[lead] + 1 - eps
    } else {
      p <- thompson_probs(clicks, shows)
    }
    n <- as.vector(rmultinom(1, batch_size, p))
    y <- rbinom(K, n, true_rate)
    shows <- shows + n; clicks <- clicks + y
    log[[b]] <- data.frame(batch = b, arm = names(true_rate), prob = p, n = n, y = y)
  }
  d <- bind_rows(log)
  obs <- clicks / pmax(shows, 1)
  winner <- which.max(obs)
  list(log = d, clicks = sum(clicks),
       expected = sum(shows * true_rate),
       regret = sum(shows) * max(true_rate) - sum(shows * true_rate),
       share_best = shows[best] / sum(shows),
       winner = winner, winner_obs = obs[winner], winner_true = true_rate[winner],
       shows = shows, obs = obs)
}

# One worked run of each policy, same seed for comparability
set.seed(1601)
worked <- lapply(c(fixed = "fixed", egreedy = "egreedy", thompson = "thompson"), run_policy)
cat("\n=== Worked run (40 batches of 1,000) ===\n")
for (nm in names(worked)) {
  w <- worked[[nm]]
  cat(sprintf("%-9s clicks %5d  regret %6.1f  share to C %5.1f%%  winner %s (observed %.2f%%, true %.2f%%)\n",
      nm, w$clicks, w$regret, 100 * w$share_best, names(true_rate)[w$winner],
      100 * w$winner_obs, 100 * w$winner_true))
}
cat("\nThompson worked run, shows and observed rates by arm:\n")
print(data.frame(arm = names(true_rate), true_pct = 100 * true_rate,
                 shown = worked$thompson$shows,
                 observed_pct = round(100 * worked$thompson$obs, 2)))

# Many runs
set.seed(1602)
R <- 500
many <- bind_rows(lapply(c("fixed", "egreedy", "thompson"), function(pol) {
  bind_rows(lapply(seq_len(R), function(r) {
    w <- run_policy(pol)
    data.frame(policy = pol, regret = w$regret, share_best = w$share_best,
               picked_best = w$winner == best,
               winner_gap = w$winner_obs - w$winner_true,
               loser_gap = mean((w$obs - true_rate)[-w$winner]),
               reported_lead = w$winner_obs - max(w$obs[-w$winner]),
               true_lead = w$winner_true - true_rate[-w$winner][which.max(w$obs[-w$winner])])
  }))
}))
summ <- many %>% group_by(policy) %>%
  summarise(mean_regret = mean(regret), share_best = mean(share_best),
            picked_best = mean(picked_best),
            winner_overstatement_pts = 100 * mean(winner_gap),
            loser_understatement_pts = 100 * mean(loser_gap),
            reported_lead_pts = 100 * mean(reported_lead),
            true_lead_pts = 100 * mean(true_lead), .groups = "drop")
cat("\n=== 500 runs per policy ===\n"); print(as.data.frame(summ), digits = 3)
saveRDS(many, "data/bandit_runs.rds")
write.csv(worked$thompson$log, "data/bandit_thompson_log.csv", row.names = FALSE)

# Regret over batches for the figure (average cumulative regret)
set.seed(1603)
curve <- bind_rows(lapply(c("fixed", "egreedy", "thompson"), function(pol) {
  bind_rows(lapply(1:200, function(r) {
    d <- run_policy(pol)$log
    d %>% group_by(batch) %>%
      summarise(reg = sum(n * (max(true_rate) - true_rate[arm])), .groups = "drop") %>%
      mutate(cum = cumsum(reg), run = r, policy = pol)
  }))
})) %>% group_by(policy, batch) %>% summarise(cum = mean(cum), .groups = "drop")
lab <- c(fixed = "Fixed equal split", egreedy = "Epsilon-greedy (10%)", thompson = "Thompson sampling")
g <- ggplot(curve, aes(batch * batch_size / 1000, cum, linetype = policy)) +
  geom_line(linewidth = 0.8) +
  scale_linetype_manual(values = c(fixed = "solid", egreedy = "dashed", thompson = "dotted"),
                        labels = lab, name = NULL) +
  labs(x = "Banner views (thousands)", y = "Expected clicks lost (cumulative regret)") +
  theme_minimal(base_size = 11) + theme(legend.position = "top")
ggsave("figures/fig16_3_regret.png", g, width = 6.5, height = 4, dpi = 300)

# ===============================================================
# Part 2. Two banners during a season of rising demand:
#         naive difference versus inverse-probability weighting
# ===============================================================
B2 <- 30; n2 <- 2000
base <- seq(0.030, 0.050, length.out = B2)        # demand rises through the season
lift_true <- 0.003                                 # banner B adds 0.3 points throughout
truth_lift <- lift_true

run_drift <- function(floor_p = 0.05) {
  clicks <- shows <- c(0, 0); rows <- vector("list", B2)
  for (b in seq_len(B2)) {
    sims <- cbind(rbeta(2000, 1 + clicks[1], 1 + shows[1] - clicks[1]),
                  rbeta(2000, 1 + clicks[2], 1 + shows[2] - clicks[2]))
    pB <- mean(sims[, 2] > sims[, 1])
    pB <- min(max(pB, floor_p), 1 - floor_p)     # keep some traffic on each banner
    arm <- rbinom(n2, 1, pB)                       # 1 = banner B
    y <- rbinom(n2, 1, base[b] + lift_true * arm)
    shows <- shows + c(sum(arm == 0), sum(arm == 1))
    clicks <- clicks + c(sum(y[arm == 0]), sum(y[arm == 1]))
    rows[[b]] <- data.frame(batch = b, arm = arm, y = y, pB = pB)
  }
  bind_rows(rows)
}
estimates <- function(d) {
  naive <- mean(d$y[d$arm == 1]) - mean(d$y[d$arm == 0])
  w1 <- d$arm / d$pB; w0 <- (1 - d$arm) / (1 - d$pB)
  ipw <- sum(w1 * d$y) / sum(w1) - sum(w0 * d$y) / sum(w0)
  strat <- d %>% group_by(batch) %>%
    summarise(diff = mean(y[arm == 1]) - mean(y[arm == 0]), n = n(), .groups = "drop")
  strat <- sum(strat$diff * strat$n) / sum(strat$n)
  c(naive = naive, ipw = ipw, by_batch = strat)
}
set.seed(1604)
drift <- run_drift()
write.csv(drift, "data/banner_season.csv", row.names = FALSE)
cat("\n=== Seasonal banner test (30 batches of 2,000) ===\n")
alloc <- drift %>% group_by(batch) %>% summarise(pB = first(pB), rate = mean(y), .groups = "drop")
cat("Share of traffic to B in batches 1, 10, 20, 30:", round(alloc$pB[c(1, 10, 20, 30)], 3), "\n")
cat("Click rate overall in batches 1-10 and 21-30:",
    round(100 * mean(drift$y[drift$batch <= 10]), 2), round(100 * mean(drift$y[drift$batch > 20]), 2), "\n")
cat("Rates: A", round(100 * mean(drift$y[drift$arm == 0]), 2),
    " B", round(100 * mean(drift$y[drift$arm == 1]), 2), "\n")
e <- estimates(drift)
cat(sprintf("Estimated lift (points): naive %.2f  IPW %.2f  within-batch %.2f  true %.2f\n",
            100 * e["naive"], 100 * e["ipw"], 100 * e["by_batch"], 100 * truth_lift))

set.seed(1605)
rep_est <- t(replicate(300, estimates(run_drift())))
cat("\n300 repetitions, mean (sd) of estimated lift in points:\n")
print(round(100 * rbind(mean = colMeans(rep_est), sd = apply(rep_est, 2, sd)), 3))
saveRDS(rep_est, "data/banner_season_reps.rds")

# ===============================================================
# Part 3. Valid sequential testing for the checkout test
#   No-effect tests (base rate 3.2%, about 4,000 visitors per group per day,
#   28 days) and tests with a true lift of 0.4 points.
# ===============================================================
days <- 28; base_rate <- 0.032
sim_cum <- function(lift) {
  na <- rpois(days, 4000); nb <- rpois(days, 4000)
  ya <- rbinom(days, na, base_rate); yb <- rbinom(days, nb, base_rate + lift)
  NA_ <- cumsum(na); NB <- cumsum(nb); YA <- cumsum(ya); YB <- cumsum(yb)
  pa <- YA / NA_; pb <- YB / NB; pp <- (YA + YB) / (NA_ + NB)
  se0 <- sqrt(pp * (1 - pp) * (1 / NA_ + 1 / NB))          # pooled, for z-tests
  z <- (pb - pa) / se0
  s2 <- pa * (1 - pa) / NA_ + pb * (1 - pb) / NB            # unpooled, for the mixture test
  list(z = z, diff = pb - pa, s2 = s2)
}
tau <- 0.004                                                 # prior sd of the lift: 0.4 points
msprt_p <- function(diff, s2) {
  lam <- sqrt(s2 / (s2 + tau^2)) * exp(tau^2 * diff^2 / (2 * s2 * (s2 + tau^2)))
  cummin(pmin(1, 1 / lam))
}
weekly <- c(7, 14, 21, 28)
pocock_z <- 2.361                    # Pocock constant boundary, 4 looks, two-sided 5%
obf_z <- 2.024 * sqrt(4 / 1:4)       # O'Brien-Fleming boundary, 4 looks, two-sided 5%
decide <- function(s) {
  p <- 2 * pnorm(-abs(s$z))
  out <- c(
    once_day28  = if (p[28] < 0.05) 28 else NA,
    daily_peek  = { d <- which(p < 0.05)[1]; ifelse(is.na(d), NA, d) },
    pocock_wk   = { d <- weekly[which(abs(s$z[weekly]) > pocock_z)[1]]; ifelse(length(d) == 0, NA, d) },
    obf_wk      = { d <- weekly[which(abs(s$z[weekly]) > obf_z)[1]]; ifelse(length(d) == 0, NA, d) },
    always_valid = { d <- which(msprt_p(s$diff, s$s2) < 0.05)[1]; ifelse(is.na(d), NA, d) })
  out
}
set.seed(1606)
null_runs <- t(replicate(4000, decide(sim_cum(0))))
alt_runs  <- t(replicate(4000, decide(sim_cum(0.002))))
seq_tab <- data.frame(
  method = colnames(null_runs),
  false_winners_pct = 100 * colMeans(!is.na(null_runs)),
  power_pct = 100 * colMeans(!is.na(alt_runs)),
  mean_stop_day_when_found = colMeans(alt_runs, na.rm = TRUE))
cat("\n=== Sequential testing, 4,000 simulated tests each ===\n")
print(seq_tab, digits = 3, row.names = FALSE)
write.csv(seq_tab, "data/sequential_methods.csv", row.names = FALSE)

# The opening checkout test, rechecked with the always-valid p-value
ck <- read.csv("data/checkout_test.csv")
NA_ <- cumsum(ck$visitors_a); NB <- cumsum(ck$visitors_b)
pa <- cumsum(ck$orders_a) / NA_; pb <- cumsum(ck$orders_b) / NB
avp <- msprt_p(pb - pa, pa * (1 - pa) / NA_ + pb * (1 - pb) / NB)
cat("\nOpening checkout test, always-valid p-value on days 6, 14, 28:",
    round(avp[c(6, 14, 28)], 3), " minimum over 28 days:", round(min(avp), 3), "\n")
