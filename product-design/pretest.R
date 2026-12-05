# Pretest-market forecast for a new frozen meal line (Marlowe Kitchen, fictional).
# Run from this folder: Rscript pretest.R
set.seed(10303)
boxes <- c("Definitely", "Probably", "Might", "Probably not", "Definitely not")
true_conv <- c(0.42, 0.14, 0.04, 0.01, 0)    # true trial rate by intention box (aware shoppers who can find it)

# --- 15 past launches: survey intention shares and the trial rate later observed in stores ---
past <- t(replicate(15, { p <- rgamma(5, shape = c(3, 5, 5, 3, 2)); p / sum(p) }))
colnames(past) <- boxes
trial_obs <- as.vector(past %*% true_conv) + rnorm(15, 0, 0.008)
stated_rep_past <- runif(15, 0.35, 0.70)                       # in-home-use "would buy most of the time"
obs_rep_past    <- 0.40 * stated_rep_past + rnorm(15, 0, 0.02)  # repeat share later observed
calib <- data.frame(past, trial = trial_obs, stated_repeat = stated_rep_past,
                    observed_repeat = obs_rep_past, check.names = FALSE)
write.csv(round(calib, 4), "data/past_launches.csv", row.names = FALSE)
fit <- lm(trial ~ 0 + Definitely + Probably + Might, data = calib)
w <- coef(fit)
cat("Calibrated conversion weights (true 0.42, 0.14, 0.04):\n"); print(round(w, 3))
rep_ratio <- coef(lm(observed_repeat ~ 0 + stated_repeat, data = calib))
cat("Observed repeat per point of stated repeat (true 0.40):", round(rep_ratio, 3), "\n")

# --- concept-and-product test for the new line: 600 category buyers ---
n <- 600
resp <- sample(boxes, n, replace = TRUE, prob = c(0.21, 0.34, 0.25, 0.12, 0.08))
int_share <- table(factor(resp, levels = boxes)) / n
write.csv(data.frame(respondent = 1:n, intention = resp), "data/concept_test.csv", row.names = FALSE)
print(round(int_share, 3))

households <- 30e6        # households that buy frozen meals
awareness  <- 0.45        # share aware after the first-year campaign
avail      <- 0.65        # share of shoppers whose store carries the line
# Repeat: share of category purchases triers give the new line after trying it
stated_repeat <- 0.55     # in-home-use test: share who say they would buy it "most of the time"
true_repeat   <- 0.40 * stated_repeat   # repeat share later observed among triers (simulation truth)

naive_trial <- (int_share["Definitely"] + int_share["Probably"]) * awareness * avail
calib_trial <- sum(w * int_share[c("Definitely", "Probably", "Might")]) * awareness * avail
true_trial  <- sum(true_conv * int_share) * awareness * avail
tab <- data.frame(
  approach = c("Top two boxes at face value", "Calibrated to past launches", "Simulation truth"),
  trial_pct = round(100 * c(naive_trial, calib_trial, true_trial), 1),
  trial_households_m = round(households * c(naive_trial, calib_trial, true_trial) / 1e6, 2),
  repeat_share = round(c(stated_repeat, stated_repeat * rep_ratio, true_repeat), 3),
  long_run_share_pct = round(100 * c(naive_trial * stated_repeat, calib_trial * stated_repeat * rep_ratio,
                                     true_trial * true_repeat), 2))
print(tab, row.names = FALSE)
