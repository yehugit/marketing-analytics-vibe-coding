# Chapter 9: simulate Wrenfield Book Club churn data (all data are invented).
# Run from inside the customer-value folder:  Rscript churn_simulate.R
# Writes three member snapshots to data/ and the true churn and offer
# parameters to data/churn_truth.csv (the chapter states them).
#
# Snapshot 2024: members active on Dec 31, 2024, features as of that date,
#   outcome = did not renew for 2025. Pulled from the warehouse on
#   March 15, 2025, so it also carries days_since_last_login measured on
#   the pull date (the leaked feature).
# Snapshot 2025: same, for the 2026 renewal, plus a randomized retention test:
#   half the members received a $20 renewal credit offer.
# Snapshot 2026: members active on Dec 31, 2026, before any decision
#   (features only); used to compare targeting policies against the truth.

set.seed(9091)
dir.create("data", showWarnings = FALSE)

# ---- true model ----
truth <- c(
  intercept       = -0.35,
  tenure1         =  0.90,   # first renewal
  tenure2         =  0.35,   # second renewal
  tenure_trend    = -0.06,   # per year of tenure beyond 2
  books_12m       = -0.22,   # per book bought in the last 12 months
  months_since    =  0.11,   # months since last purchase
  autorenew       = -1.10,
  discount_join   =  0.35,
  service_contact =  0.25,   # per contact in the last 12 months
  logins_q4       = -0.05    # per website login in Oct-Dec
)
# effect of the $20 offer on the log-odds of churn, by member type
# (disengaged = a latent flag, not in the data; the others are observable)
offer_effect <- c(price_sensitive = -1.20, disengaged = 0.00, other = -0.30)
credit  <- 20        # dollars, paid only by members who renew with the offer
margin  <- 70        # dollars per membership year after the first
disc    <- 0.10

make_snapshot <- function(n) {
  tenure <- pmin(1 + rgeom(n, 0.22), 12)
  diseng <- rbinom(n, 1, 0.18)          # latent: has stopped using the club
  books  <- rpois(n, ifelse(diseng == 1, 0.5, ifelse(tenure == 1, 4, 6)))
  months <- ifelse(diseng == 1, sample(6:12, n, TRUE),
                   ifelse(books == 0, sample(9:12, n, TRUE),
                          pmin(12, floor(rexp(n, 1 / (12 / (books + 1)))))))
  autorenew <- rbinom(n, 1, plogis(-0.6 + 0.15 * pmin(tenure, 8)))
  discount  <- rbinom(n, 1, ifelse(tenure <= 2, 0.45, 0.25))
  contacts  <- rpois(n, 0.4 + 0.6 * discount)
  logins    <- rpois(n, ifelse(diseng == 1, 0.3, pmax(0.3, 1.2 * books)))
  data.frame(member_id = NA, diseng, tenure, books_12m = books, months_since_purchase = months,
             autorenew, discount_join = discount, service_contacts = contacts,
             logins_q4 = logins)
}

member_type <- function(d) {
  ifelse(d$diseng == 1, "disengaged",
         ifelse(d$discount_join == 1 | d$service_contacts >= 2, "price_sensitive", "other"))
}

lin_pred <- function(d) {
  with(d, truth["intercept"] +
         truth["tenure1"] * (tenure == 1) + truth["tenure2"] * (tenure == 2) +
         truth["tenure_trend"] * pmax(tenure - 2, 0) +
         truth["books_12m"] * books_12m + truth["months_since"] * months_since_purchase +
         truth["autorenew"] * autorenew + truth["discount_join"] * discount_join +
         truth["service_contact"] * service_contacts + truth["logins_q4"] * logins_q4)
}

add_logins <- function(d, churn) {
  # days since last login measured on Dec 31 (available at prediction time)
  d$days_since_login_dec31 <- ifelse(d$logins_q4 > 0, sample(0:30, nrow(d), TRUE),
                                     sample(92:200, nrow(d), TRUE))
  # the same field as it appears in a pull run on March 15 of the next year:
  # members who left lost account access on Jan 1 and stopped logging in
  pull_gap <- 74
  stayed_recent <- pmin(rexp(nrow(d), 1 / 9), pull_gap)
  d$days_since_last_login <- ifelse(churn == 1,
                                    d$days_since_login_dec31 + pull_gap,
                                    round(stayed_recent))
  d
}

# ---- 2024 snapshot (training) ----
s24 <- make_snapshot(12000)
s24$member_id <- 100000 + seq_len(nrow(s24))
p24 <- plogis(lin_pred(s24))
s24$churned <- rbinom(nrow(s24), 1, p24)
s24 <- add_logins(s24, s24$churned)
s24$pulled_on <- "2025-03-15"

# ---- 2025 snapshot (test, with randomized offer) ----
s25 <- make_snapshot(12000)
s25$member_id <- 200000 + seq_len(nrow(s25))
s25$offer <- rbinom(nrow(s25), 1, 0.5)
eff25 <- offer_effect[member_type(s25)]
p25 <- plogis(lin_pred(s25) + s25$offer * eff25)
s25$churned <- rbinom(nrow(s25), 1, p25)
s25 <- add_logins(s25, s25$churned)
s25$pulled_on <- "2026-03-15"

# ---- 2026 snapshot (decision population, no outcomes) ----
s26 <- make_snapshot(12000)
s26$member_id <- 300000 + seq_len(nrow(s26))
s26$days_since_login_dec31 <- ifelse(s26$logins_q4 > 0, sample(0:30, nrow(s26), TRUE),
                                     sample(92:200, nrow(s26), TRUE))

drop <- function(d) d[, setdiff(names(d), "diseng")]
write.csv(drop(s24), "data/churn_2024.csv", row.names = FALSE)
write.csv(drop(s25), "data/churn_2025.csv", row.names = FALSE)
write.csv(drop(s26), "data/churn_2026_decision.csv", row.names = FALSE)

# truth for the 2026 population: churn probability with and without the offer
p0 <- plogis(lin_pred(s26))
p1 <- plogis(lin_pred(s26) + offer_effect[member_type(s26)])
write.csv(data.frame(member_id = s26$member_id, type = member_type(s26),
                     p0_true = p0, p1_true = p1),
          "data/churn_2026_truth.csv", row.names = FALSE)
write.csv(data.frame(parameter = c(names(truth), paste0("offer_", names(offer_effect)),
                                   "credit", "margin", "discount_rate"),
                     value = c(truth, offer_effect, credit, margin, disc)),
          "data/churn_truth.csv", row.names = FALSE)

cat(sprintf("Churn rate 2024: %.3f; 2025 control: %.3f; 2025 offer: %.3f\n",
            mean(s24$churned), mean(s25$churned[s25$offer == 0]),
            mean(s25$churned[s25$offer == 1])))
print(table(member_type(s26)))
