# coupon_test.R
# A $1.50 digital coupon for Cindervale sent through Marlow Market's app,
# with a randomized 10 percent holdout that received nothing.
# Simulates the test (known true effects) and analyzes it two ways.
# Run from inside the promotions/ folder.

suppressPackageStartupMessages(library(dplyr))
set.seed(1415)
N <- 20000
seg <- sample(c("loyal", "occasional", "nonbuyer"), N, replace = TRUE, prob = c(0.20, 0.35, 0.45))
p0  <- c(loyal = 0.55, occasional = 0.15, nonbuyer = 0.03)[seg]     # buy in 4 weeks, no coupon
tau <- c(loyal = 0.03, occasional = 0.10, nonbuyer = 0.02)[seg]     # true lift from coupon
redeem_if_buy <- c(loyal = 0.85, occasional = 0.75, nonbuyer = 0.70)[seg]
sent <- rbinom(N, 1, 0.90)
buy  <- rbinom(N, 1, p0 + tau * sent)
bags <- ifelse(buy == 1, 1 + rbinom(N, 1, 0.10), 0)
redeemed <- sent * buy * rbinom(N, 1, redeem_if_buy)

d <- data.frame(member = 1:N, segment = seg, sent, bought = buy, bags, redeemed)
write.csv(d, "data/coupon_test.csv", row.names = FALSE)

margin <- 3.60; face <- 1.50; handling <- 0.12
red <- sum(d$redeemed)
cost <- red * (face + handling)

# Naive: every redemption is a new sale
naive_inc_bags <- sum(d$bags[d$redeemed == 1])
cat("== Naive reading ==\n")
cat("Coupons sent:", sum(d$sent), " redemptions:", red,
    " bags bought with a coupon:", naive_inc_bags, "\n")
cat("Naive profit:", round(naive_inc_bags * margin - cost), "\n")

# Holdout comparison
rates <- d %>% group_by(sent) %>% summarise(members = n(), bags_per_member = mean(bags))
print(as.data.frame(rates), digits = 4)
lift <- diff(rates$bags_per_member)
inc_bags <- lift * sum(d$sent)
se <- sqrt(var(d$bags[d$sent == 1]) / sum(d$sent) + var(d$bags[d$sent == 0]) / sum(d$sent == 0))
cat("\n== Holdout comparison ==\n")
cat("Incremental bags per member sent:", round(lift, 4), "(95% interval",
    round(lift - 1.96 * se, 4), "to", round(lift + 1.96 * se, 4), ")\n")
cat("Incremental bags:", round(inc_bags), " profit:", round(inc_bags * margin - cost), "\n")
true_inc <- sum(tau[sent == 1] * 1.10)
cat("True expected incremental bags:", round(true_inc), " true profit:",
    round(true_inc * margin - cost), "\n")
cat("Share of redemptions that were incremental:", round(inc_bags / naive_inc_bags, 3), "\n")

# By segment: whom to send the coupon to next time
seg_tab <- d %>% group_by(segment) %>%
  summarise(members = n(),
            lift = mean(bags[sent == 1]) - mean(bags[sent == 0]),
            redeem_rate = mean(redeemed[sent == 1]),
            profit_per_coupon = lift * margin - redeem_rate * (face + handling)) %>%
  mutate(true_lift = c(loyal = 0.03, nonbuyer = 0.02, occasional = 0.10)[segment] * 1.10,
         true_profit_per_coupon = true_lift * margin -
           (c(loyal = 0.58, nonbuyer = 0.05, occasional = 0.25)[segment] *
              c(loyal = 0.85, nonbuyer = 0.70, occasional = 0.75)[segment]) * (face + handling))
cat("\n== By segment ==\n"); print(as.data.frame(seg_tab), digits = 3)
