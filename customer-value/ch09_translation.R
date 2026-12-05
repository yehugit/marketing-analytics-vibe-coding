# Chapter 9: the chapter's main analyses translated into R.
# Run from inside the customer-value folder:  Rscript ch09_translation.R
# Base R only (no packages), so it runs anywhere R does.

# ---- 1. Book club: lifetime value from the retention-by-tenure curve ----
my <- read.csv("data/club_member_years.csv")
nxt <- data.frame(member_id = my$member_id, tenure = my$tenure - 1, back = 1)
d <- merge(my[my$year <= 2024, ], nxt, all.x = TRUE)
bt <- aggregate(cbind(members = 1, renewed = !is.na(back)) ~ tenure, data = d, FUN = sum,
                na.action = na.pass)
rt <- with(bt[bt$tenure <= 9, ], renewed / members)
tail <- with(bt[bt$tenure %in% 6:9, ], sum(renewed) / sum(members))
S <- c(1, cumprod(c(rt, rep(tail, 50))))[1:60]
t <- 1:60
clv <- sum(ifelse(t == 1, 25, 70) * S / 1.10^(t - 1))
cat(sprintf("Club lifetime value of a new member: $%.2f\n", clv))

# ---- 2. Online shop: BG/NBD by maximum likelihood ----
tx <- read.csv("data/shop_transactions.csv")
tx$week <- as.numeric(as.Date(tx$date) - as.Date("2023-01-02")) / 7
cw <- tx[tx$week < 78, ]
cal <- data.frame(first = tapply(cw$week, cw$customer_id, min),
                  last = tapply(cw$week, cw$customer_id, max),
                  n = tapply(cw$week, cw$customer_id, length))
cal$x <- cal$n - 1; cal$t_x <- cal$last - cal$first; cal$T <- 78 - cal$first
ll <- function(par, x, t_x, T) {
  r <- exp(par[1]); al <- exp(par[2]); a <- exp(par[3]); b <- exp(par[4])
  A3 <- -(r + x) * log(al + T)
  A4 <- ifelse(x > 0, log(a) - log(pmax(b + x - 1, 1e-12)) - (r + x) * log(al + t_x), -Inf)
  m <- pmax(A3, A4)
  sum(lgamma(r + x) - lgamma(r) + r * log(al) + lbeta(a, b + x) - lbeta(a, b) +
        m + log(exp(A3 - m) + exp(A4 - m)))
}
fit <- optim(c(0, log(5), 0, 0), function(p) -ll(p, cal$x, cal$t_x, cal$T),
             method = "L-BFGS-B", lower = rep(-5, 4), upper = rep(6, 4))
est <- exp(fit$par)
cat(sprintf("Repeat purchases %d; r %.3f, alpha %.3f, a %.3f, b %.3f\n",
            sum(cal$x), est[1], est[2], est[3], est[4]))
# expected purchases in the 52-week holdout (Gaussian hypergeometric by series)
h2f1 <- function(a, b, c, z) {
  term <- 1; s <- 1; j <- 0
  while (abs(term) > 1e-10 * abs(s)) {
    term <- term * (a + j) * (b + j) / ((c + j) * (j + 1)) * z; s <- s + term; j <- j + 1
  }
  s
}
cond_exp <- function(p, t, x, t_x, T) {
  r <- p[1]; al <- p[2]; a <- p[3]; b <- p[4]
  hyp <- mapply(function(xi, Ti) h2f1(r + xi, b + xi, a + b + xi - 1, t / (al + Ti + t)), x, T)
  num <- (a + b + x - 1) / (a - 1) * (1 - ((al + T) / (al + T + t))^(r + x) * hyp)
  num / (1 + (x > 0) * (a / (b + x - 1)) * ((al + T) / (al + t_x))^(r + x))
}
hold <- sum(tx$week >= 78 & tx$week < 130)
cat(sprintf("Holdout purchases: predicted %.0f, actual %d\n",
            sum(cond_exp(est, 52, cal$x, cal$t_x, cal$T)), hold))

# ---- 3. Churn model: the repaired model, judged on 2025 members with no offer ----
s24 <- read.csv("data/churn_2024.csv"); s25 <- read.csv("data/churn_2025.csv")
test <- s25[s25$offer == 0, ]
f_clean <- churned ~ I(tenure == 1) + I(tenure == 2) + I(pmax(tenure - 2, 0)) +
  books_12m + months_since_purchase + autorenew + discount_join +
  service_contacts + logins_q4
m_clean <- glm(f_clean, data = s24, family = binomial)
p <- predict(m_clean, test, type = "response"); y <- test$churned
auc <- (sum(rank(p)[y == 1]) - sum(y) * (sum(y) + 1) / 2) / (sum(y) * sum(1 - y))
cat(sprintf("Churn model, 2025 members: AUC %.3f, top-decile lift %.2f\n",
            auc, mean(y[p >= quantile(p, 0.9)]) / mean(y)))
m400 <- glm(f_clean, data = s24[1:400, ], family = binomial)
cat(sprintf("First-renewal coefficient: all members %.3f, first 400 members %.3f\n",
            coef(m_clean)[2], coef(m400)[2]))
