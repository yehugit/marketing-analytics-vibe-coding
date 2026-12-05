# Chapter 9. Customer Lifetime Value: What Is a Customer Worth?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The chapter's main analyses, the book club's lifetime value, the shop's BG/NBD model, and the churn model, were translated into R.

> **Prompt**
>
> Translate this chapter's Python code into R. Compute the club's lifetime value from the retention-by-tenure curve, with start-of-year receipts at 10 percent. Fit the BG/NBD model to the shop's calibration period and predict purchases in the 52-week holdout. Fit the repaired churn model, report its AUC and top-decile lift on the 2025 members who were not offered a credit, and print its first-renewal coefficient from all 12,000 members and from the first 400 only.

The assistant wrote the R with no packages and kept each step as the Python has it: the same survival curve, the BG/NBD likelihood maximized from the same starting point within the same bounds, and a logistic regression with the same terms:

```r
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
```

Running it prints:

```text
Club lifetime value of a new member: $158.67
Repeat purchases 14136; r 0.781, alpha 7.492, a 1.011, b 4.679
Holdout purchases: predicted 5744, actual 5803
Churn model, 2025 members: AUC 0.822, top-decile lift 2.86
First-renewal coefficient: all members 0.796, first 400 members 1.257
```

R matches the chapter's Python. The club's value, the count of repeat purchases, r, alpha, a, the holdout prediction, the churn model's accuracy, and both first-renewal coefficients agree to every printed digit, and the churn coefficients agree to about ten decimal places, because both languages maximize the same logistic likelihood. The one gap is b: 4.680 in Python and 4.679 in R. The two optimizers stop at slightly different points where the likelihood is nearly flat, b = 4.6796 against 4.6794, with log-likelihoods equal to six decimal places. The gap moves no conclusion; it shows up only as a last-digit difference in two of the holdout averages printed earlier, 0.454 and 4.607 in Python against 0.453 and 4.608 in R.

> **Prompt**
>
> Redo the club's lifetime value and the shop's BG/NBD model in Python with standard libraries, following each library's usual workflow.

The assistant used numpy_financial for the discounting and the lifetimes package for the BG/NBD model. The code below runs both library versions and prints the numbers in Table 9.3. Table 9.3 compares the chapter's Python, the R translation, and these library versions with the truth.

```python
import numpy_financial as npf
import statsmodels.api as sm
from lifetimes import BetaGeoFitter
from lifetimes.utils import summary_data_from_transaction_data
from sklearn.linear_model import LogisticRegression

# club value: the chapter's sum, and npf.npv with the spreadsheet adjustment
cash = margin(np.arange(1, 61)) * S_tenure
print(f"Club value: chapter ${clv_from_survival(S_tenure):.2f}, "
      f"npf.npv times 1.10 ${npf.npv(0.10, cash) * 1.10:.2f}")
# BG/NBD: lifetimes builds its own weekly summary of the first 78 weeks
summ = summary_data_from_transaction_data(tx[tx.week < cal_end], "customer_id", "date",
                                          freq="W", observation_period_end="2024-06-30")
bgf = BetaGeoFitter().fit(summ.frequency, summ.recency, summ["T"])
lt_pred = bgf.conditional_expected_number_of_purchases_up_to_time(
    52, summ.frequency, summ.recency, summ["T"])
print("Repeat purchases: chapter", cal.x.sum(), " lifetimes", int(summ.frequency.sum()))
print("lifetimes r, alpha, a, b:", bgf.params_.round(3).tolist())
print(f"Holdout purchases predicted: chapter {cal.pred_hold.sum():.0f}, lifetimes {lt_pred.sum():.0f}")

# churn model: statsmodels against scikit-learn's default settings
def features(d):   # the repaired model's terms as columns
    return pd.DataFrame({
        "first_renewal": (d.tenure == 1).astype(int), "second_renewal": (d.tenure == 2).astype(int),
        "years_after_2": np.maximum(d.tenure - 2, 0), "books_12m": d.books_12m,
        "months_since": d.months_since_purchase, "autorenew": d.autorenew,
        "discount_join": d.discount_join, "service_contacts": d.service_contacts,
        "logins_q4": d.logins_q4})

X, y, Xt, yt = features(s24), s24.churned, features(test), test.churned
for n in [len(X), 400]:
    b_sm = sm.Logit(y.iloc[:n], sm.add_constant(X.iloc[:n])).fit(disp=0).params["first_renewal"]
    b_sk = LogisticRegression().fit(X.iloc[:n], y.iloc[:n]).coef_[0][0]
    print(f"First-renewal coefficient, {n} members: statsmodels {b_sm:.3f}, "
          f"scikit-learn default {b_sk:.3f}")
```

```text
Club value: chapter $158.67, npf.npv times 1.10 $174.54
Repeat purchases: chapter 14136  lifetimes 12890
lifetimes r, alpha, a, b: [0.868, 9.848, 0.945, 4.291]
Holdout purchases predicted: chapter 5744, lifetimes 5650
First-renewal coefficient, 12000 members: statsmodels 0.796, scikit-learn default 0.791
First-renewal coefficient, 400 members: statsmodels 1.257, scikit-learn default 1.068
```

**Table ****9****.3.** Python and R results for the chapter's analyses, with Python library defaults and the true values.

| Quantity | Python | R | Python, library defaults | Truth |
|---|---|---|---|---|
| Club lifetime value of a new member | $158.67 | $158.67 | $174.54 | $160.31 |
| Repeat purchases counted in calibration | 14,136 | 14,136 | 12,890 | 14,136 |
| r | 0.781 | 0.781 | 0.868 | 0.800 |
| alpha | 7.492 | 7.492 | 9.848 | 8.000 |
| a | 1.011 | 1.011 | 0.945 | 0.900 |
| b | 4.680 | 4.679 | 4.291 | 4.000 |
| Purchases predicted for the holdout year | 5,744 | 5,744 | 5,650 | 5,803 (actual) |
| Churn model, first-renewal coefficient (12,000 members) | 0.796 | 0.796 | 0.791 | 0.90 |
| Churn model, first-renewal coefficient (first 400 members) | 1.257 | 1.257 | 1.068 | 0.90 |

The library-default column differs in every row, and each difference has a cause.

The lifetime value gap is a timing convention. The spreadsheet NPV function treats the first amount as arriving a year from now, so a start-of-year value requires multiplying by 1 + i. The numpy_financial function npv() does not follow the spreadsheet: it treats the first amount as arriving today. An assistant that knows the spreadsheet rule applies the extra factor anyway, and the value comes out 10 percent too high, $174.54. The test from earlier in the chapter catches it in one line: npf.npv(0.10, [100]) returns 100.0, so the function already counts the first payment at face value and needs no adjustment.

The BG/NBD gaps come from how lifetimes builds the customer summary. Its function summary_data_from_transaction_data() counts periods with a purchase, not purchases. With weekly periods, two purchases in the same week count as one, so 1,246 repeat purchases disappear and recency and age are measured in whole weeks. The model is then fitted to different data and returns different parameters. Its holdout prediction also counts purchase-weeks rather than purchases, so the 5,650 it reports cannot be compared directly with the 5,803 purchases that occurred. Daily periods narrow the gap but do not close it, because some customers bought twice in one day: 13,946 repeat purchases instead of 14,136. Neither convention is wrong. A purchase-week can be a better unit than a purchase when several items bought together reflect one decision. But it is a choice, and the default made it silently.

One more difference stopped the code instead of changing its answer. In pandas, cal.T is not the column named T; it is the transpose of the whole table. The first library version passed cal.T to the model, and lifetimes raised an error about recency exceeding age. Here the language was kind enough to fail loudly. Writing cal["T"] fixes it. Single-letter column names that collide with built-in attributes are worth avoiding in any language.

> **Prompt**
>
> Fit the repaired churn model to the 2024 members again, this time with a general machine learning library as well, and report its AUC and top-decile lift on the 2025 members who were not offered a credit.

The churn model has two library traps of its own, shown in the last two rows of Table 9.3. The assistant fitted it with statsmodels, as in the chapter, and with scikit-learn, the usual machine learning library:

```python
sk_default = LogisticRegression().fit(X, y)
sk_none = LogisticRegression(C=np.inf, max_iter=2000).fit(X, y)
```

The scikit-learn class adds a penalty that shrinks every coefficient toward zero unless told otherwise; its default strength is C = 1. With 12,000 members the shrinkage is invisible: the first-renewal coefficient is 0.791 against 0.796 from statsmodels and R. Fitted to the first 400 members only, the same code gives 1.068 against 1.257. Here the shrunken value happens to sit closer to the truth, 0.90, which is no reason to trust it; a penalty is a modeling choice, and it should be made on purpose. Setting C = np.inf removes it and reproduces statsmodels and R.

The second gap is easier to miss. predict_proba() returns two columns, the probability of each class, and the first column is the probability of staying. Code that takes column 0 as the churn probability ranks members exactly backward:

```python
sm_fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0)    # the fit that matches R
# accuracy of each fit on the 2025 members with no offer
for nm, m in [("statsmodels", None), ("sklearn_default", sk_default), ("sklearn_no_penalty", sk_none)]:
    p = sm_fit.predict(sm.add_constant(Xt)) if m is None else m.predict_proba(Xt)[:, 1]
    cut = np.quantile(p, 0.9)
    print(f"{nm:20s} AUC {roc_auc_score(yt, p):.3f}  top-decile lift {yt[p >= cut].mean() / yt.mean():.2f}")
# the slip: column 0 is the probability of staying, not of leaving
p_wrong = sk_none.predict_proba(Xt)[:, 0]
print(f"column 0 by mistake    AUC {roc_auc_score(yt, p_wrong):.3f}")
```

Running it prints:

```text
statsmodels          AUC 0.822  top-decile lift 2.86
sklearn_default      AUC 0.822  top-decile lift 2.87
sklearn_no_penalty   AUC 0.822  top-decile lift 2.86
column 0 by mistake    AUC 0.178
```

An accuracy below 0.5 is the tell. A model that ranks worse than a coin is almost never real; it is almost always a sign flipped somewhere, and 0.178 is exactly 1 - 0.822.
