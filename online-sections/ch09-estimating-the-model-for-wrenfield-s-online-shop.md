# Chapter 9 online section: Estimating the Model for Wrenfield's Online Shop

## Who Has Left?

> **Prompt**
>
> shop_transactions.csv lists every purchase in Wrenfield's online shop, with customer_id and date. Using the first 78 weeks from January 2, 2023, tell me how many customers we have lost and what share of our customers that is.

The assistant's first answer applied a rule common in retail reporting: a customer with no purchase in the last 26 weeks is counted as lost.

```python
tx = pd.read_csv("data/shop_transactions.csv", parse_dates=["date"])
tx["week"] = (tx.date - pd.Timestamp("2023-01-02")).dt.days / 7   # weeks from Jan 2, 2023
cal_end, hold_end = 78, 130
last = tx[tx.week < cal_end].groupby("customer_id").week.max()
lapsed = last < cal_end - 26               # no purchase in the last 26 weeks
print(f"Lapsed (no purchase in last 26 weeks): {lapsed.sum()} of {len(last)} "
      f"({100 * lapsed.mean():.1f}%)")
```

```text
Lapsed (no purchase in last 26 weeks): 2442 of 4000 (61.1%)
```

By this count the shop had lost 61 percent of its customers within a year and a half, and the report went to the marketing team with a proposal to write those customers off and send all of them a deep win-back discount.

The data also record who had truly dropped out by week 78:

```python
alive = pd.read_csv("data/shop_alive_at_cal_end.csv").set_index("customer_id").alive_at_cal_end
bought = tx[(tx.week >= cal_end) & (tx.week < hold_end)].groupby("customer_id").size()
lost = last.index[lapsed]                                    # the customers labeled lost
again = bought.reindex(lost, fill_value=0)
print(f"Labeled lost but still active: {100 * alive[lost].mean():.1f}%; bought again in the "
      f"next 52 weeks: {100 * (again > 0).mean():.1f}% ({(again > 0).sum()} customers)")
print(f"Their purchases in the next 52 weeks: {again.sum()} of {bought.sum()} "
      f"({100 * again.sum() / bought.sum():.1f}%)")
```

```text
Labeled lost but still active: 44.1%; bought again in the next 52 weeks: 20.6% (502 customers)
Their purchases in the next 52 weeks: 957 of 5803 (16.5%)
```

> **What Went Wrong**
>
> Silence is not departure. Wrenfield's customers buy every ten weeks on average while active, and many buy far less often, so a 26-week gap is common among customers who are still active. The data record who had actually dropped out by week 78. Of the 2,442 customers labeled lost, 44.1 percent were still active, and 20.6 percent bought again in the next 52 weeks, without any discount. Together they made 957 of the 5,803 purchases in that year, 16.5 percent of the shop's business.
>
> The consequences ran in two directions. Writing the lapsed customers off understated the value of the customer base, and a discount sent to all of them would have paid the 502 customers who bought again anyway. The 26-week rule also produced a churn rate that described the rule, not the customers: a 20-week or a 40-week rule would have reported a different churn rate from the same data.
>
> The fix is to stop classifying customers as in or out and to estimate, for each one, the probability of being active, from frequency and recency together.

## Fitting the Model

> **Prompt**
>
> Fit the BG/NBD model of Fader, Hardie, and Lee (2005) by maximum likelihood to each customer's summary of the first 78 weeks: repeat purchases, the week of the last purchase, and the weeks observed, all measured from the customer's first purchase. Keep the four parameters positive. Print the estimates next to the true values: r = 0.80, alpha = 8, a = 0.90, b = 4.0.

The first step summarizes each customer's calibration history as x, t_x, and T, in weeks. The second writes the BG/NBD likelihood, the probability of each customer's history given the four parameters, and finds the parameters that make the observed histories most probable. The model is written out directly from Fader, Hardie, and Lee (2005), so each step can be checked against the paper; packages such as lifetimes in Python and BTYD and CLVTools in R do the same job. The likelihood is evaluated on the log scale, and the parameters are searched on the log scale so they stay positive:

```python
# each customer's calibration summary, in weeks from the first purchase
cal = (tx[tx.week < cal_end].groupby("customer_id").week
       .agg(first="min", last="max", n="size").reset_index())
cal["x"] = cal.n - 1                       # repeat purchases
cal["t_x"] = cal["last"] - cal["first"]    # first to last purchase
cal["T"] = cal_end - cal["first"]          # first purchase to the end of week 78

def bgnbd_ll(par, x, t_x, T):
    r, alpha, a, b = np.exp(par)           # search on the log scale
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = betaln(a, b + x) - betaln(a, b)
    A3 = -(r + x) * np.log(alpha + T)
    A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12))
                  - (r + x) * np.log(alpha + t_x), -np.inf)
    return np.sum(A1 + A2 + np.logaddexp(A3, A4))

data = (cal.x.values, cal.t_x.values, cal["T"].values)
fit = minimize(lambda p: -bgnbd_ll(p, *data), x0=[0, np.log(5), 0, 0],
               method="L-BFGS-B", bounds=[(-5, 6)] * 4)
```

The first version of this code, the one the assistant wrote, searched over the parameters themselves, with no log scale and no bounds. It ran without an error message, printed a stream of warnings about invalid values in a logarithm, and returned negative values for r, alpha, and b, with a log-likelihood that was not a number. The optimizer had wandered into a region where the arithmetic broke down. Nothing stopped the code; only reading the output did. Two checks are worth making on any fitted model before using it: are the parameters plausible, and do the predictions obey basic logic? A purchase rate cannot be negative, and a log-likelihood must be a number. Searching on the log scale within bounds, as above, fixed the problem.

The last lines of the answer put the estimates beside the true values:

```python
# parameters back from the log scale, next to the true values
est = pd.Series(np.exp(fit.x), index=["r", "alpha", "a", "b"])
true_par = pd.Series({"r": 0.80, "alpha": 8.0, "a": 0.90, "b": 4.0})
print(pd.DataFrame({"estimate": est, "truth": true_par}).T.to_string(float_format="%.3f"))
```

Running it prints:

```text
             r  alpha     a     b
estimate 0.781  7.492 1.011 4.680
truth    0.800  8.000 0.900 4.000
```

The estimates are close to the truth. Implied averages are what a manager would read: an estimated purchase rate of 0.781 / 7.492 = 0.104 a week while active, against a true 0.100, and an average dropout probability of 0.18 per purchase both estimated and true.

## Checking Predictions on the Holdout Period

A model that fits the calibration period can still predict poorly. The test that matters is the holdout period, which the model has not seen. For each customer, the model's conditional expectation gives the expected number of purchases in the next 52 weeks, given that customer's x, t_x, and T. Summed over all customers, the prediction is 5,744 purchases; the actual count is 5,803. Grouping customers by their calibration frequency checks the predictions customer by customer, not just in total:

> **Prompt**
>
> Using the fitted model, compute for each customer the probability of still being active at week 78 and the expected number of purchases in the 52-week holdout. Then group customers by repeat purchases in the first 78 weeks, with 7 or more grouped together, and show the number of customers and the average predicted and actual holdout purchases in each group.

The assistant replies with code like this:

```python
# probability a customer is still active at the end of the calibration period
def p_alive(p, x, t_x, T):
    r, alpha, a, b = p
    odds = (a / (b + x - 1)) * ((alpha + T) / (alpha + t_x)) ** (r + x)
    return np.where(x == 0, 1.0, 1 / (1 + odds))

# expected purchases in the next t weeks, given the customer's history
def cond_exp(p, t, x, t_x, T):
    r, alpha, a, b = p
    hyp = hyp2f1(r + x, b + x, a + b + x - 1, t / (alpha + T + t))
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp)
    den = 1 + (x > 0) * (a / (b + x - 1)) * ((alpha + T) / (alpha + t_x)) ** (r + x)
    return num / den

hold = tx[(tx.week >= cal_end) & (tx.week < hold_end)].groupby("customer_id").size()
cal["hold_purchases"] = cal.customer_id.map(hold).fillna(0).astype(int)
cal["p_alive"] = p_alive(est, cal.x, cal.t_x, cal["T"])
cal["pred_hold"] = cond_exp(est, hold_end - cal_end, cal.x, cal.t_x, cal["T"])

# predicted and actual holdout purchases by calibration frequency (7 or more grouped)
by_x = (cal.assign(x_group=cal.x.clip(upper=7)).groupby("x_group")
        .agg(customers=("x", "size"), predicted=("pred_hold", "mean"),
             actual=("hold_purchases", "mean")))
print(by_x.round(3))
```

Running it prints:

```text
         customers  predicted  actual
x_group                              
0              690      0.515   0.504
1              983      0.454   0.458
2              591      0.751   0.763
3              434      1.012   1.039
4              303      1.421   1.304
5              221      1.771   1.955
6              143      2.181   2.196
7              635      4.607   4.665
```

[image: Figure 9.3]

[Figure 9.3: Purchases per customer in the 52-week holdout period, actual (solid) and predicted by the BG/NBD model (dashed), by number of repeat purchases in the calibration period (7 or more grouped). Generated by customer-value/python/ch09_main.py]

The predictions track the actual purchases at every frequency. One pattern is worth noticing: customers with one repeat purchase buy slightly less in the holdout than customers with none. Customers with no repeat purchases cannot yet have dropped out, because in this model dropout happens only after a purchase. That is an assumption of the model, and it is one reason to check a model against holdout data rather than to accept its structure on faith.

## Who Is Still Active?

The probability of being active separates customers that the 26-week rule lumps together. Two customers made exactly four repeat purchases in the calibration period:

> **Prompt**
>
> Among customers with exactly four repeat purchases in the first 78 weeks, show the one whose purchases were most bunched together and the one whose purchases were most spread out, with each one's probability of being active, predicted holdout purchases, and actual holdout purchases.

The assistant replies with code like this:

```python
# four repeat purchases: shortest and longest time from first to last purchase
ex = cal[cal.x == 4].sort_values("t_x", kind="stable").iloc[[0, -1]]
print(ex[["customer_id", "x", "t_x", "T", "p_alive", "pred_hold", "hold_purchases"]]
      .round({"t_x": 1, "T": 1, "p_alive": 4, "pred_hold": 4}).to_string(index=False))
```

Running it prints:

```text
 customer_id  x  t_x    T  p_alive  pred_hold  hold_purchases
        2883  4  3.0 59.6   0.0011     0.0033               0
        1873  4 74.7 76.6   0.8722     2.1955               5
```

Customer 2883 made all five purchases within three weeks and then nothing for 56 weeks. For a customer who buys that fast, such a silence is very unlikely unless the customer has left, and the model gives a probability of about one in a thousand of still being active. Customer 1873 spread the purchases across the whole period, the last one two weeks before its end, and has an 87 percent probability of being active. The first bought nothing in the holdout; the second bought five times.

Across the 2,442 customers the 26-week rule called lost, the model's average probability of being active is 0.45. The truth is 44.1 percent. The model predicts 976 holdout purchases from these customers, and they made 957. The lapsed group is not lost; it is a mix, and the model estimates the mix.

## What Is the Customer Base Worth?

With expected purchases in hand, valuing the base is the same exercise as before. The conditional expectation gives cumulative expected purchases over 52, 104, and 156 weeks; differences give each year's expected purchases. At a margin of $12 a purchase, discounted at 10 percent with each year's purchases counted at its end, the three-year value of the 4,000 customers is $133,656. Customers the 26-week rule would have written off account for $24,284 of it, 18.2 percent.

> **What This Analysis Cannot Tell You**
>
> Every value in this chapter describes customers as they behaved under past marketing. The book club's retention curve reflects the boxes, prices, and reminders members received in the past decade. The shop's purchase rates reflect the promotions customers saw in 2023 and 2024. Neither model says what a new loyalty program, price change, or win-back offer would change. A customer with a high value may be valuable precisely because nothing needs to be spent on her; a customer with a low probability of being active may be unreachable at any price.
>
> Lifetime value says who is worth more, not who would respond to spending. Whether a retention offer changes behavior is a causal question, answered with an experiment, as in the section on whom to save, or with the methods of Chapters 16 and 17. Chapter 8 showed the same gap for targeting: the customers most likely to buy are often those who would buy anyway.
>
> The models also assume a stable world. The BG/NBD model assumes each customer's purchase rate is constant while active and that dropout depends only on the number of purchases. A product launch, a competitor's entry, or a recession breaks those assumptions, and the holdout check, which looks backward, will not warn of it.

```text

```
