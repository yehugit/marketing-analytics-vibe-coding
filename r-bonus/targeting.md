# Chapter 8. Targeting and Personalization: Whom Should We Target?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The chapter's analyses, the quintile scores, the cell rule, the propensity and uplift models, the held-out tests of both recommenders, and the association rules, are short enough to translate in one request.

> **Prompt**
>
> Translate this chapter's Python code into R, using the building and evaluation halves stored in the column half of test_mailing.csv: score frequency by quintile of the number of orders and of orders per year, choose the cells from the test mailing, refit the logistic and random forest propensity models and both uplift models, compare the incremental orders in the top 30 percent of the evaluation half under each ranking, rerun the held-out evaluations of the item-based and six-factor recommenders, compute association rules for pairs of products, and repeat the display test. Report anything that differs from the Python results.

The heart of the translation, the scores, the cells, and the propensity and uplift models, is below. The recommenders, the association rules, and the display test follow in the same style in the full script, ch08_translation.R in the chapter's folder.

```r
suppressPackageStartupMessages({library(dplyr); library(randomForest)})
options(dplyr.summarise.inform = FALSE)

orders  <- read.csv("data/orders.csv"); orders$order_date <- as.Date(orders$order_date)
lines   <- read.csv("data/order_lines.csv"); products <- read.csv("data/products.csv")
mailing <- read.csv("data/test_mailing.csv")             # half: "build" or "eval"
day <- as.Date("2025-09-30")

cust <- orders %>% group_by(customer_id) %>%
  summarise(recency_days = as.numeric(day - max(order_date)),
            tenure_years = as.numeric(day - min(order_date)) / 365.25,
            n_orders = n(), spend = sum(order_total)) %>%
  mutate(orders_per_year = n_orders / tenure_years, avg_order = spend / n_orders,
         F_count = ntile(n_orders, 5), R = ntile(-recency_days, 5),
         F = ntile(orders_per_year, 5), M = ntile(spend / tenure_years, 5))
shares <- lines %>% inner_join(products, by = "product_id") %>%
  inner_join(orders, by = "order_id") %>% group_by(customer_id) %>%
  summarise(share_pasta = mean(category == "Pasta and Sauces"),
            share_cookware = mean(category == "Cookware"))
feat <- cust %>% inner_join(mailing, by = "customer_id") %>%
  inner_join(shares, by = "customer_id") %>%
  mutate(lrec = log1p(recency_days), lfreq = log(orders_per_year))

mailed <- filter(feat, mailed == 1)
cells <- mailed %>% group_by(R, F, M) %>% summarise(rate = mean(ordered)) %>%
  filter(rate > 1 / 18)
chosen <- semi_join(mailed, cells, by = c("R", "F", "M"))
cat("One-order customers by count-based F score:", table(cust$F_count[cust$n_orders == 1]), "\n")
cat("Test profit, chosen cells:", 18 * sum(chosen$ordered) - nrow(chosen), "\n")

fml <- ordered ~ recency_days + tenure_years + orders_per_year + n_orders +
  avg_order + share_pasta + share_cookware
bt <- filter(feat, half == "build", mailed == 1)
et <- filter(feat, half == "eval", mailed == 1)
logit <- glm(fml, data = bt, family = binomial)
set.seed(11)
rf <- randomForest(update(fml, factor(.) ~ .), data = bt, ntree = 500, nodesize = 25)
auc <- function(s, y) (mean(rank(s)[y == 1]) - (sum(y) + 1) / 2) / sum(1 - y)
cat("Coefficient on recency_days:", round(coef(logit)["recency_days"], 5),
    " AUC logistic:", round(auc(predict(logit, et), et$ordered), 3),
    " random forest:", round(auc(predict(rf, et, type = "prob")[, 2], et$ordered), 3), "\n")

ba <- filter(feat, half == "build"); ev <- filter(feat, half == "eval")
m_t <- glm(fml, data = filter(ba, mailed == 1), family = binomial)
m_c <- glm(fml, data = filter(ba, mailed == 0), family = binomial)
m_int <- glm(ordered ~ (lrec + lfreq + I(lrec^2)) * mailed, data = ba, family = binomial)
up <- function(m, d) predict(m, mutate(d, mailed = 1), type = "response") -
  predict(m, mutate(d, mailed = 0), type = "response")
qini30 <- function(s) { top <- ev[order(-s)[1:900], ]
  sum(top$ordered * top$mailed) -
    sum(top$ordered * (1 - top$mailed)) * sum(top$mailed) / sum(1 - top$mailed) }
set.seed(3)
cat("Incremental orders, top 30 percent: two-model",
    round(qini30(predict(m_t, ev, type = "response") - predict(m_c, ev, type = "response")), 1),
    " interaction", round(qini30(up(m_int, ev)), 1),
    " propensity", round(qini30(predict(logit, ev)), 1),
    " random", round(qini30(runif(nrow(ev))), 1), "\n")
```

```text
One-order customers by count-based F score: 1200 385 
Test profit, chosen cells: 5424 
Coefficient on recency_days: -0.00289  AUC logistic: 0.715  random forest: 0.698 
Incremental orders, top 30 percent: two-model 36.8  interaction 42.1  propensity 4.5  random 19.2 
```

The translation runs. Wherever a method has no random step, its numbers match Python's exactly; where a method draws random numbers, they differ. Table 8.2 lines up the results.

Table 8.2. Chapter 8 results in Python and R

| Quantity | Python | R | Truth or standard |
|---|---|---|---|
| Frequency scores from order counts | Ties broken by row order: 1,200 per score | `ntile()`: the same score for every customer | Tied customers should share a score; five equal groups do not exist |
| Test profit of the chosen cells | $5,424 | $5,424 | True incremental profit about $1,043 |
| Logistic propensity model: coefficient on days since last order; area under the curve | -0.00289; 0.715 | -0.00289; 0.715 | Same model on the same customers |
| Random forest: area under the curve | 0.720 (scikit-learn, seed 11) | 0.698 (randomForest, seed 11) | Different algorithms and random draws |
| Incremental orders in the top 30 percent of the evaluation half: two-model, interaction, propensity, random ranking | 36.8, 42.1, 4.5, 6.4 | 36.8, 42.1, 4.5, 19.2 | A random ranking yields about 22 on average |
| Held-out hit rate: item-based, best sellers, random | 0.580, 0.437, 0.278 | 0.580, 0.437, 0.269 | 0.725 using true preferences |
| Six-factor factorization: rank chosen; held-out hit rate | 6; 0.576 | 6; 0.576 | 0.725 using true preferences |
| Product pairs; lift, fresh pasta to pasta sauce | 429; 3.47 | 429; 3.47 | Effect of displaying them together: 0 |
| Display test: difference in weekly sauce units (95 percent interval) | 2.2 (-20.3 to 24.8) | 2.2 (-20.3 to 24.8) | True effect: 0 |

The first row is the planted error of the scoring section seen from both sides. The chapter's Python code ranks the order counts, breaking ties by row order, before cutting them into fifths, which is what R's `ntile()` does, so the two languages give every customer the same score and make the same accident. Python code that cuts the order counts without ranking them first fails differently. The six cut points of five equal groups are 1, 1, 2, 4, 7, and 46; the first two coincide, because more than a fifth of customers ordered once, and pandas refuses with the error "Bin edges must be unique." The natural repair, `duplicates="drop"`, removes the duplicate cut point and silently returns four groups instead of five, holding 2,662, 1,249, 955, and 1,134 customers: customers with one or two orders together become group 1, and there is no group 5 at all. A cell rule written for scores of 1 to 5 would then find no customers in any cell with a frequency score of 5, and every such cell would simply disappear from the mailing. Neither language is wrong; the data cannot be split into five equal groups by order count, and code fails differently depending on how it is asked to.

The rows that match do so to every digit shown: the cell profit, the logistic coefficients and area under the curve, both uplift models and the incremental orders they rank, the item-based and factorization recommenders, the association rules, and the display test. Nothing in these methods is random once the halves of the test are fixed, and both languages read the same halves from the data. Had each language drawn its own split, every one of these numbers would differ for reasons that have nothing to do with the customers. Storing the split in the data is what turns the comparison into a check.

The hit rates agree to three decimals because both languages compute the same cosine similarities and break ties in the same way. That agreement deserves one check of its own: NumPy's default sort does not promise to keep tied scores in their original order, while R's `order()` does, so the assistant should be asked to use a stable sort, or to confirm that no ties occur among the top three. Here both sorts gave 0.580.

The pair counts have no threshold in either language, so both find all 429 pairs. A dedicated association-rule function has one, and its default can be silent. An assistant asked for association rules in Python often reaches for the mlxtend function `apriori()`, which keeps only itemsets that appear in at least half of all baskets unless told otherwise, and no product pair at Thistlewood comes close, so it returns an empty table without an error. An analyst who reads an empty table as "no products are bought together" has learned nothing about the customers and something about the software. With the minimum support set to 0.001, it finds the same rules as the chapter's code, including the lift of 287.7 for saffron and truffle salt and 3.47 for fresh pasta and pasta sauce.

The last column of the table is the reminder that matching numbers are not the end of the check. Both languages agree that the lift is 3.47, and both are equally silent about the truth that placing the products together does nothing.

The rows that differ all involve random numbers. A random forest draws customers and candidate measures at random, and scikit-learn and R's randomForest package also grow and combine the trees differently: scikit-learn averages the share of orders in each tree's leaf, while randomForest counts each tree's vote. Across ten seeds, the Python forest's area under the curve stayed between 0.719 and 0.722, and across six seeds the R forest's stayed between 0.698 and 0.705, so the gap comes from the implementations, not the seed. The forest's top 30 percent earns $633 of true incremental profit in Python and $612 in R; Table 8.1 uses the Python figure. The random benchmarks differ because the two languages draw different random numbers: one random ranking yields 6.4 incremental orders in Python and 19.2 in R, against about 22 on average, and three random recommendations hit 27.8 percent of customers in Python and 26.9 percent in R. Neither language is more correct. A random draw is one draw, and a conclusion that rests on a random method should hold across several seeds before anyone acts on it.

One Python choice would have broken even the logistic match. An assistant asked for a logistic regression in Python often uses scikit-learn's LogisticRegression(), which penalizes large coefficients unless told not to, shrinking them toward zero, while R's glm() and the chapter's Python code fit the model without a penalty. The penalty cuts the coefficient on the cookware share from -0.350 to -0.158, less than half of its unpenalized size, and barely moves the ranking: the area under the curve is 0.715 either way, and of the 1,800 customers each fit puts in the top 30 percent of the file, 1,789 are the same. For choosing whom to mail, the two fits are nearly interchangeable. For explaining what drives ordering, the penalized coefficients are wrong by a factor of more than two, and nothing in the output says a penalty was applied.
