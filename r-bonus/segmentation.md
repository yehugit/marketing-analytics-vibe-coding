# Chapter 6. Segmentation: Who Are Our Customers?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The final segmentation, k-means with four clusters on the log-transformed and scaled fields, is short enough to translate in full. R's built-in functions provide both steps.

> **Prompt**
>
> Translate this Python segmentation into R: take the log of annual_spend, scale the six fields, run k-means with four clusters and 25 starts, and report the cluster sizes, the within-cluster sum of squares, and the adjusted Rand index against ferncastle_true_segments.csv.

```r
suppressPackageStartupMessages(library(mclust))
customers <- read.csv("data/ferncastle_customers.csv")
truth <- read.csv("data/ferncastle_true_segments.csv")
X <- customers[, c("annual_spend", "orders", "share_footwear",
                   "share_camping", "share_holiday", "age")]
X$annual_spend <- log(X$annual_spend)
Z <- scale(X)
set.seed(42)
km <- kmeans(Z, centers = 4, nstart = 25)
table(cluster = km$cluster)
cat("Within-cluster sum of squares:", round(km$tot.withinss, 1), "\n")
cat("ARI vs truth:", round(adjustedRandIndex(km$cluster, truth$true_segment), 3), "\n")
```

```text
cluster
  1   2   3   4 
461 570 542 427 
Within-cluster sum of squares: 3821.6 
ARI vs truth: 0.818 
```

The other rows of Table 6.2 come from twenty single-start runs with different seeds. In Python, with each of the two rules for placing the starting centers:

```python
rows = []
for s in range(20):                     # one start per run, 20 seeds, two rules for the start
    for init in ["k-means++", "random"]:
        f = KMeans(n_clusters=4, init=init, n_init=1, random_state=s).fit(Z)
        rows.append({"init": init, "within_ss": round(f.inertia_),
                     "ari": round(adjusted_rand_score(truth["true_segment"], f.labels_), 3)})
runs = pd.DataFrame(rows)
runs["at_best"] = runs["within_ss"] == runs["within_ss"].min()
print(runs.groupby(["init", "at_best"]).agg(
    runs=("ari", "size"), within_min=("within_ss", "min"), within_max=("within_ss", "max"),
    ari_min=("ari", "min"), ari_max=("ari", "max")))
```

Running it prints:

```text
                   runs  within_min  within_max  ari_min  ari_max
init      at_best                                                
k-means++ True       20        3824        3824    0.807    0.819
random    False       7        4337        4398    0.625    0.661
          True       13        3824        3824    0.808    0.819
```

In R, with its default single random start:

```r
runs <- t(sapply(1:20, function(s) {    # default single random start, seeds 1 to 20
  set.seed(s); f <- kmeans(Z, centers = 4)
  c(within_ss = round(f$tot.withinss), ari = round(adjustedRandIndex(f$cluster, truth$true_segment), 3))
}))
best <- runs[, "within_ss"] == min(runs[, "within_ss"])
cat("Runs at the best sum of squares:", sum(best), "  within_ss", range(runs[best, "within_ss"]),
    "  ARI", range(runs[best, "ari"]), "\n")
cat("Other runs:", sum(!best), "  within_ss", range(runs[!best, "within_ss"]),
    "  ARI", range(runs[!best, "ari"]), "\n")
```

It prints:

```text
Runs at the best sum of squares: 7   within_ss 3822 3822   ARI 0.811 0.818 
Other runs: 13   within_ss 4332 4394   ARI 0.624 0.654 
```

The translation runs on the first try. Table 6.2 compares it with Python and with the truth.

| Version | Starting points | Within-cluster sum of squares | Adjusted Rand index with true segments |
|---|---|---|---|
| True segments |  |  | 1.000 |
| Python KMeans(), n_init = 25 | 25, spread out (k-means++) | 3,824 | 0.818 |
| Python KMeans(), defaults, 20 seeds | 1, spread out | 3,824 in all 20 | 0.807 to 0.819 |
| Python KMeans(), random starting customers, 20 seeds | 1 random | 3,824 in 13; 4,337 to 4,398 in 7 | 0.808 to 0.819 in 13; 0.625 to 0.661 in 7 |
| R kmeans(), nstart = 25 | 25 random | 3,822 | 0.818 |
| R kmeans(), default single start, 20 seeds | 1 random | 3,822 in 7; 4,332 to 4,394 in 13 | 0.811 to 0.818 in 7; 0.624 to 0.654 in 13 |

Table 6.2. The same segmentation in Python and R, compared with the true segments.

Three differences need explaining, and only one of them matters.

The first looks alarming. When the R cluster numbers are compared with the Python cluster numbers customer by customer, only 49.8 percent match, even after adding 1 to each Python number. Yet the adjusted Rand index between the two groupings is 1.0, perfect agreement. Cluster numbers are arbitrary labels: the method numbers clusters in whatever order it finds them, and Python counts from 0 while R counts from 1. The cross-tabulation shows that every R cluster corresponds to exactly one Python cluster:

> **Prompt**
>
> Read the Python clusters saved in py_kmeans_labels.csv. Report the share of customers with the same cluster number in both languages (adding 1 to the Python number) and the adjusted Rand index between the two clusterings, then cross-tabulate the R clusters (rows) against the Python clusters (columns).

```r
py <- read.csv("data/py_kmeans_labels.csv")
cat("Same cluster number (Python number + 1):",
    round(mean(km$cluster == py$py_cluster + 1), 3), "\n")
cat("ARI between R and Python clusters:", adjustedRandIndex(km$cluster, py$py_cluster), "\n")
table(r_cluster = km$cluster, py_cluster = py$py_cluster)
```

```text
Same cluster number (Python number + 1): 0.498 
ARI between R and Python clusters: 1 
         py_cluster
r_cluster   0   1   2   3
        1   0   0 461   0
        2   0 570   0   0
        3 542   0   0   0
        4   0   0   0 427
```

Any comparison of two clusterings, across languages, across runs, or across months of data, must match clusters by their members or profiles, never by their numbers. An assistant asked whether the R and Python results "agree" may compare the numbers directly and report a 50 percent disagreement that does not exist.

The second difference is cosmetic. The within-cluster sum of squares is 3,824 in Python and 3,822 in R. StandardScaler divides by the number of customers, n, when it computes the standard deviation, while R's scale() divides by n - 1. Every scaled value is therefore larger in Python by the same factor, about 1.00025, and the sum of squares by about 1.0005. Multiplying every field by the same constant changes no customer's nearest center, so the clusters are identical.

The third difference matters. With default settings, scikit-learn chooses its starting centers by k-means++, a rule that spreads them apart, and in all 20 seeds it reached the best solution. R's default is one start at randomly chosen customers, which failed in 13 of 20 seeds. Neither default is wrong, but they are different, and code that relies on a default inherits its behavior. Specifying the number of starts in both languages, nstart in R and n_init in Python, removes the dependence. The small spread within the good runs, 0.807 to 0.819 in Python and 0.811 to 0.818 in R, comes from a handful of customers on the border between two clusters, whose assignment depends on the random seed.

> **Prompt**
>
> Translate the mixture model into R. On the same scaled fields, fit Gaussian mixtures for 1 to 8 segments and report the BIC for each number of segments, the model chosen, and its agreement with the true segments. Then refit allowing only full covariance matrices, as the Python code did.

The mixture model translates with R's mclust package, and the translation shows three gaps of its own.

```r
fit <- Mclust(Z, G = 1:8, verbose = FALSE)
cat("Best BIC for each number of segments (higher is better):\n")
print(round(apply(fit$BIC, 1, max, na.rm = TRUE), 1))
cat("Chosen: G =", fit$G, " covariance model", fit$modelName, " ARI vs truth:",
    round(adjustedRandIndex(fit$classification, truth$true_segment), 3), "\n")
full <- Mclust(Z, G = 1:8, modelNames = "VVV", verbose = FALSE)
cat("Full covariance only:\n")
print(round(full$BIC[, "VVV"], 1))
cat("Chosen: G =", full$G, "\n")
```

```text
Best BIC for each number of segments (higher is better):
       1        2        3        4        5        6        7        8 
-28143.8 -24057.5 -22167.0 -22067.6 -22144.0 -22112.9 -22066.6 -21993.6 
Chosen: G = 8  covariance model VVE  ARI vs truth: 0.649 
Full covariance only:
       1        2        3        4        5        6        7        8 
-28143.8 -24057.5 -22167.0 -22075.3 -22191.0 -22353.1       NA       NA 
Chosen: G = 4 
```

The four-segment fits behind the last column of Table 6.3:

```r
four <- Mclust(Z, G = 4, verbose = FALSE)
four_full <- Mclust(Z, G = 4, modelNames = "VVV", verbose = FALSE)
cat("Four segments, ARI vs truth: defaults", round(adjustedRandIndex(four$classification, truth$true_segment), 3),
    "  full covariance", round(adjustedRandIndex(four_full$classification, truth$true_segment), 3), "\n")
```

It prints:

```text
Four segments, ARI vs truth: defaults 0.904   full covariance 0.899 
```

Table 6.3. Gaussian mixtures in Python and R on the same scaled fields, compared with the true segments.

| Version | Covariance structures tried | Segments chosen by BIC | Four segments: adjusted Rand index with true segments |
|---|---|---|---|
| True segments |  | 4 | 1.000 |
| Python GaussianMixture(), full covariance, one start, seed 0 | 1 | 8 (smallest BIC; one component collapsed) | 0.882 |
| Python, same fit, largest BIC taken as best | 1 | 1 |  |
| R Mclust(), defaults | 14 | 8 | 0.904 |
| R Mclust(), full covariance only | 1 | 4 | 0.899 |

The first gap is a sign. mclust reports BIC so that higher is better; scikit-learn reports it so that lower is better. The numbers are nearly the same size with opposite signs (they differ by a few units because the two languages scale the fields slightly differently), and an analyst or assistant who carries the rule "pick the largest BIC" from R to Python chooses a single segment. The second gap is the search. mclust compares 14 covariance structures and chose eight segments with a structure scikit-learn does not offer (VVE: segments that differ in volume and shape but share one orientation); its eight split each true segment in two. Restricted to the full covariance structure that the Python code used, mclust chooses four segments.

The third gap is the most instructive. Both languages chose eight segments, for different reasons. mclust's eight split each true segment into two well-behaved pieces. scikit-learn's eight include the component that collapsed onto 291 customers who all placed exactly one order, the solution described in the What Went Wrong box: with no variation in orders inside it, its spread on that field shrinks toward zero and the likelihood grows without limit. scikit-learn's tiny default regularization allows the collapse; mclust declines to report such solutions, which is why its full-covariance fits with seven or eight segments show no BIC at all. A higher likelihood here is a symptom, not a better model. The check that catches it is the one that catches most mixture problems: look at each component's size and spread before reading its profile.

The mixture regression is where the two languages differ most in what they offer. Python has no standard library for it, so the chapter's EM code was written out; R has one.

> **Prompt** Translate the mixture regression into R with a package for finite mixtures of regressions. Keep each customer's mailings in one segment, fit one to four segments with five starts each, and include low income, children, and age as variables that predict membership inside the same model. Report the Bayesian information criterion, the three-segment estimates and sizes, the cross-tabulation against the true segments, and the membership coefficients.

```r
library(flexmix)
set.seed(1)
test <- read.csv("data/ferncastle_discount_test.csv")
cust <- read.csv("data/ferncastle_customers.csv")
test <- merge(test, cust[, c("customer_id", "income_band", "has_kids", "age")], by = "customer_id")
test$age_10yr <- (test$age - 40) / 10
test$low_income <- test$income_band == "Low"
# "| customer_id" keeps each customer's 12 mailings in one segment;
# the concomitant model lets what is on file predict membership
fits <- stepFlexmix(spend ~ discount_pct | customer_id, data = test, k = 1:4, nrep = 5,
                    concomitant = FLXPmultinom(~ low_income + has_kids + age_10yr), verbose = FALSE)
print(round(BIC(fits)))
best <- getModel(fits, "3")
print(round(parameters(best), 2))
print(round(prior(best), 2))
truth <- read.csv("data/ferncastle_response_truth.csv")
seg <- tapply(clusters(best), test$customer_id, function(x) x[1])
print(table(truth$response_segment[match(names(seg), truth$customer_id)], seg))
print(round(parameters(best, which = "concomitant"), 2))
```

```text
     1      2      3      4 
226971 212154 202315 202385 
                  Comp.1 Comp.2 Comp.3
coef.(Intercept)   34.92  30.23  90.28
coef.discount_pct   0.39   1.99   0.18
sigma              12.18  15.00  20.02
[1] 0.32 0.41 0.27
                  seg
                     1   2   3
  Deal seeker        3 809   0
  Full-price loyal   0   0 547
  Occasional       638   3   0
               1     2     3
(Intercept)    0 -1.38  0.16
low_incomeTRUE 0  2.07 -1.61
has_kidsYes    0  0.79 -0.24
age_10yr       0 -0.13  0.46
```

The segment estimates agree with Python's to within 0.01, and the cross-tabulation differs by one customer. Two differences need explaining. First, R's package estimates the membership model inside the mixture in one step, while the Python code estimated the segments first and the membership model afterward. With memberships this certain the two routes agree; with fuzzy memberships the one-step version is usually more accurate. Second, the Bayesian information criterion is lower in R, 202,315 against 203,096 for three segments, because R's likelihood includes the membership model. Criteria from two programs can be compared only when the programs fit the same model. The membership coefficients also look different, because R compares each segment with the first, the occasional buyers, while Python compared deal seekers with everyone else. Against occasional buyers, R's estimates for deal seekers, 2.07 for low income, 0.79 for children, and -0.13 per decade of age, are close to the simulation's true 2.2, 0.8, and -0.2.
