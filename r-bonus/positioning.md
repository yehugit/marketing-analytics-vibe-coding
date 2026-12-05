# Chapter 7. Positioning and Perceptual Maps: How Do Customers See Us?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

Both maps translate into a few lines of R.

> **Prompt**
>
> Translate the standardized principal components map and the multidimensional scaling of the dissimilarity matrix into R. Report variance explained, brand scores, and how well each map's distances match the true distances.

In R, each map takes a few lines, with the standardizing and both kinds of scaling done by R's own routines:

```r
suppressPackageStartupMessages(library(dplyr))
ratings <- read.csv("data/ratings.csv")
cols9 <- c("natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun",
           "premium_feel", "good_value", "fizz")
brand_means <- ratings %>% group_by(brand) %>%
  summarise(across(all_of(cols9), mean)) %>% as.data.frame()
X <- as.matrix(brand_means[, cols9]); rownames(X) <- brand_means$brand
pca <- prcomp(X, scale. = TRUE)      # standardizes with the n - 1 standard deviation
truth <- read.csv("data/true_positions.csv")
m <- merge(data.frame(brand = rownames(X), pca$x[, 1:2]), truth, by = "brand")
round(summary(pca)$importance[2, 1:2], 3)
round(pca$x[c("Halcyra", "Fennoway"), 1:2], 3)
round(cor(m$PC2, m$premium), 3)      # second component vs true premium
```

```text
  PC1   PC2 
0.665 0.295 
            PC1    PC2
Halcyra  -3.558 -1.094
Fennoway -2.811  2.171
[1] 0.916
```

```r
dissim <- read.csv("data/dissimilarity.csv")
brands <- c("Larkspring", "Tidewick", "Fennoway", "Halcyra",
            "Marrowbay", "Coralith", "Silvane", "Quenby")
D  <- aggregate(dissimilarity ~ brand_a + brand_b, data = dissim, FUN = mean)
Dm <- matrix(0, 8, 8, dimnames = list(brands, brands))
Dm[cbind(D$brand_a, D$brand_b)] <- D$dissimilarity    # above the diagonal
Dm[cbind(D$brand_b, D$brand_a)] <- D$dissimilarity    # and below it
cmd <- cmdscale(as.dist(Dm), k = 2, eig = TRUE)
iso <- MASS::isoMDS(as.dist(Dm), k = 2, trace = FALSE)
true_d <- dist(truth[match(brands, truth$brand), c("wholesome", "premium")])
round(c(fit = cmd$GOF[1], stress = iso$stress,
        classical = cor(dist(cmd$points), true_d),
        nonmetric = cor(dist(iso$points), true_d)), 3)
round(cmd$points[c("Larkspring", "Halcyra"), ], 2)
```

```text
      fit    stress classical nonmetric 
    0.868     0.004     0.998     0.999 
            [,1]  [,2]
Larkspring  3.29 -1.15
Halcyra    -4.12  1.19
```

Table 7.2 compares the results with Python's and with the truth. It adds rows for two shortcuts an assistant often takes in Python: the library's own standardizer, and its iterative scaling started from one random configuration. The code below runs both shortcuts and prints the table's Python column:

```python
from sklearn.preprocessing import StandardScaler

lib = pd.DataFrame(PCA().fit_transform(StandardScaler().fit_transform(brand_means)),
                   index=brand_means.index)                             # library's standardizer
print("Halcyra on component 1, library's standardizer:", round(lib.loc["Halcyra", 0], 3))
print("Component 2 vs true premium:", round(m.PC2.corr(m.premium), 3))
dcor = lambda P: round(np.corrcoef(pdist(P), true_pairs)[0, 1], 3)    # map distances vs truth
print("Classical scaling:", dcor(cmd))
for seed in [0, 1]:
    mds = MDS(n_components=2, metric="precomputed", random_state=seed, n_init=1, init="random")
    coords = mds.fit_transform(Dm.values)
    print(f"Metric scaling, one random start (seed {seed}):", dcor(coords))
nmds = MDS(n_components=2, metric_mds=False, metric="precomputed", random_state=0, n_init=1, init="random")
print("Nonmetric scaling, one random start (seed 0):", dcor(nmds.fit_transform(Dm.values)))
print("Nonmetric scaling, classical start:", dcor(iso.embedding_))
```

```text
Halcyra on component 1, library's standardizer: -3.803
Component 2 vs true premium: -0.916
Classical scaling: 0.998
Metric scaling, one random start (seed 0): 0.847
Metric scaling, one random start (seed 1): 0.997
Nonmetric scaling, one random start (seed 0): 0.792
Nonmetric scaling, classical start: 0.999
```

**Table ****7****.2.** Perceptual maps in Python and R (Python version: scikit-learn 1.9.1)

| Quantity | Python | R | Truth |
|---|---|---|---|
| Variance explained, components 1 and 2 | 0.665, 0.295 | 0.665, 0.295 | two dimensions |
| Halcyra's score on component 1 | -3.558 | -3.558 | -1.2 (wholesome) |
| Halcyra's score on component 1, library's standardizer | -3.803 |  |  |
| Fennoway's score on component 2 | -2.171 | 2.171 | 1.0 (premium) |
| Correlation of component 2 with true premium | -0.916 | 0.916 |  |
| Classical scaling: distance correlation with truth | 0.998 | 0.998 | 1 |
| Metric scaling, one random start (seed 0) | 0.847 |  | 1 |
| Metric scaling, one random start (seed 1) | 0.997 |  | 1 |
| Nonmetric scaling, one random start (seed 0) | 0.792 |  | 1 |
| Nonmetric scaling, classical start | 0.999 | 0.999 | 1 |

Three differences appear, and none is a bug.

The first is scale, and it appears only with the library's own standardizer, which divides by n where the chapter's code and R divide by n - 1. It is the n versus n - 1 difference in the standard deviation that Chapter 6 found harmless with 2,000 customers; with eight brands it is no longer small. With eight brands the ratio is the square root of 8/7, or 1.069, so every score from the library's standardizer is 6.9 percent larger than the chapter's and R's: Halcyra's -3.803 is -3.558 times 1.069. Loadings and variance explained are identical, and so is the shape of the map. Only the units differ, and the units of a map carry no meaning.

The second is sign. R's second component points the other way from Python's, so Fennoway, a premium brand, scores 2.171 in R and -2.171 in Python, and the component correlates 0.916 with the true premium dimension in R against -0.916 in Python. R's classical scaling likewise flips the first dimension: Larkspring sits at 3.29 in R and -3.29 in Python. As the section on maps from attribute ratings showed, the sign of a component is arbitrary, and the two libraries resolve the arbitrariness differently. A report that described the Python map's second axis as "low scores are premium" would be right; one that compared the R and Python scores of a brand directly would be wrong.

The third difference matters. The chapter's code computes the classical solution directly and starts the nonmetric search from it, as R's cmdscale() and isoMDS() do. The shortcut, scikit-learn's MDS class with its default start, instead searches iteratively from a single random configuration in version 1.9.1. From one unlucky start, the search can stop at a poor solution: with seed 0, the metric map's distances correlate only 0.847 with the truth, and the nonmetric map's only 0.792. With a different seed the metric map is fine. The library warns that the default starting point will change to the classical solution in a later version, which is one more reason to state such settings in the code rather than rely on defaults. Starting from the classical solution, or trying ten random starts and keeping the best, restores correlations of 0.997 to 0.999.

Note also that the stress values the two libraries report, 0.26 percent in Python and 0.004 percent in R, are computed differently and cannot be compared across languages. The check that works in both is the one this chapter has used throughout: compare the map's distances with something known, here the true distances, and in real data a second map built a different way.

The review-text map translates just as directly, because the chapter's Python code computed every weight itself.

> **Prompt**
>
> Translate the review-text map into R, and compare its brand distances with the Python version and with the true distances.

```r
reviews <- read.csv("data/reviews.csv")
tok   <- strsplit(reviews$text, " ")
vocab <- sort(unique(unlist(tok)))
DTM   <- t(sapply(tok, function(w) table(factor(w, vocab))))   # reviews x words
idf   <- log(nrow(DTM) / colSums(DTM > 0))
TF    <- sweep(DTM, 2, idf, "*")
TF    <- TF / sqrt(rowSums(TF^2))                              # each review has length 1
brand_map <- function(A) {                                     # LSA, then average by brand
  s <- svd(A, nu = 2)
  M <- aggregate(s$u %*% diag(s$d[1:2]), list(brand = reviews$brand), mean)
  as.matrix(M[match(brands, M$brand), -1])
}
round(c(raw = cor(dist(brand_map(DTM)), true_d),
        tfidf = cor(dist(brand_map(scale(TF, scale = FALSE))), true_d)), 3)
```

```text
  raw tfidf 
0.285 0.882 
```

R reproduces the Python distances exactly (Table 7.3). The trap lies in a Python shortcut. Asked for a review map in Python without the chapter's step-by-step instructions, an assistant will usually reach for scikit-learn's standard recipe for latent semantic analysis: TfidfVectorizer to weight the words, then TruncatedSVD to compress them. Both run without complaint. Its core lines are the first three below; the rest prints the Python column of Table 7.3:

```python
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

A = TfidfVectorizer().fit_transform(reviews.text)
scores = TruncatedSVD(n_components=2, random_state=0).fit_transform(A)
brand_map = pd.DataFrame(scores).groupby(reviews.brand.values).mean()
pcs = PCA(n_components=2).fit_transform(A.toarray())               # centered instead
pc_map = pd.DataFrame(pcs).groupby(reviews.brand.values).mean()
print("TfidfVectorizer defaults, then TruncatedSVD:", dcor(brand_map.loc[brands]))
print("TfidfVectorizer defaults, then principal components:", dcor(pc_map.loc[brands]))
```

```text
TfidfVectorizer defaults, then TruncatedSVD: 0.678
TfidfVectorizer defaults, then principal components: 0.889
```

**Table 7.3.** The review-text map in Python and R (distance correlation with the true map)

| Pipeline | Python | R | Truth |
|---|---|---|---|
| Raw counts, no centering | 0.285 | 0.285 | 1 |
| tf-idf as log(N/df), normalized, centered | 0.882 | 0.882 | 1 |
| TfidfVectorizer defaults, then TruncatedSVD | 0.678 |  | 1 |
| TfidfVectorizer defaults, then principal components | 0.889 |  | 1 |

Two defaults explain the gap. The first is the weighting. TfidfVectorizer adds 1 to every word's inverse document frequency, and by default it also smooths the counts, so a word that appears in every review keeps a weight of 1 rather than 0. In Fernhollow's reviews the generic words get weights of about 1.4 with the library's defaults against 0.4 in the chapter's code, while descriptive words get about 2.1 to 2.8 against 1.1 to 1.9; the generic words keep far more influence. The second is centering. TruncatedSVD, unlike principal components, does not subtract the average review, so its first dimension describes what all reviews have in common rather than how they differ.

The two defaults together cut the agreement with the truth to 0.678. Centering alone repairs most of it: with principal components in place of TruncatedSVD, the Python map reaches 0.889 despite the different weights, and with the chapter's weighting it reproduces the chapter's 0.882 exactly. As with the scaling of the survey map, no library is wrong. Each documents its choices; the analyst has to know which choices the question needs.

### Factor Analysis in R

R's built-in factanal() fits the same model by the same method, maximum likelihood.

> **Prompt**
>
> Translate the centered factor analysis into R. Center each respondent's ratings on that respondent's average, report how much variation each successive factor could account for, fit two factors rotated so that each rating loads mainly on one, and compare the brand averages of the factor scores with the true positions.

```r
ratings <- read.csv("data/ratings.csv")
cols8 <- c("natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun",
           "premium_feel", "good_value")

person_mean <- ave(rowMeans(ratings[cols8]), ratings$respondent_id)   # each person's average rating
centered <- ratings[cols8] - person_mean
print(round(eigen(cor(centered))$values, 2))           # variation each factor could account for
fa <- factanal(centered, factors = 2, rotation = "varimax", scores = "regression")
print(fa$loadings, cutoff = 0, digits = 2)
print(round(fa$uniquenesses, 2))

truth <- read.csv("data/true_positions.csv")
pos <- aggregate(fa$scores, by = list(brand = ratings$brand), FUN = mean)
pos <- pos[match(truth$brand, pos$brand), ]
cat(sprintf("Factor 1 vs true wholesome: %.3f   Factor 2 vs true premium: %.3f\n",
            cor(pos$Factor1, truth$wholesome), cor(pos$Factor2, truth$premium)))
cat(sprintf("Map distances vs true distances: %.3f\n",
            cor(dist(pos[, c("Factor1", "Factor2")]), dist(truth[, c("wholesome", "premium")]))))
```

```text
[1] 3.12 1.48 0.70 0.61 0.56 0.53 0.51 0.50

Loadings:
             Factor1 Factor2
natural       0.68    0.18  
low_sugar     0.70    0.08  
healthy       0.68    0.13  
sweet        -0.68   -0.05  
bold_flavor  -0.57    0.20  
fun          -0.51   -0.18  
premium_feel  0.10    0.67  
good_value   -0.05   -0.65  

               Factor1 Factor2
SS loadings       2.48    1.00
Proportion Var    0.31    0.12
Cumulative Var    0.31    0.43
     natural    low_sugar      healthy        sweet  bold_flavor          fun 
        0.51         0.50         0.53         0.53         0.63         0.70 
premium_feel   good_value 
        0.55         0.57 
Factor 1 vs true wholesome: 1.000   Factor 2 vs true premium: 0.999
Map distances vs true distances: 0.990
```

R reproduces the Python results: the same amounts (3.12, 1.48, and 0.70), the same uniquenesses, loadings within 0.01, and a map whose distances correlate 0.990 with the truth. The only real difference is the sign of the first factor. R puts wholesome at the positive end and Python puts indulgent there; as with the principal components maps, the sign carries no meaning.

### Best-Worst Scaling in R

Base R has no ready-made best-worst model, but its general optimizer fits the same likelihood written out by hand.

> **Prompt**
>
> Translate the best-worst logit into R: write the likelihood for the most and least important picks, maximize it for all respondents and for each motive group, and report the shares of preference and each group's correlation with the true scores.

```r
md <- read.csv("data/maxdiff.csv")
seg <- read.csv("data/preferences.csv")
seg <- seg[!duplicated(seg$respondent_id), c("respondent_id", "segment")]
md <- merge(md, seg, by = "respondent_id")
md <- md[order(md$respondent_id, md$task), ]

items <- sort(unique(md$item))
ref <- "easy_to_find"                               # score fixed at 0
free <- setdiff(items, ref)

bw_logit <- function(d) {
  code <- matrix(match(d$item, c(free, ref)), ncol = 4, byrow = TRUE)   # one row per task
  best <- matrix(d$best == 1, ncol = 4, byrow = TRUE)
  worst <- matrix(d$worst == 1, ncol = 4, byrow = TRUE)
  negll <- function(beta) {
    u <- matrix(c(beta, 0)[code], ncol = 4)
    ll_best <- u[best] - log(rowSums(exp(u)))                    # best among all four
    e_rest <- exp(-u); e_rest[best] <- 0                         # worst among the other three
    ll_worst <- -u[worst] - log(rowSums(e_rest))
    -(sum(ll_best) + sum(ll_worst))
  }
  fit <- optim(rep(0, length(free)), negll, method = "BFGS")
  b <- setNames(c(fit$par, 0), c(free, ref))
  list(score = b, share = 100 * exp(b) / sum(exp(b)))
}

res <- lapply(c(all = "all", health = "health", taste = "taste"), function(s)
  bw_logit(if (s == "all") md else md[md$segment == s, ]))
shares <- sapply(res, function(r) r$share)
print(round(shares[order(-shares[, "all"]), ], 1))
truth <- read.csv("data/maxdiff_truth.csv")
for (s in c("health", "taste"))
  cat(sprintf("%s: correlation of estimated scores with true scores %.3f\n", s,
              cor(res[[s]]$score[truth$item], truth[[s]])))
```

```text
               all health taste
natural       15.0   28.6   4.8
bold_flavor   12.3    3.3  31.2
low_price     12.2    8.2   9.9
strong_fizz   11.3    4.4  17.4
low_sugar     11.0   29.1   2.4
premium_brand  9.1    5.3   8.0
many_flavors   8.3    2.6  15.2
recyclable     8.1    5.8   5.1
vitamins       6.5    8.4   2.3
easy_to_find   6.1    4.2   3.7
health: correlation of estimated scores with true scores 0.994
taste: correlation of estimated scores with true scores 0.999
```

R's shares match Python's to within 0.1 of a percentage point, and the correlations with the truth are the same. The small gaps come from where each optimizer decides it is close enough to stop.
