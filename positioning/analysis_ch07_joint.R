# Chapter 7: reading a joint map of brands and attributes (biplot).
# Uses the standardized map of the chapter (analysis_ch05.R). Plain ASCII only.
suppressPackageStartupMessages(library(dplyr))
options(width = 100)
ratings <- read.csv("data/ratings.csv")
truth   <- read.csv("data/true_positions.csv")
cols9 <- c("natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun",
           "premium_feel", "good_value", "fizz")
X <- ratings %>% group_by(brand) %>% summarise(across(all_of(cols9), mean)) %>% as.data.frame()
rownames(X) <- X$brand; X <- as.matrix(X[, cols9])
pca <- prcomp(X, scale. = TRUE)
S <- pca$x[, 1:2]                 # brand points
A <- pca$rotation[, 1:2]          # attribute directions
arrow_len <- 3                    # the figure draws arrows at 3 times the loadings

joint <- function(attr) {
  a <- A[attr, ]
  proj <- as.numeric(S %*% a) / sqrt(sum(a^2))        # projection onto the arrow's line
  tipd <- sqrt(rowSums((S - matrix(arrow_len * a, nrow(S), 2, byrow = TRUE))^2))
  data.frame(brand = rownames(S), actual_mean = round(X[, attr], 2),
             projection = round(proj, 2), distance_to_tip = round(tipd, 2),
             rank_actual = rank(-X[, attr]), rank_projection = rank(-proj),
             rank_tip = rank(tipd))
}
for (at in c("premium_feel", "natural")) {
  j <- joint(at)
  cat("\n=== Attribute:", at, "===\n")
  print(j[order(j$rank_actual), ], row.names = FALSE)
  cat("Rank correlation with actual means: projection",
      round(cor(j$rank_actual, j$rank_projection), 3),
      "; distance to arrow tip", round(cor(j$rank_actual, j$rank_tip), 3), "\n")
}
# How well does the two-dimensional map represent each attribute?
fit <- rowSums(A^2 * matrix(pca$sdev[1:2]^2, nrow(A), 2, byrow = TRUE))
cat("\nShare of each attribute's variance across brands shown by the map:\n")
print(round(fit, 3))
cat("\nAngle between natural and sweet arrows (degrees):",
    round(acos(sum(A["natural", ] * A["sweet", ]) /
               sqrt(sum(A["natural", ]^2) * sum(A["sweet", ]^2))) * 180 / pi, 1), "\n")
cat("Correlation of natural and sweet brand means:", round(cor(X[, "natural"], X[, "sweet"]), 3), "\n")
