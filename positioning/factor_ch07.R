# Chapter 7: factor analysis of individual ratings in R (Same Analysis in R).
# Run from the chapter folder (positioning): Rscript factor_ch07.R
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
