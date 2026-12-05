# Chapter 7: the "Same Analysis in R" section (R translation of the Python main code).
# Run from the chapter folder (positioning): Rscript translation_ch07.R
# The code between "# >>> doc block" and "# <<<" lines is printed in the chapter;
# the rest checks the numbers in Tables 7.2 and 7.3. Plain ASCII only.
options(width = 100)

cat("######## R1: principal components ########\n")
# >>> doc block R1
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
# <<<
raw <- prcomp(X)
cat("(check) unscaled PC1 loading on fizz:", round(raw$rotation["fizz", 1], 2),
    "; PC1 vs fizz:", round(cor(raw$x[, 1], X[, "fizz"]), 3), "\n")
p8 <- prcomp(X[, cols9[-9]], scale. = TRUE)
cat("(check) without fizz, PC1 loading on natural:", round(p8$rotation["natural", 1], 2),
    "; with fizz:", round(pca$rotation["natural", 1], 2), "\n")
m8 <- merge(data.frame(brand = rownames(X), p8$x[, 1:2]), truth, by = "brand")
cat("(check) without fizz, PC1 vs wholesome:", round(cor(m8$PC1, m8$wholesome), 3),
    "; PC2 vs premium:", round(cor(m8$PC2, m8$premium), 3), "\n")

cat("######## R2: multidimensional scaling ########\n")
# >>> doc block R2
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
# <<<

cat("######## R3: text map ########\n")
# >>> doc block R3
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
# <<<

cat("######## Exercise 9 check: ideal points from R's coordinates ########\n")
prefs <- read.csv("data/preferences.csv")
pm <- prefs %>% group_by(segment, brand) %>% summarise(pref = mean(preference), .groups = "drop")
for (seg in c("health", "taste")) {
  d <- merge(data.frame(brand = rownames(X), pca$x[, 1:2]), pm[pm$segment == seg, ], by = "brand")
  f <- lm(pref ~ PC1 + PC2 + I(PC1^2 + PC2^2), data = d)
  cat(seg, "ideal (R coordinates):", round(-coef(f)[2:3] / (2 * coef(f)[4]), 2), "\n")
}
