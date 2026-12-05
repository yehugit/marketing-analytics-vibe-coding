# 01_decision_rules.R
# Applies compensatory and noncompensatory decision rules to five cold brew
# products on one shelf. Run from inside the choice folder.

shelf <- data.frame(
  product  = c("A", "B", "C", "D", "E"),
  taste    = c(8, 9, 6, 7, 9),        # taste rating, 1 to 10
  price    = c(3.29, 3.99, 2.49, 2.99, 3.49),
  sugar_g  = c(6, 14, 4, 9, 11),
  caffeine = c(150, 200, 120, 180, 210)
)
print(shelf, row.names = FALSE)

# Compensatory: weighted sum; a lower price and less sugar are better
score <- 1.0 * shelf$taste - 2.0 * shelf$price - 0.15 * shelf$sugar_g +
  0.01 * shelf$caffeine
cat("\nCompensatory scores:", round(score, 2), " choice:", shelf$product[which.max(score)], "\n")

# Conjunctive: every attribute must pass a cutoff
ok <- shelf$taste >= 7 & shelf$price <= 3.50 & shelf$sugar_g <= 10
cat("Conjunctive acceptable set:", shelf$product[ok], "\n")

# Lexicographic: best on taste; ties broken by lower price
lex <- shelf[order(-shelf$taste, shelf$price), ]
cat("Lexicographic choice:", lex$product[1], "\n")

# Elimination by aspects: aspects are drawn with probability proportional to
# their weight; products lacking the drawn aspect are eliminated until one
# remains. Probabilities estimated by simulation.
aspects <- list(
  tasty     = shelf$taste >= 8,
  cheap     = shelf$price <= 3.00,
  low_sugar = shelf$sugar_g <= 8,
  strong    = shelf$caffeine >= 180
)
w <- c(tasty = 0.4, cheap = 0.3, low_sugar = 0.2, strong = 0.1)
eba_once <- function() {
  alive <- rep(TRUE, nrow(shelf))
  left <- names(w)
  while (sum(alive) > 1 && length(left) > 0) {
    a <- sample(left, 1, prob = w[left])
    left <- setdiff(left, a)
    keep <- alive & aspects[[a]]
    if (any(keep)) alive <- keep
  }
  idx <- which(alive)
  idx[sample.int(length(idx), 1)]   # sample(k, 1) on one survivor would draw from 1:k
}
set.seed(3101)
eba <- table(factor(replicate(20000, eba_once()), levels = 1:5, labels = shelf$product))
cat("Elimination by aspects, choice probabilities:\n")
print(round(prop.table(eba), 3))
