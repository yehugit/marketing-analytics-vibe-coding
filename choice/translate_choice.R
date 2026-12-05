# translate_choice.R
# R translation of the chapter's main Python analysis, as printed in "Same Analysis in R".
# Run from inside the choice folder:  Rscript translate_choice.R
suppressPackageStartupMessages(library(MASS))
brands <- c("Tallow Creek", "Northmoor", "Pinebarrow", "Saltcrest")
shelf <- data.frame(product = c("A", "B", "C", "D", "E"), taste = c(8, 9, 6, 7, 9),
                    price = c(3.29, 3.99, 2.49, 2.99, 3.49), sugar_g = c(6, 14, 4, 9, 11),
                    caffeine = c(150, 200, 120, 180, 210))
aspects <- list(tasty = shelf$taste >= 8, cheap = shelf$price <= 3.00,
                low_sugar = shelf$sugar_g <= 8, strong = shelf$caffeine >= 180)
w <- c(tasty = 0.4, cheap = 0.3, low_sugar = 0.2, strong = 0.1)
pick <- function(alive) {
  idx <- which(alive)
  idx[sample.int(length(idx), 1)]   # not sample(which(alive), 1)
}
pick_naive <- function(alive) sample(which(alive), 1)
eba_share_A <- function(pick_fun) {   # 20,000 shoppers; share choosing product A
  set.seed(3101)
  picks <- replicate(20000, {
    alive <- rep(TRUE, nrow(shelf)); left <- names(w)
    while (sum(alive) > 1 && length(left) > 0) {
      a <- sample(left, 1, prob = w[left]); left <- setdiff(left, a)
      keep <- alive & aspects[[a]]
      if (any(keep)) alive <- keep
    }
    pick_fun(alive)
  })
  mean(picks == 1)
}

pu <- read.csv("data/purchases.csv"); prices <- read.csv("data/prices.csv")
hh <- read.csv("data/households.csv")
pu <- pu[order(pu$household_id, pu$week), ]
pu$last_brand <- ave(pu$brand, pu$household_id, FUN = function(b) c(NA, head(b, -1)))
build <- function(pu) {   # year-2 occasions: brand matrices and page-view choice sets
  y2 <- pu[pu$week > 52 & !is.na(pu$last_brand), ]
  wide <- function(col) sapply(brands, function(b) {
    pb <- prices[prices$brand == b, ]; pb[[col]][match(y2$week, pb$week)] })
  y <- match(y2$brand, brands)
  avail <- as.matrix(hh[match(y2$household_id, hh$household_id), grep("^viewed", names(hh))])
  avail[cbind(seq_along(y), y)] <- 1; avail[rowSums(avail) == 0, ] <- 1
  list(y = y, avail = avail, X = list(price = wide("price"), promo = wide("promo"),
       last_purchase = outer(y2$last_brand, brands, "==") * 1))
}
fit_mnl <- function(X, y, avail) {   # logit by maximum likelihood; intercepts for brands 2-4
  n <- length(y); Y <- diag(4)[y, ]
  probs <- function(th) {
    V <- matrix(c(0, th[1:3]), n, 4, byrow = TRUE)
    for (i in seq_along(X)) V <- V + th[3 + i] * X[[i]]
    V[avail == 0] <- -Inf                     # brands outside the choice set
    E <- exp(V - apply(V, 1, max)); E / rowSums(E)
  }
  nll <- function(th) -sum(log(probs(th)[cbind(1:n, y)]))
  grad <- function(th) { R <- Y - probs(th); -c(colSums(R)[2:4], sapply(X, function(x) sum(R * x))) }
  fit <- optim(rep(0, 3 + length(X)), nll, grad, method = "BFGS", hessian = TRUE,
               control = list(maxit = 1000, reltol = 1e-12))
  data.frame(term = c(paste("brand:", brands[2:4]), names(X)), estimate = round(fit$par, 3),
             std_error = round(sqrt(diag(solve(fit$hessian))), 4))
}
B <- build(pu)
cat("Page-view model:\n"); print(fit_mnl(B$X[1:2], B$y, B$avail))
m_last <- fit_mnl(B$X, B$y, B$avail)
pu_bad <- pu; pu_bad$last_brand <- c(NA, head(pu$brand, -1))   # lag without grouping
Bb <- build(pu_bad)
m_bad <- fit_mnl(Bb$X, Bb$y, Bb$avail)
cat(sprintf("Last-purchase coefficient: within household %.3f, without grouping %.3f\n",
            m_last$estimate[6], m_bad$estimate[6]))
counts <- as.numeric(table(factor(pu$household_id[pu$week > 52], levels = hh$household_id)))
nb <- glm.nb(counts ~ 1); r <- nb$theta; mu4 <- mean(counts) * 4 / 52
cat(sprintf("glm.nb theta (the shape r): %.3f\n", r))
cat(sprintf("Four-week reach %.1f%%; with prob entered as mu/(r + mu) %.1f%%\n",
            100 * (1 - dnbinom(0, size = r, mu = mu4)),
            100 * (1 - dnbinom(0, size = r, prob = mu4 / (r + mu4)))))
cat(sprintf("Elimination by aspects, share choosing A: %.3f; with sample(which(alive), 1) %.3f\n",
            eba_share_A(pick), eba_share_A(pick_naive)))
