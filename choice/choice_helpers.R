# choice_helpers.R
# Shared functions: build choice-occasion data and fit a multinomial logit
# by maximum likelihood with optim.

brands <- c("Tallow Creek", "Northmoor", "Pinebarrow", "Saltcrest")

load_panel <- function() {
  purchases  <- read.csv("data/purchases.csv")
  prices     <- read.csv("data/prices.csv")
  households <- read.csv("data/households.csv")
  purchases <- purchases[order(purchases$household_id, purchases$week), ]
  purchases$occasion <- seq_len(nrow(purchases))
  # brand bought on the household's previous occasion (0 = none yet)
  prev <- c(NA, purchases$brand[-nrow(purchases)])
  first <- c(TRUE, purchases$household_id[-1] != purchases$household_id[-nrow(purchases)])
  prev[first] <- NA
  purchases$last_brand <- prev
  list(purchases = purchases, prices = prices, households = households)
}

# Matrices (occasions x brands) of price and promo for a set of occasions
occasion_matrices <- function(purchases, prices) {
  P  <- matrix(NA, nrow(purchases), 4)
  PR <- matrix(NA, nrow(purchases), 4)
  for (j in 1:4) {
    pj <- prices[prices$brand == brands[j], ]
    P[, j]  <- pj$price[match(purchases$week, pj$week)]
    PR[, j] <- pj$promo[match(purchases$week, pj$week)]
  }
  list(P = P, PR = PR,
       y = match(purchases$brand, brands),
       last = matrix(outer(purchases$last_brand, brands, "==") * 1, ncol = 4))
}

# Multinomial logit. X is a list of occasion-by-brand matrices, one per
# variable; brand intercepts for brands 2-4 are always included.
# avail is an occasion-by-brand 0/1 matrix of brands in the choice set.
fit_mnl <- function(X, y, avail = NULL, names_x = names(X)) {
  n <- length(y)
  if (is.null(avail)) avail <- matrix(1, n, 4)
  k <- length(X)
  Y <- matrix(0, n, 4); Y[cbind(1:n, y)] <- 1
  probs <- function(theta) {
    V <- matrix(c(0, theta[1:3]), n, 4, byrow = TRUE)
    for (i in seq_len(k)) V <- V + theta[3 + i] * X[[i]]
    V[avail == 0] <- -Inf
    m <- apply(V, 1, max)
    E <- exp(V - m)
    list(V = V, Pr = E / rowSums(E), lse = m + log(rowSums(E)))
  }
  nll <- function(theta) {
    p <- probs(theta)
    -sum(p$V[cbind(1:n, y)] - p$lse)
  }
  grad <- function(theta) {
    p <- probs(theta)
    R <- Y - p$Pr
    g <- c(colSums(R)[2:4], vapply(X, function(x) sum(R * x), numeric(1)))
    -g
  }
  fit <- optim(rep(0, 3 + k), nll, grad, method = "BFGS", hessian = TRUE,
               control = list(maxit = 1000, reltol = 1e-12))
  se <- sqrt(diag(solve(fit$hessian)))
  out <- data.frame(term = c(paste0("brand: ", brands[2:4]), names_x),
                    estimate = fit$par, std_error = se)
  attr(out, "loglik") <- -fit$value
  out
}

# Predicted shares at given price/promo vectors (one occasion), with optional
# extra terms
mnl_shares <- function(coefs, price, promo, avail = rep(1, 4)) {
  a <- c(0, coefs$estimate[1:3])
  b <- setNames(coefs$estimate, coefs$term)
  v <- a + b["price"] * price + b["promo"] * promo
  v[avail == 0] <- -Inf
  exp(v) / sum(exp(v))
}
