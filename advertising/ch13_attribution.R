# Chapter 13: attribution rules versus the true incremental effect of each channel
# Run from this folder. Mossgrove Coffee is fictional; all data are simulated.
set.seed(1317)
n <- 400000                                   # site visitors in a month
ch <- c("display", "social", "email", "generic_search", "branded_search")
stage <- c(display = 1, social = 1, email = 2, generic_search = 3, branded_search = 4)

high <- rbinom(n, 1, 0.15) == 1               # high purchase intent (not observed by the firm)
p_expose <- rbind(low  = c(0.40, 0.25, 0.05, 0.10, 0.02),
                  high = c(0.50, 0.35, 0.55, 0.45, 0.70))
colnames(p_expose) <- ch
X <- sapply(ch, function(k) rbinom(n, 1, ifelse(high, p_expose["high", k], p_expose["low", k])))
effect <- c(display = 0.012, social = 0.006, email = 0.004, generic_search = 0.010, branded_search = 0.000)
base <- ifelse(high, 0.20, 0.010)
p_conv <- base + X %*% effect
conv <- rbinom(n, 1, p_conv) == 1
cat(sprintf("Visitors %d, conversions %d\n", n, sum(conv)))

# True incremental conversions: exposures times each channel's effect (the model is additive)
truth <- colSums(X) * effect

# Paths for converters: touches ordered by stage, ties broken at random
conv_idx <- which(conv)
credit <- function(rule) {
  out <- setNames(numeric(length(ch)), ch)
  for (i in conv_idx) {
    touched <- ch[X[i, ] == 1]
    if (length(touched) == 0) next
    touched <- touched[order(stage[touched], runif(length(touched)))]
    m <- length(touched)
    w <- switch(rule,
      last  = c(rep(0, m - 1), 1),
      first = c(1, rep(0, m - 1)),
      linear = rep(1 / m, m),
      position = if (m == 1) 1 else if (m == 2) c(0.5, 0.5) else c(0.4, rep(0.2 / (m - 2), m - 2), 0.4))
    out[touched] <- out[touched] + w
  }
  out
}
rules <- sapply(c("last", "first", "linear", "position"), credit)

# Shapley value: v(S) = conversion rate of visitors exposed to exactly the set S
key <- apply(X, 1, paste, collapse = "")
rate <- tapply(conv, key, mean); cnt <- table(key)
v <- function(set) { k <- paste(as.integer(ch %in% set), collapse = ""); if (k %in% names(rate)) rate[[k]] else NA }
shapley_for_set <- function(T) {
  m <- length(T); phi <- setNames(numeric(m), T)
  for (j in T) {
    others <- setdiff(T, j)
    for (s in 0:length(others)) {
      subs <- if (s == 0) list(character(0)) else combn(others, s, simplify = FALSE)
      for (S in subs) {
        wgt <- factorial(s) * factorial(m - s - 1) / factorial(m)
        a <- v(c(S, j)); b <- v(S)
        if (!is.na(a) && !is.na(b)) phi[j] <- phi[j] + wgt * (a - b)
      }
    }
  }
  phi
}
shap <- setNames(numeric(length(ch)), ch)
for (k in names(cnt)) {
  T <- ch[as.integer(strsplit(k, "")[[1]]) == 1]
  if (length(T) == 0) next
  phi <- shapley_for_set(T)
  shap[T] <- shap[T] + phi * as.numeric(cnt[[k]])
}

tab <- data.frame(true_incremental = round(truth), last_click = round(rules[, "last"]),
                  first_click = round(rules[, "first"]), linear = round(rules[, "linear"]),
                  position = round(rules[, "position"]), shapley = round(shap))
print(tab)
share <- function(x) round(100 * x / sum(x), 1)
print(data.frame(true = share(truth), last_click = share(rules[, "last"]), shapley = share(shap)))

# The budget decision: move $60,000 a month from display to branded search
cost_per_exposed <- c(display = 0.30, branded_search = 0.90)   # $ per visitor reached
shift <- 60000
lost <- shift / cost_per_exposed["display"] * effect["display"]
gained_true <- shift / cost_per_exposed["branded_search"] * effect["branded_search"]
gained_lastclick <- shift / cost_per_exposed["branded_search"] *
  (rules["branded_search", "last"] / sum(X[, "branded_search"]))
cat(sprintf("Last-click view: branded search earns %.3f conversions per exposed visitor; the shift 'gains' %.0f conversions\n",
            rules["branded_search", "last"] / sum(X[, "branded_search"]), gained_lastclick))
cat(sprintf("Truth: the shift loses %.0f conversions from display and gains %.0f from branded search; net loss %.0f a month, about $%s of sales at $60 an order\n",
            lost, gained_true, lost - gained_true, format(60 * (lost - gained_true), big.mark = ",")))
saveRDS(list(tab = tab), "data/attribution_results.rds")
