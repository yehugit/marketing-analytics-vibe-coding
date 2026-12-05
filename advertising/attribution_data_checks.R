# Chapter 13: what the touch file records, and what an assumed order does to rule-based credit.
# Run from this folder: Rscript attribution_data_checks.R
# Recreates the visitor-level file exactly as ch13_attribution.R does (same seed and steps).
set.seed(1317)
n <- 400000
ch <- c("display", "social", "email", "generic_search", "branded_search")
high <- rbinom(n, 1, 0.15) == 1
p_expose <- rbind(low  = c(0.40, 0.25, 0.05, 0.10, 0.02),
                  high = c(0.50, 0.35, 0.55, 0.45, 0.70))
colnames(p_expose) <- ch
X <- sapply(ch, function(k) rbinom(n, 1, ifelse(high, p_expose["high", k], p_expose["low", k])))
effect <- c(display = 0.012, social = 0.006, email = 0.004, generic_search = 0.010, branded_search = 0.000)
base <- ifelse(high, 0.20, 0.010)
conv <- rbinom(n, 1, base + X %*% effect) == 1

touch <- data.frame(visitor = seq_len(n), X, ordered = as.integer(conv))
cat("rows:", nrow(touch), " orders:", sum(touch$ordered), "\n")
print(head(touch[touch$ordered == 1 & rowSums(X) >= 2, ], 3), row.names = FALSE)
print(head(touch[touch$ordered == 0 & rowSums(X) >= 1, ], 1), row.names = FALSE)

# Last-click credit under two assumed orders of touches (ties broken at random)
last_click <- function(stage) {
  out <- setNames(numeric(length(ch)), ch)
  for (i in which(conv)) {
    touched <- ch[X[i, ] == 1]
    if (length(touched) == 0) next
    touched <- touched[order(stage[touched], runif(length(touched)))]
    out[touched[length(touched)]] <- out[touched[length(touched)]] + 1
  }
  round(out)
}
set.seed(99)
chapter_order <- c(display = 1, social = 1, email = 2, generic_search = 3, branded_search = 4)
email_last    <- c(display = 1, social = 1, generic_search = 2, branded_search = 3, email = 4)
print(rbind(chapter_order = last_click(chapter_order), email_last = last_click(email_last)))
