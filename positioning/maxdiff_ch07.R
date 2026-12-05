# Chapter 7: best-worst scaling in R (Same Analysis in R).
# Run from the chapter folder (positioning): Rscript maxdiff_ch07.R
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
