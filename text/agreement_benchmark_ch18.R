# Chapter 18 review check: like-for-like agreement. The benchmark is coder 1
# versus coder 2 (kappa 0.883); agreement with reconciled codes is a different
# comparison that flatters anyone measured against it. Run from the text folder.
v     <- read.csv("data/human_validation.csv", stringsAsFactors = FALSE)
codes <- read.csv("data/assistant_codes.csv", stringsAsFactors = FALSE)
kappa <- function(a, b) {
  lev <- union(a, b); a <- factor(a, lev); b <- factor(b, lev)
  po <- mean(a == b)
  pe <- sum(prop.table(table(a)) * prop.table(table(b)))
  c(po, pe, (po - pe) / (1 - pe))
}
va <- merge(v, codes, by = "review_id")
pairs <- list("Assistant vs coder 1:" = c("assistant_theme", "coder1"),
              "Assistant vs coder 2:" = c("assistant_theme", "coder2"),
              "Coder 1 vs reconciled codes:" = c("coder1", "reference"),
              "Coder 2 vs reconciled codes:" = c("coder2", "reference"))
for (p in names(pairs)) {
  k <- kappa(va[[pairs[[p]][1]]], va[[pairs[[p]][2]]])
  cat(sprintf("%-33sagreement %.3f, chance %.3f, kappa %.3f\n", p, k[1], k[2], k[3]))
}
