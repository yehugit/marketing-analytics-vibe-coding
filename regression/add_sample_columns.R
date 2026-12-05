# Adds ten 0/1 columns sample_1..sample_10 to data/weekly_sales.csv, marking the
# ten random samples of 400 store-weeks drawn by analysis_regression.R
# (set.seed(4142); sample(nrow(weekly), 400) ten times, in order).
weekly <- read.csv("data/weekly_sales.csv")
weekly <- weekly[, !grepl("^sample_", names(weekly))]
set.seed(4142)
for (i in 1:10) {
  idx <- sample(nrow(weekly), 400)
  col <- integer(nrow(weekly)); col[idx] <- 1L
  weekly[[paste0("sample_", i)]] <- col
}
write.csv(weekly, "data/weekly_sales.csv", row.names = FALSE)
