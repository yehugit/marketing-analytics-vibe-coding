# add_split_columns.R
# Stores the chapter's random draws as columns so that Python and R use the same rows.
# Regenerates each draw exactly as analysis_classify.R and analysis_forecast.R make it.
# Run once from inside the prediction folder: Rscript add_split_columns.R
members <- read.csv("data/members.csv", colClasses = c(member_id = "character"))
members <- members[, setdiff(names(members), c("split", "fold", "sample800"))]
set.seed(505)
test_rows <- sample(nrow(members), 6000)              # analysis_classify.R, test set
train_rows <- setdiff(seq_len(nrow(members)), test_rows)
set.seed(51)
fold <- sample(rep(1:5, length.out = length(train_rows)))   # five folds inside the training set
set.seed(8)
small <- sample(length(train_rows), 800)              # the 800-member sample
members$split <- "train"; members$split[test_rows] <- "test"
members$fold <- NA; members$fold[train_rows] <- fold
members$sample800 <- 0L; members$sample800[train_rows[small]] <- 1L
x <- readRDS("data/classify_scores.rds")
stopifnot(setequal(members$member_id[members$split == "test"], x$test_ids))
write.csv(members, "data/members.csv", row.names = FALSE)

wk <- read.csv("data/weekly_sales.csv")
wk <- wk[, setdiff(names(wk), "random_fold")]
set.seed(51)
wk$random_fold <- NA
wk$random_fold[53:208] <- sample(rep(1:5, length.out = 156))   # weeks 53 to 208, folds at random
write.csv(wk, "data/weekly_sales.csv", row.names = FALSE)
cat("members:", sum(members$split == "test"), "test,", sum(members$sample800), "in sample800;",
    "test buyers", sum(members$baby_next90[members$split == "test"]), "\n")
