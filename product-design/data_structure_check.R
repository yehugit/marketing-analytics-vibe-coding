# Chapter 10: what one row and one choice are in the choice data
# Run from this folder: Rscript data_structure_check.R
source_lines <- readLines("mnl.R")
cbc <- read.csv("data/cbc_choices.csv")
cbc$price_usd <- as.numeric(gsub("[$,]", "", cbc$price))

# Structure checks: one row per bike shown; a choice is identified by resp AND task
cat("rows:", nrow(cbc), " respondents:", length(unique(cbc$resp)), "\n")
key <- paste(cbc$resp, cbc$task)
cat("choice tasks (resp x task):", length(unique(key)), "\n")
cat("rows per task:", paste(names(table(table(key))), collapse = ","), "\n")
cat("chosen per task:", paste(names(table(tapply(cbc$chosen, key, sum))), collapse = ","), "\n")
cat("distinct values of the task column alone:", length(unique(cbc$task)), "\n")

X <- cbind(rivetta = cbc$brand == "Rivetta", corwin = cbc$brand == "Corwin",
           range70 = cbc$range == 70, range100 = cbc$range == 100,
           middrive = cbc$motor == "Mid-drive", light = cbc$weight == 50,
           price100 = cbc$price_usd / 100) * 1
neg_ll <- function(b, X, y, task) {
  v  <- as.vector(X %*% b)
  ev <- exp(v - ave(v, task, FUN = max))
  p  <- ev / ave(ev, task, FUN = sum)
  -sum(log(p[y == 1]))
}
fit <- function(task) {
  o <- optim(rep(0, ncol(X)), neg_ll, X = X, y = cbc$chosen, task = task,
             method = "BFGS", control = list(maxit = 500))
  setNames(round(o$par, 4), colnames(X))
}
right <- fit(key)
wrong <- fit(cbc$task)   # groups 500 respondents' task 1 into one "choice"
print(rbind(resp_and_task = right, task_column_only = wrong))
cat("WTP 100 vs 40 miles, right:", round(-right["range100"] / right["price100"] * 100),
    " task only:", round(-wrong["range100"] / wrong["price100"] * 100), "\n")
