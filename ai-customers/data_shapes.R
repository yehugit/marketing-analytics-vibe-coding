# Chapter 20: what one row stands for in the synthetic survey and the conjoint files
# Run from inside the ai-customers/ folder.
ss <- read.csv("data/synthetic_survey.csv")
hs <- read.csv("data/human_survey.csv")
cat("Synthetic rows:", nrow(ss), "| distinct persona descriptions:",
    nrow(unique(ss[, c("age", "income")])), "\n")
print(head(ss, 4))
cat("\nWithin-description spread of answers (sd), synthetic vs human\n")
cell_sd <- function(d) aggregate(wtp_answer ~ age + income, d, sd)
m <- merge(cell_sd(ss), cell_sd(hs), by = c("age", "income"), suffixes = c("_synthetic", "_human"))
m[, 3:4] <- round(m[, 3:4], 2)
print(m)
cat("\nDistinct answers among synthetic 18-34 Middle:",
    paste(sort(unique(ss$wtp_answer[ss$age == "18-34" & ss$income == "Middle"])), collapse = " "), "\n")
cat("Rows that are 18-34 Middle:", sum(ss$age == "18-34" & ss$income == "Middle"), "\n")

cbc <- read.csv("data/cbc_human.csv")
cat("\nConjoint rows:", nrow(cbc), "| respondents:", length(unique(cbc$resp)),
    "| tasks:", nrow(unique(cbc[, c("resp", "task")])), "\n")
print(subset(cbc, resp == 1 & task == 1))
per_task <- aggregate(chosen ~ resp + task, cbc, sum)
cat("Tasks with exactly one choice:", sum(per_task$chosen == 1), "of", nrow(per_task), "\n")
cat("Share of rows chosen:", round(mean(cbc$chosen), 3), "\n")

# pooling human and synthetic rows (new exercise)
pooled <- c(hs$wtp_answer, ss$wtp_answer)
cat("\nHuman mean", round(mean(hs$wtp_answer), 3), "| synthetic mean", round(mean(ss$wtp_answer), 3),
    "| pooled mean of 3,200 rows", round(mean(pooled), 3), "\n")
