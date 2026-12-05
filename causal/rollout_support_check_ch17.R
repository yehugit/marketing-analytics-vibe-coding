# Chapter 17 review check: which group-time effects the staggered rollout
# (adoption at weeks 31, 61, 91; data through week 120) can identify
# against not-yet-treated regions. Run from the causal folder. ASCII output.
suppressPackageStartupMessages(library(dplyr))
roll <- read.csv("data/app_rollout.csv")
roll$log_sales <- log(roll$sales)
mean_y <- roll %>% group_by(adopt_week, week) %>% summarise(y = mean(log_sales), .groups = "drop")
cohorts <- sort(unique(roll$adopt_week))
yget <- function(g, t) mean_y$y[mean_y$adopt_week == g & mean_y$week == t]
gt <- list()
for (g in cohorts) for (t in g:max(roll$week)) {
  ctrl <- cohorts[cohorts > t]
  if (length(ctrl) == 0) next
  ctrl_change <- mean(sapply(ctrl, function(c) yget(c, t) - yget(c, g - 1)))
  att <- (yget(g, t) - yget(g, g - 1)) - ctrl_change
  gt[[length(gt) + 1]] <- data.frame(cohort = g, week = t, e = t - g, att = att,
                                     controls = paste(ctrl, collapse = "+"))
}
gt <- bind_rows(gt)
cat("Identified group-time effects by adoption wave:\n")
print(gt %>% group_by(cohort) %>% summarise(first_week = min(week), last_week = max(week),
      weeks_since_adoption = paste0(min(e), "-", max(e)), n = n(), .groups = "drop"), row.names = FALSE)
cat(sprintf("Latest calendar week with a not-yet-treated comparison: %d\n", max(gt$week)))
cat("Comparison waves used by wave 31:\n")
print(gt %>% filter(cohort == 31) %>% group_by(controls) %>%
      summarise(weeks = paste0(min(week), "-", max(week)), .groups = "drop"), row.names = FALSE)
cat(sprintf("Weeks since adoption covered by both waves 31 and 61: 0-%d (common horizon %d weeks)\n",
            max(gt$e[gt$cohort == 61]), max(gt$e[gt$cohort == 61]) + 1))
w1 <- gt %>% filter(cohort == 31, e >= 30)
cat(sprintf("Wave 31 alone, weeks 30-59 since adoption: mean %.4f vs true %.4f\n",
            mean(w1$att), mean(0.0025 * (w1$e + 1))))
