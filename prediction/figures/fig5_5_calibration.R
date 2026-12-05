suppressPackageStartupMessages(library(dplyr))
x <- readRDS("data/classify_scores.rds"); members <- read.csv("data/members.csv")
test <- members[match(x$test_ids, members$member_id), ]
p_logit <- x$p_logit; p_rf <- x$p_rf; p_gb <- x$p_gb
options(width = 80)
## ---- book code ----
calib <- function(p, label) {
  data.frame(p, y = test$baby_next90) %>%
    mutate(decile = ntile(p, 10)) %>%                       # ten equal groups by score
    group_by(decile) %>%
    mutate(group = ifelse(decile == 10, 9 + ntile(p, 5), decile)) %>%  # split the top tenth in five
    group_by(group) %>%
    summarise(members = n(), predicted = mean(p), actual = mean(y), .groups = "drop") %>%
    mutate(percentile = ifelse(group <= 9, paste0(10 * group - 10, "-", 10 * group),
                               paste0(70 + 2 * group, "-", 72 + 2 * group)),
           model = label)
}
cal <- rbind(calib(p_logit, "logistic"), calib(p_rf, "random forest"),
             calib(p_gb, "boosting"))
cal %>% filter(group >= 9) %>%
  select(model, percentile, members, predicted, actual) %>%
  mutate(across(c(predicted, actual), ~ round(.x, 3))) %>%
  print(n = 20)
## ---- end ----
# The doc chart (Figure 5.5) uses the Python rows in figures/fig5_5_calibration.csv, written by
# python/ch05_main.py; this R version is kept for comparison.
write.csv(cal, "figures/fig5_5_calibration_r.csv", row.names = FALSE)
