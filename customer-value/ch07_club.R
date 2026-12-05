# Chapter 7: customer lifetime value for the Wrenfield Book Club.
# Run from inside the ch07 folder:  Rscript ch07_club.R
suppressPackageStartupMessages({library(dplyr); library(ggplot2)})
dir.create("figures", showWarnings = FALSE)

my <- read.csv("data/club_member_years.csv")

margin   <- function(t) ifelse(t == 1, 25, 70)   # dollars per membership year
disc     <- 0.10
horizon  <- 60

# CLV for a survival curve S (S[1] = 1), start-of-year receipts
clv_from_survival <- function(S, i = disc) {
  t <- seq_along(S)
  sum(margin(t) * S / (1 + i)^(t - 1))
}
surv_const <- function(r, n = horizon) r^(0:(n - 1))

# ---- 1. The dashboard retention rate (the planted error) ----
active24 <- unique(my$member_id[my$year == 2024])
active25 <- unique(my$member_id[my$year == 2025])
naive_r  <- mean(active24 %in% active25)
cat(sprintf("Members active in 2024: %d; of them renewed for 2025: %d\n",
            length(active24), sum(active24 %in% active25)))
cat(sprintf("Dashboard retention rate: %.3f\n", naive_r))
clv_naive <- clv_from_survival(surv_const(naive_r))
cat(sprintf("Lifetime value of a new member at that rate: $%.2f\n", clv_naive))

# ---- 2. Retention by tenure, from acquisition cohorts ----
# renewed: count members with tenure k who also paid at tenure k + 1
nxt <- my %>% select(member_id, tenure) %>% mutate(tenure = tenure - 1, back = 1)
by_tenure <- my %>% filter(year <= 2024) %>%
  left_join(nxt, by = c("member_id", "tenure")) %>%
  group_by(tenure) %>%
  summarise(members = n(), renewed = sum(!is.na(back)), .groups = "drop") %>%
  mutate(retention = renewed / members)
print(as.data.frame(by_tenure), digits = 3, row.names = FALSE)

# survival curve: observed tenure rates up to tenure 9, then hold the
# average of tenures 6 to 9 constant
r_tail <- with(by_tenure %>% filter(tenure %in% 6:9), sum(renewed) / sum(members))
r_by_t <- c(by_tenure$retention[by_tenure$tenure <= 9],
            rep(r_tail, horizon - 1 - 9))
S_cohort <- c(1, cumprod(r_by_t))[1:horizon]
clv_cohort <- clv_from_survival(S_cohort)
cat(sprintf("Tail retention (tenures 6-9 pooled): %.3f\n", r_tail))
cat(sprintf("CLV from the tenure curve: $%.2f\n", clv_cohort))

# first-renewal rate used as a constant
r_first <- by_tenure$retention[by_tenure$tenure == 1]
clv_first <- clv_from_survival(surv_const(r_first))
cat(sprintf("First-renewal rate %.3f as a constant: CLV $%.2f\n", r_first, clv_first))

# ---- 3. Truth ----
S_true <- 0.25 * surv_const(0.95) + 0.75 * surv_const(0.35)
clv_true <- clv_from_survival(S_true)
cat(sprintf("True CLV of a new member: $%.2f\n", clv_true))

comp <- data.frame(
  method = c("Dashboard rate, constant", "First-renewal rate, constant",
             "Retention by tenure", "Truth"),
  clv = round(c(clv_naive, clv_first, clv_cohort, clv_true), 2))
print(comp, row.names = FALSE)

# ---- 4. Figure 7.1: retention by tenure vs dashboard rate ----
truth_t <- data.frame(tenure = 1:9,
  retention = sapply(1:9, function(k) S_true[k + 1] / S_true[k]))
p <- ggplot(by_tenure %>% filter(tenure <= 9), aes(tenure, retention)) +
  geom_point(size = 2) + geom_line() +
  geom_line(data = truth_t, linetype = "dashed") +
  geom_hline(yintercept = naive_r, linetype = "dotted") +
  annotate("text", x = 7.5, y = naive_r + 0.025, label = "Dashboard rate", size = 3.5) +
  scale_x_continuous(breaks = 1:9) +
  labs(x = "Membership year (tenure)", y = "Share who renew for the next year") +
  theme_minimal(base_size = 12)
ggsave("figures/fig7_1_retention_by_tenure.png", p, width = 6.5, height = 4, dpi = 300)

# ---- 5. Sensitivity grid (constant-retention model) ----
grid <- expand.grid(r = c(0.60, 0.70, 0.80, 0.90), i = c(0.05, 0.10, 0.15))
grid$clv <- mapply(function(r, i) clv_from_survival(surv_const(r), i), grid$r, grid$i)
print(round(xtabs(clv ~ r + i, grid), 2))

# ---- 6. Uncertainty: bootstrap the members ----
set.seed(7072)
ids <- unique(my$member_id)
boot <- replicate(500, {
  s <- sample(ids, replace = TRUE)
  b <- data.frame(member_id = s, new_id = seq_along(s)) %>%
    inner_join(my, by = "member_id", relationship = "many-to-many")
  nx <- b %>% select(new_id, tenure) %>% mutate(tenure = tenure - 1, back = 1)
  bt <- b %>% filter(year <= 2024) %>%
    left_join(nx, by = c("new_id", "tenure")) %>%
    group_by(tenure) %>% summarise(m = n(), r = sum(!is.na(back)), .groups = "drop")
  rt <- bt$r[bt$tenure <= 9] / bt$m[bt$tenure <= 9]
  tail <- with(bt %>% filter(tenure %in% 6:9), sum(r) / sum(m))
  S <- c(1, cumprod(c(rt, rep(tail, horizon - 1 - 9))))[1:horizon]
  clv_from_survival(S)
})
cat(sprintf("Bootstrap lifetime value: mean %.2f, 5th pct %.2f, 95th pct %.2f\n",
            mean(boot), quantile(boot, 0.05), quantile(boot, 0.95)))
saveRDS(list(naive_r = naive_r, by_tenure = by_tenure, comp = comp, boot = boot),
        "data/club_results.rds")

# ---- Judgment sweep: the cohort table and right censoring ----
local({
  my <- read.csv("data/club_member_years.csv")
  print(my[my$member_id == 12805, ])
  tri <- table(my$join_year, my$tenure)
  print(tri)
  cat("Retention, year 1 to 2:", sum(tri[, 2]), "/", sum(tri[rownames(tri) != "2025", 1]), "=",
      round(sum(tri[, 2]) / sum(tri[rownames(tri) != "2025", 1]), 3), "\n")
  cat("Retention, year 2 to 3:", sum(tri[, 3]), "/", sum(tri[!rownames(tri) %in% c("2024", "2025"), 2]), "=",
      round(sum(tri[, 3]) / sum(tri[!rownames(tri) %in% c("2024", "2025"), 2]), 3), "\n")
})
