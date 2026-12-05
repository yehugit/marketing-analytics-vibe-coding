# Chapter 2: what consent-based tracking sees, and what it misses
# Quillmere is fictional; all numbers are simulated. Run from this folder.
suppressPackageStartupMessages({library(dplyr); library(readr)})
set.seed(2074)

# ---- one month of website visits ----
n <- 60000
share_returning <- c(Email = 0.85, Search = 0.45, Social = 0.15, Display = 0.10)
visits <- tibble(channel = sample(names(share_returning), n, replace = TRUE,
                                  prob = c(0.15, 0.40, 0.25, 0.20))) %>%
  mutate(returning = runif(n) < share_returning[channel],
         consented = runif(n) < ifelse(returning, 0.80, 0.40),
         purchase  = runif(n) < ifelse(returning, 0.060, 0.015))
# the simulated visits, stored so that the Python version uses the same visitors
write_csv(visits, "data/consent_visits.csv")

# server logs count every visit by channel (no consent needed for an aggregate count);
# the order system records every order with the channel of the visit
server <- visits %>% group_by(channel) %>%
  summarise(visits = n(), orders = sum(purchase), .groups = "drop")
# analytics tool: only consenting visitors are tracked
tracked <- visits %>% filter(consented) %>% group_by(channel) %>%
  summarise(tracked_visits = n(), tracked_orders = sum(purchase), .groups = "drop")

consent_rate <- mean(visits$consented)
cat("Overall consent rate:", round(consent_rate, 3), "\n\n")

# ---- the assistant's answer: tracked conversion, and orders scaled up by the overall consent rate ----
first <- tracked %>%
  mutate(tracked_conversion = round(100 * tracked_orders / tracked_visits, 2),
         est_orders = round(tracked_orders / consent_rate)) %>%
  left_join(server, by = "channel") %>%
  mutate(true_conversion = round(100 * orders / visits, 2)) %>%
  select(channel, tracked_conversion, true_conversion, est_orders, true_orders = orders)
cat("== Tracked figures versus the full record ==\n")
print(as.data.frame(first))

cat("\n== Consent rate by channel ==\n")
print(as.data.frame(visits %>% group_by(channel) %>%
  summarise(consent_rate = round(mean(consented), 3),
            returning_share = round(mean(returning), 3), .groups = "drop")))

# ---- a correction: weight tracked visitors by consent rates of returning and new visitors ----
# Logged-in status (returning or not) is known for every visit from the server, so the
# consent rate within each group is known even though behavior is seen only for consenters.
rates <- visits %>% group_by(returning) %>% summarise(rate = mean(consented), .groups = "drop")
weighted <- visits %>% filter(consented) %>% left_join(rates, by = "returning") %>%
  mutate(w = 1 / rate) %>% group_by(channel) %>%
  summarise(weighted_conversion = round(100 * sum(w * purchase) / sum(w), 2),
            weighted_orders = round(sum(w * purchase)), .groups = "drop") %>%
  left_join(server, by = "channel") %>%
  mutate(true_conversion = round(100 * orders / visits, 2)) %>%
  select(channel, weighted_conversion, true_conversion, weighted_orders, true_orders = orders)
cat("\n== Weighted by consent rate within returning and new visitors ==\n")
print(as.data.frame(weighted))

# ---- cookie loss: visitor IDs that reset after 7 days without a visit ----
ev <- read_csv("data/web_events.csv", show_col_types = FALSE) %>%
  filter(!grepl("bot", user_agent, ignore.case = TRUE)) %>% arrange(user_id, timestamp)
visits_ev <- ev %>% group_by(user_id) %>%
  mutate(gap_min = as.numeric(difftime(timestamp, lag(timestamp), units = "mins")),
         visit = cumsum(is.na(gap_min) | gap_min > 120)) %>%
  group_by(user_id, visit) %>%
  summarise(start = min(timestamp), pages = n(),
            fast = median(diff(as.numeric(timestamp))) < 5, .groups = "drop") %>%
  filter(!(pages >= 15 & fast %in% TRUE)) %>%
  arrange(user_id, start) %>% group_by(user_id) %>%
  mutate(days_since = as.numeric(difftime(start, lag(start), units = "days")),
         cookie_id = paste(user_id, cumsum(is.na(days_since) | days_since > 7))) %>% ungroup()
cat("\n== Visitors counted with permanent IDs versus 7-day cookies ==\n")
cat("Unique visitors, permanent ID:", n_distinct(visits_ev$user_id), "\n")
cat("Unique visitors, 7-day cookie:", n_distinct(visits_ev$cookie_id), "\n")
ret_true <- mean(!is.na(visits_ev$days_since))
ret_cookie <- mean(duplicated(visits_ev$cookie_id))
cat("Share of visits by returning visitors, permanent ID:", round(ret_true, 3), "\n")
cat("Share of visits by returning visitors, 7-day cookie:", round(ret_cookie, 3), "\n")
