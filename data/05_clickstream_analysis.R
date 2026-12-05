# Chapter 2: sessions, bots, and conversion rates from Quillmere's event log
# Run from this folder after 05_clickstream_simulate.R.
suppressPackageStartupMessages({library(dplyr); library(readr)})

ev <- read_csv("data/web_events.csv", show_col_types = FALSE) %>%
  arrange(user_id, timestamp)

# ---- sessionize with a timeout (minutes) ----
sessionize <- function(ev, timeout_min) {
  ev %>%
    group_by(user_id) %>%
    mutate(gap_min = as.numeric(difftime(timestamp, lag(timestamp), units = "mins")),
           new_session = is.na(gap_min) | gap_min > timeout_min,
           session_id = paste(user_id, cumsum(new_session), sep = "-")) %>%
    ungroup()
}

conv_by_device <- function(s) {
  s %>% group_by(device, session_id) %>%
    summarise(bought = any(event_type == "purchase"), .groups = "drop") %>%
    group_by(device) %>%
    summarise(sessions = n(), purchases = sum(bought),
              conversion = round(100 * mean(bought), 2), .groups = "drop")
}

# ---- the assistant's first answer: declared bots removed, 30-minute timeout ----
ev_nobot <- ev %>% filter(!grepl("bot", user_agent, ignore.case = TRUE))
cat("\n== First answer: declared bots removed, 30-minute sessions ==\n")
print(as.data.frame(conv_by_device(sessionize(ev_nobot, 30))))

# ---- the assistant's revision: one session per visitor per day ----
day_sessions <- ev_nobot %>%
  mutate(session_id = paste(user_id, as.Date(timestamp)))
cat("\n== Revision: one session per visitor per calendar day ==\n")
print(as.data.frame(conv_by_device(day_sessions)))

# ---- sensitivity of conversion to the timeout ----
cat("\n== Conversion (%) by timeout, declared bots removed ==\n")
sens <- lapply(c(10, 30, 60, 120, 240, 1440), function(tmo) {
  conv_by_device(sessionize(ev_nobot, tmo)) %>%
    select(device, conversion) %>% mutate(timeout_min = tmo)
})
print(as.data.frame(tidyr::pivot_wider(bind_rows(sens), names_from = device,
                                       values_from = conversion)))

# ---- where do gaps between pages fall? ----
gaps <- sessionize(ev_nobot, 30) %>% filter(!is.na(gap_min))
cat("\n== Gaps between consecutive page events, by band ==\n")
print(as.data.frame(gaps %>%
  mutate(band = cut(gap_min, c(0, 10, 30, 90, 180, 1440, Inf),
                    labels = c("0-10 min", "10-30 min", "30-90 min", "90-180 min",
                               "3-24 hours", "over 1 day"), include.lowest = TRUE)) %>%
  count(device, band) %>% tidyr::complete(device, band, fill = list(n = 0)) %>%
  tidyr::pivot_wider(names_from = device, values_from = n) %>% arrange(band)))

# ---- bots that do not say they are bots ----
s120 <- sessionize(ev_nobot, 120)
sess <- s120 %>% group_by(user_id, device, session_id) %>%
  summarise(pages = sum(event_type == "page_view"),
            median_gap_sec = median(diff(as.numeric(timestamp))),
            bought = any(event_type == "purchase"),
            carted = any(event_type == "add_to_cart"), .groups = "drop") %>%
  mutate(suspect_bot = pages >= 15 & !is.na(median_gap_sec) & median_gap_sec < 5 & !carted)
cat("\n== Sessions flagged as likely bots (120-minute sessions) ==\n")
print(as.data.frame(sess %>% count(device, suspect_bot)))

cat("\n== Conversion (%) with 120-minute sessions, before and after removing suspected bots ==\n")
print(as.data.frame(sess %>% group_by(device) %>%
  summarise(all_sessions = round(100 * mean(bought), 2),
            humans_only = round(100 * mean(bought[!suspect_bot]), 2), .groups = "drop")))
