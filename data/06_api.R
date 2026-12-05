# Chapter 2: collecting reviews from a (simulated) web API
# Quillmere's review platform is simulated here by fake_reviews_api(); no live calls are made.
# Run from this folder.
suppressPackageStartupMessages({library(dplyr); library(purrr)})
set.seed(2063)

# ---- the simulated platform ----
n_reviews <- 1180
review_db <- tibble(
  review_id = sprintf("R%05d", n_reviews:1),
  date = sort(as.Date("2022-01-01") + sample(0:1095, n_reviews, replace = TRUE), decreasing = TRUE)
) %>%
  mutate(rating = ifelse(date >= as.Date("2024-06-01"),
                         sample(1:5, n(), replace = TRUE, prob = c(.10, .10, .15, .30, .35)),
                         sample(1:5, n(), replace = TRUE, prob = c(.03, .04, .10, .33, .50))))
# the platform's database, stored so that the Python version serves the same reviews
readr::write_csv(review_db, "data/review_db.csv")

api_state <- new.env(); api_state$calls_since_wait <- 0
api_wait <- function(seconds) { api_state$calls_since_wait <- 0; invisible(NULL) }

fake_reviews_api <- function(page = 1, per_page = 50) {
  # allows 4 requests, then answers 429 (too many requests) until the client waits
  if (api_state$calls_since_wait >= 4)
    return(list(status = 429, retry_after = 2, total_count = n_reviews, reviews = list()))
  api_state$calls_since_wait <- api_state$calls_since_wait + 1
  rows <- review_db[((page - 1) * per_page + 1):min(page * per_page, n_reviews), ]
  reviews <- lapply(seq_len(nrow(rows)), function(i) {
    r <- rows[i, ]
    # reviews written before 2023 come from the old system, which called the field "stars"
    if (r$date < as.Date("2023-01-01"))
      list(id = r$review_id, date = as.character(r$date), stars = r$rating)
    else
      list(id = r$review_id, date = as.character(r$date), rating = r$rating)
  })
  nxt <- if (page * per_page < n_reviews) page + 1 else NULL
  list(status = 200, total_count = n_reviews, page = page, next_page = nxt, reviews = reviews)
}

# ---- the assistant's first loop ----
fetch_all_naive <- function() {
  out <- list(); page <- 1
  repeat {
    resp <- fake_reviews_api(page)
    out <- c(out, resp$reviews)
    if (is.null(resp$next_page)) break
    page <- resp$next_page
  }
  out
}
api_state$calls_since_wait <- 0
naive <- fetch_all_naive()
naive_df <- tibble(id = map_chr(naive, "id"), date = as.Date(map_chr(naive, "date")),
                   rating = map_dbl(naive, ~ if (is.null(.x$rating)) NA_real_ else .x$rating))
cat("== First loop ==\n")
cat("Reviews collected:", nrow(naive_df), " of total_count", n_reviews, "\n")
cat("Date range:", format(min(naive_df$date)), "to", format(max(naive_df$date)), "\n")
cat("Average rating:", round(mean(naive_df$rating, na.rm = TRUE), 2), "\n")

# ---- revised loop: wait and retry on 429, stop only when the last page arrives ----
fetch_all <- function() {
  out <- list(); page <- 1; tries <- 0
  repeat {
    resp <- fake_reviews_api(page)
    if (resp$status == 429) {
      tries <- tries + 1
      if (tries > 5) stop("API kept refusing requests")
      api_wait(resp$retry_after)   # in real code: Sys.sleep(resp$retry_after)
      next
    }
    if (resp$status != 200) stop("Unexpected status ", resp$status)
    tries <- 0
    out <- c(out, resp$reviews)
    if (is.null(resp$next_page)) break
    page <- resp$next_page
  }
  out
}
api_state$calls_since_wait <- 0
all_rev <- fetch_all()
df <- tibble(id = map_chr(all_rev, "id"), date = as.Date(map_chr(all_rev, "date")),
             rating = map_dbl(all_rev, ~ if (is.null(.x$rating)) NA_real_ else .x$rating))
cat("\n== Revised loop ==\n")
cat("Reviews collected:", nrow(df), " of total_count", n_reviews, "\n")
cat("Ratings missing:", sum(is.na(df$rating)), "\n")
cat("Field names seen:", paste(sort(unique(unlist(map(all_rev, names)))), collapse = ", "), "\n")
cat("Average rating (missing dropped):", round(mean(df$rating, na.rm = TRUE), 2), "\n")

# ---- read both field names ----
df <- df %>% mutate(rating = map_dbl(all_rev, ~ if (!is.null(.x$rating)) .x$rating else .x$stars))
cat("\n== Both field names read ==\n")
cat("Ratings missing:", sum(is.na(df$rating)), "\n")
print(as.data.frame(df %>% mutate(period = ifelse(date >= as.Date("2024-06-01"),
                                                  "June 2024 onward", "Before June 2024")) %>%
  group_by(period) %>% summarise(reviews = n(), average = round(mean(rating), 2),
                                 share_1_or_2 = round(mean(rating <= 2), 3), .groups = "drop")))
cat("Average rating, all reviews:", round(mean(df$rating), 2), "\n")
cat("True average in the platform database:", round(mean(review_db$rating), 2), "\n")
dir.create("data", showWarnings = FALSE)
readr::write_csv(df, "data/reviews_from_api.csv")
