# Chapter 21: inspect the Larchmont file before any model (the Chapter 2 checks)
# Run from inside the capstone/ folder.
d <- read.csv("data/larchmont_weekly.csv")
d$date <- as.Date(d$date)
cat("Rows:", nrow(d), "| first", format(min(d$date)), "| last", format(max(d$date)), "\n")
gaps <- as.numeric(diff(d$date))
cat("Days between consecutive rows:", paste(sort(unique(gaps)), collapse = ", "), "\n")
cat("Missing values per column:\n"); print(colSums(is.na(d)))
cat("Weeks with zero TV spending:", sum(d$tv == 0), "\n")
cat("Weeks with zero spending in other channels:",
    sum(d$search == 0), sum(d$social == 0), sum(d$display == 0), "\n")
on <- d$tv > 0
runs <- rle(on); cat("TV on/off run lengths:", paste(head(runs$lengths, 8), collapse = " "), "...\n")
cat("Holiday weeks:", sum(d$holiday), "\n")
cat("Ranges (thousands of dollars):\n")
print(sapply(d[, c("sales", "tv", "search", "social", "display")], range))
cat("Correlation of social and display spending:", round(cor(d$social, d$display), 2), "\n")
cat("Correlation of search spending with sales:", round(cor(d$search, d$sales), 2), "\n")
cat("Correlation of TV spending with sales:", round(cor(d$tv, d$sales), 2), "\n")
