# Chapter 1. Analytics with AI Assistants: Can You Trust the Answer?

## The Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

Every chapter ends its main material by asking the assistant to translate the analysis into R, then comparing the two. The translation is easy to request:

> **Prompt**
>
> Translate ch01_main.py into R. Keep the same steps, the same column names, and the same output.

The assistant's translation runs on the first try. Its first table comes from the lines below, and the counting step reads naturally:

```r
suppressPackageStartupMessages({library(readr); library(dplyr)})
sales  <- read_csv("data/tallgrass_sales.csv", show_col_types = FALSE)
stores <- read_csv("data/tallgrass_stores.csv", show_col_types = FALSE)
q1 <- sales %>%
  left_join(stores, by = "store_id") %>%
  filter(format(date, "%m") %in% c("01", "02", "03")) %>%
  mutate(year = format(date, "%Y"))
days <- q1 %>%
  group_by(region, year) %>%
  summarize(rows = n(), reported_days = length(revenue), .groups = "drop")
cat("Rows and reported store-days, first quarter:\n")
print(as.data.frame(days))
```

Its first table prints:

```text
Rows and reported store-days, first quarter:
     region year rows reported_days
1   Midwest 2025  540           540
2   Midwest 2026  540           540
3 Northeast 2025  540           540
4 Northeast 2026  540           540
5 Southeast 2025  540           540
6 Southeast 2026  540           540
7      West 2025  540           540
8      West 2026  540           540
```

The translation's like-for-like step, which follows the counting step in the same session, gives the R figures in Table 1.1:

```r
q1 <- q1 %>% mutate(md = format(date, "%m-%d"))
missing_keys <- q1 %>% filter(is.na(revenue)) %>% distinct(store_id, md)
matched <- q1 %>% anti_join(missing_keys, by = c("store_id", "md"))
like <- matched %>%
  group_by(region) %>%
  summarize(change_pct = round(100 * (sum(revenue[year == "2026"]) /
                                      sum(revenue[year == "2025"]) - 1), 1))
cat("Like-for-like change, first quarter (percent):\n")
print(as.data.frame(like))
all_change <- with(matched, sum(revenue[year == "2026"]) / sum(revenue[year == "2025"]) - 1)
cat("\nAll stores, like-for-like change:", round(100 * all_change, 1), "percent\n")
```

It prints:

```text
Like-for-like change, first quarter (percent):
     region change_pct
1   Midwest        0.8
2 Northeast        1.8
3 Southeast        4.5
4      West        4.0

All stores, like-for-like change: 2.8 percent
```

Table 1.1 sets the main results beside those of the Python script and the true values from the complete data.

Table 1.1. Python, R, and true values for the Tallgrass analysis, first quarter

| Quantity | Python | R | True value |
|---|---|---|---|
| Reported store-days, Northeast, 2026 | 456 | 540 | 540 rows, 456 with revenue |
| Like-for-like change, Northeast | 1.8% | 1.8% | 1.8% |
| Like-for-like change, all stores | 2.8% | 2.8% | 2.8% |

The revenue comparisons match to the decimal: both scripts drop the same 84 store-days from each year and add the same numbers. The counts of reported days do not match, even though both scripts call the column `reported_days`. In pandas, `count` counts the values in a column that are not missing. In R, `length` counts every value, missing or not; the R expression that counts only recorded values is `sum(!is.na(revenue))`. The assistant translated the label faithfully and the meaning loosely, and nothing in either output says so.

The gap matters because of what the column is for. In the R translation, the check reports 540 recorded store-days for the Northeast in 2026, a complete quarter. That is the same false confidence that misled the director's first analysis: had she relied on the translation's counts, the check she asked for would have reported nothing missing. Neither language is wrong. Each counts something different under similar names, and the only defense is to know what each line counts. The difference took one sentence to explain, but finding it required noticing that two numbers that should match did not, and then reading the one line where they diverged. That is the skill this book is built to teach.
