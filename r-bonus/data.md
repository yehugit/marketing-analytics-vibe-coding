# Chapter 2. Marketing Data and Data Preparation: What Do the Data Actually Say?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The same preparation can be done in R with the dplyr and readr packages, and an assistant will translate the Python code on request:

> **Prompt**
>
> Translate the Chapter 2 Python script into R. Keep every step: count customers by loyalty tier, parse the dates, recode -99 in age as missing, remove duplicate orders, compute average satisfaction by channel before and after recoding 0 as missing, compute revenue share by region, compute revenue by category using web_categories.csv, compute conversion by device with 120-minute sessions, and estimate orders by channel with the consent weights. Print each result.

The translation, ch02_translation.R in the chapter's folder on the book's GitHub site, ran on the first try. Table 2.4 compares its results with Python's and with the true values.

Its code, which reads the files afresh, prints each R figure in the table:

```r
suppressPackageStartupMessages({library(dplyr); library(readr); library(lubridate)})
options(cli.unicode = FALSE)   # plain-text messages
customers <- read_csv("data/customers.csv", show_col_types = FALSE)
orders    <- read_csv("data/orders.csv", show_col_types = FALSE)
lines     <- read_csv("data/order_lines.csv", show_col_types = FALSE)
web_cats  <- read_csv("data/web_categories.csv", show_col_types = FALSE)
visits    <- read_csv("data/consent_visits.csv", show_col_types = FALSE)
cat("customers with tier None:", sum(customers$loyalty_tier == "None", na.rm = TRUE), "\n")
customers <- customers %>%
  mutate(signup_date = as.Date(parse_date_time(signup_date, orders = c("Ymd", "mdY", "BdY"))),
         age = na_if(age, -99))
cat("signup dates parsed:", sum(!is.na(customers$signup_date)), "\n")
orders_dedup <- distinct(orders)
cat("orders after removing duplicates:", nrow(orders_dedup), "\n")
print(as.data.frame(orders_dedup %>% group_by(channel) %>%   # 0 kept, no na.rm
        summarize(avg_satisfaction = round(mean(satisfaction), 2))))
orders_clean <- orders_dedup %>%
  mutate(satisfaction = if_else(satisfaction %in% 1:5, satisfaction, NA_real_))
print(as.data.frame(orders_clean %>% group_by(channel) %>%
        summarize(avg_satisfaction = round(mean(satisfaction, na.rm = TRUE), 2))))
by_region <- orders_clean %>% left_join(customers, by = "customer_id") %>%
  group_by(region) %>% summarize(revenue = round(sum(order_total))) %>%
  mutate(share_pct = round(100 * revenue / sum(revenue), 1))
print(as.data.frame(by_region))
lines_cat <- left_join(lines, web_cats, by = "product_id")
cat("sum of category revenue:", round(sum(lines_cat$line_total)), "\n")
ev <- read_csv("data/web_events.csv", show_col_types = FALSE) %>%
  filter(!grepl("bot", user_agent, ignore.case = TRUE)) %>% arrange(user_id, timestamp)
s120 <- ev %>% group_by(user_id) %>%        # gaps within each visitor
  mutate(gap_min = as.numeric(difftime(timestamp, lag(timestamp), units = "mins")),
         session_id = paste(user_id, cumsum(is.na(gap_min) | gap_min > 120), sep = "-")) %>%
  ungroup()
print(as.data.frame(s120 %>% group_by(device, session_id) %>%
        summarize(bought = any(event_type == "purchase"), .groups = "drop") %>%
        group_by(device) %>% summarize(conversion = round(100 * mean(bought), 2))))
rates <- visits %>% group_by(returning) %>% summarize(rate = mean(consented))
print(as.data.frame(visits %>% filter(consented) %>% left_join(rates, by = "returning") %>%
        group_by(channel) %>% summarize(weighted_orders = round(sum(purchase / rate)))))
```

It prints, with R's warning about the category join in the middle:

```text
customers with tier None: 1196 
signup dates parsed: 2000 
orders after removing duplicates: 14000 
  channel avg_satisfaction
1  Online               NA
2   Store             2.98
  channel avg_satisfaction
1  Online             3.88
2   Store             4.27
     region revenue share_pct
1   Midwest  406643      19.8
2 Northeast  440994      21.5
3     South  669306      32.6
4      West  459560      22.4
5      <NA>   74818       3.6
Warning message:
In left_join(lines, web_cats, by = "product_id") :
  Detected an unexpected many-to-many relationship between `x` and `y`.
i Row 19 of `x` matches multiple rows in `y`.
i Row 81 of `y` matches multiple rows in `x`.
i If a many-to-many relationship is expected, set `relationship =
  "many-to-many"` to silence this warning.
sum of category revenue: 2544331 
   device conversion
1 desktop       2.78
2  mobile       2.92
  channel weighted_orders
1 Display             219
2   Email             468
3  Search             865
4  Social             309
```

The notes in parentheses in the Python column come from three Python steps rerun with their defaults: reading the customer file without saying which values mean missing, grouping by region without keeping the missing group, and computing the gap between events down the whole sorted table instead of within each visitor:

```python
cust_default = pd.read_csv("data/customers.csv")            # default missing-value markers
print("customers with tier None, default reading:",
      (cust_default["loyalty_tier"] == "None").sum())
share = orders_cust.groupby("region")["order_total"].sum()   # default drops missing regions
print("South's share, missing regions dropped:", round(100 * share["South"] / share.sum(), 1))
flat = ev_nobot.copy()                     # gaps down the whole table, not within each visitor
gap = flat["timestamp"].diff().dt.total_seconds() / 60
flat["session_id"] = (gap.isna() | (gap > 120)).cumsum().astype(str)
print(conv_by_device(flat))
```

It prints:

```text
customers with tier None, default reading: 0
South's share, missing regions dropped: 33.9
         sessions  purchases  conversion
device                                  
desktop      7675        254        3.31
mobile       9839        347        3.53
```

**Table 2.4****. The same steps in ****Python and R**

| Quantity | True value | Python | R |
|---|---|---|---|
| Orders after removing duplicates | 14,000 | 14,000 | 14,000 |
| Signup dates parsed correctly | 2,000 of 2,000 | 2,000 | 2,000 |
| Customers with loyalty tier None | 1,196 | 1,196 (0 with default settings: all read as missing) | 1,196 |
| Online average satisfaction, no missing-value option given | 3.88 | 3.88 | NA |
| Store average satisfaction, 0 not yet recoded | 4.27 | 2.98 | 2.98 |
| Store average satisfaction, 0 recoded as missing | 4.27 | 4.27 | 4.27 |
| South's share of revenue | 32.6% | 32.6% (33.9% unless told to keep missing regions) | 32.6% |
| Sum of category revenue using the website list | $2,051,321 | $2,544,331, no warning | $2,544,331, with a warning unless silenced |
| Mobile conversion, 120-minute sessions (percent) | 2.91 | 2.92 (3.53 if gaps are not computed within each visitor) | 2.92 |
| Email orders, consent-weighted estimate | 483 | 468 | 468 |

Most rows agree exactly, because both languages read the same files. The row that differs, the warning that only R gives, and the notes in parentheses each have a reason.

The online average differs because the two languages treat missing values differently by default. R's mean returns NA if any value is missing, unless the code says na.rm = TRUE. That looks unhelpful, but it forces a decision about missing values before an average is reported. The pandas mean skips missing values automatically and returns a number. Neither default is wrong, but pandas makes the decision silently.

South's share agrees only because the Python prompt asked for customers with no recorded region as a group of their own. R keeps that group by default. The pandas groupby function drops rows whose grouping value is missing unless told otherwise (the option is dropna=False). Without the instruction, its regional table totals $1,976,504 instead of $2,051,321, and every region's share is inflated slightly, South's to 33.9 percent. Nothing in that output mentions the missing $74,818; only reconciling the total reveals it.

The category total agrees, and it is wrong in both languages, but only R warns. The pandas merge function performs a many-to-many join without comment unless asked to check the relationship with its validate argument, for example validate="many_to_one", which raises an error when a key repeats where it should not.

The loyalty-tier row agrees because the Python prompt said which values mean missing. With default settings, pandas reads the word None as missing, as the section on data types described; it gives no warning, and a count of customers by tier simply has no None group. R reads the word as text. Telling pandas which strings mean missing, with keep_default_na=False and na_values=[""], keeps the 1,196 customers, and a count of each value compared with the source is the check that finds the problem.

The row on store satisfaction before recoding is the most instructive, because the languages agree on a wrong answer. No language knows that Quillmere's store system writes 0 for no response. Agreement between two translations is evidence that the code does what it says, not that the data mean what the analyst assumes. The first can be delegated to an assistant; the second cannot.

The note on the session row is the most instructive of all, because the gap it describes comes from a missing line rather than a different default. The Python code groups the events by visitor before computing each gap, and in R, lag() inside group_by(user_id) does the same. An earlier Python version, python/clickstream_sessions.py in the chapter's folder, computed the gap with diff() down the whole sorted table. The first event of each visitor was therefore compared with the last event of the visitor above it, a different person at an unrelated time, and when that gap happened to be short or negative, the two visitors' activity merged into one session. Mobile sessions fell from 11,899 to 9,839, and conversion rose to 3.53 percent, well above the truth. Adding groupby("user_id") before diff() restores the correct answer, which both languages now give. The same check that caught the other problems catches this one: the number of sessions per visitor.

The consent row agrees to the order because both languages read the same 60,000 simulated visits from data/consent_visits.csv. Had each language simulated its own visitors, the two would agree only approximately, since Python and R cannot reproduce each other's random draws. Storing simulated or randomly drawn data in a file is what makes an exact comparison possible.
