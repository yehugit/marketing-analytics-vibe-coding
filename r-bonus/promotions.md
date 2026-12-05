# Chapter 14. Sales Promotions: Do Promotions Pay?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The promotion analysis depends heavily on time order: lags of the promotion indicator, a moving baseline, weeks before and after each event. That makes it a good test of a translation, because the two languages handle order differently. In pandas, the main code sorted the table by store and week and then shifted each store's rows; `shift()` moves values by row position in the table as it stands. In R, `lag()` inside `group_by(store)` works on each store's rows in the order they are sorted, but without the grouping it moves values down the whole table, from one store into the next. R also has its own running-median function, `runmed()`, whose defaults are not the rule the Python code used.

> **Prompt**
>
> Translate ch14_main.py into R. Reshape store_weeks.csv to one row per store and week, add five weeks of post-promotion indicators for Cindervale, fit the regressions for Cindervale and the category, and compute the bump against the same nine-week moving-median baseline, which leaves out promotion weeks and the three weeks after each. Print the results next to the true values.

After reading and reshaping the files, the first version the assistant produced put the rows in time order by sorting on week, built the lags with `lag()` without grouping by store, and marked the excluded weeks as missing before passing them to `runmed()`:

```r
suppressPackageStartupMessages({library(dplyr); library(tidyr)})
sw <- read.csv("data/store_weeks.csv")
truth <- read.csv("data/true_decomposition.csv")
tv <- setNames(truth$value, truth$quantity)
wide <- sw %>% select(store, week, brand, units, promo) %>%
  pivot_wider(names_from = brand, values_from = c(units, promo))
names(wide) <- gsub(" ", "_", names(wide))
wide <- wide %>% rename(focal_promo = promo_Cindervale) %>%
  mutate(category = units_Cindervale + units_Driftwood + units_Alder_Hill + units_Marlow_Select)
focal <- sw %>% filter(brand == "Cindervale") %>% arrange(store, week) %>% group_by(store) %>%
  mutate(after = lag(promo, 1, default = 0) + lag(promo, 2, default = 0) + lag(promo, 3, default = 0),
         keep = promo == 0 & after == 0) %>% ungroup()

# first version: rows put in time order, lags and baseline without care
b <- wide %>% arrange(week) %>%
  mutate(post1 = lag(focal_promo, 1, default = 0),
         post2 = lag(focal_promo, 2, default = 0),
         post3 = lag(focal_promo, 3, default = 0),
         post4 = lag(focal_promo, 4, default = 0),
         post5 = lag(focal_promo, 5, default = 0))
focal <- focal %>% group_by(store) %>%
  mutate(base_runmed = as.numeric(runmed(ifelse(keep, units, NA), 9))) %>% ungroup()
```

The corrected version sorts by store and week, builds the lags within each store, and takes, for each week, the median of the clean weeks no more than four weeks away:

```r
a <- wide %>% arrange(store, week) %>% group_by(store) %>%
  mutate(post1 = lag(focal_promo, 1, default = 0),
         post2 = lag(focal_promo, 2, default = 0),
         post3 = lag(focal_promo, 3, default = 0),
         post4 = lag(focal_promo, 4, default = 0),
         post5 = lag(focal_promo, 5, default = 0)) %>% ungroup()
focal <- focal %>% group_by(store) %>%
  mutate(base_centered = sapply(week, function(w)
    median(units[abs(week - w) <= 4 & keep]))) %>% ungroup()

# both versions side by side, next to the truth
rhs <- paste("~ focal_promo + post1 + post2 + post3 + post4 + post5",
             "+ promo_Driftwood + promo_Alder_Hill + factor(store)")
terms <- c("focal_promo", "post1", "post2", "post3", "post4", "post5")
n_ev <- sum(focal$promo)
summ <- function(df) {
  f <- coef(lm(as.formula(paste("units_Cindervale", rhs)), data = df))[terms]
  k <- coef(lm(as.formula(paste("category", rhs)), data = df))[terms]
  c(lift_per_promotion = f[[1]], dip_five_weeks = sum(f[-1]),
    net_per_promotion = sum(f), category_net_all = sum(k) * n_ev)
}
out <- data.frame(r_corrected = summ(a), r_first_version = summ(b),
                  truth = c(NA, NA, tv[["focal_net"]] / n_ev, tv[["expansion"]]))
print(round(out, 1))
pw <- focal$promo == 1
cat("\nBump, centered median of clean weeks:", round(sum((focal$units - focal$base_centered)[pw])), "\n")
cat("Bump, runmed() on the masked weeks:", round(sum((focal$units - focal$base_runmed)[pw])), "\n")
cat("True gross bump:", tv[["gross_bump"]], "\n")
```

Running the translation, which fits the regressions with both versions of the lags and computes the baseline both ways, prints:

```text
                   r_corrected r_first_version  truth
lift_per_promotion       128.6           130.8     NA
dip_five_weeks           -15.0            -1.8     NA
net_per_promotion        113.6           129.0  105.7
category_net_all        6263.1         10405.5 3856.0

Bump, centered median of clean weeks: 13502
Bump, runmed() on the masked weeks: 13552
True gross bump: 13173
```

**Table 14.8.** The promotion analysis in Python and R, compared with the truth

| Quantity | Python | R, lags within store | R, first version | Truth |
|---|---|---|---|---|
| Lift per promotion (bags) | 128.6 | 128.6 | 130.8 | not defined |
| Five-week dip per promotion | -15.0 | -15.0 | -1.8 | not defined |
| Net gain per promotion | 113.6 | 113.6 | 129.0 | 105.7 |
| Category gain, all promotions | 6,263 | 6,263 | 10,406 | 3,856 |
| Bump, centered median baseline | 13,502 | 13,502 |  | 13,173 |
| Bump, runmed() on masked weeks |  |  | 13,552 | 13,173 |

The corrected translation matches the Python results exactly, coefficient for coefficient: the data, the lags, and the least-squares fits are the same in both languages, and nothing random separates them. The first version ran without an error and produced results that look reasonable, but its lag columns are wrong. It is a third version of the lag-across-units error that Chapters 2 and 3 met, here caused by sorting on week with no grouping by store. In a table sorted by week, the row before store 3's week 40 is store 2's week 40, so `post1` for one store holds another store's promotion in the same week. The lags become noise, the dip almost disappears, and the net gain per promotion rises to 129 bags, overstating the truth by more than 20 percent. The category gain rises to about 10,400 bags, almost three times the true expansion. Both errors push the results in the direction a brand manager would like.

The baseline has a second trap. Asked to leave the promotion weeks and the three weeks after each out of the median, the first version marked those weeks as missing and passed the column to `runmed()`. That function does not skip missing values. By default it replaces them with very large positive and negative numbers, alternating, and then takes the running medians, so the excluded weeks still push each median up or down. It gives no warning. Here the large values partly cancel, and the bump comes out at 13,552 bags, close to the 13,502 from the intended rule; with other data the gap could be much larger. The corrected version states the rule directly: for each week, the median of the clean weeks no more than four weeks away, which is what the Python code computed with a centered window over the masked weeks.

The lesson from both problems is that when an analysis depends on row order or on missing values, their handling has to be checked, not assumed. Print a few rows of the lag columns for one store, sort by store and week and group by store before any `lag()`, and find out what a function does with missing values before trusting its output.
