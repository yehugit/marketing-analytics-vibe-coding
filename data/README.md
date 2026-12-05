# Chapter 2: Understanding Data in Marketing

Quillmere Home & Garden is a fictional retailer; all data are simulated.
The chapter's main code is Python: python/ch02_main.py runs every block shown in the
chapter, top to bottom (python3 python/ch02_main.py, from this folder). It imports
python/fake_reviews_api.py, the simulated review platform. ch02_translation.R is the
condensed R translation used in the section "Same Analysis in R".

Open this folder in Visual Studio Code and run every script from it. Paths in the code are
relative to this folder (data/..., figures/...). The R scripts below remain the R versions of
each section:

- 01_read_inspect.R     Section "Reading and Inspecting Data"
- 02_clean.R            Section "Cleaning" (writes data/customers_clean.csv, data/orders_clean.csv)
- 03_summarize.R        Section "Counting and Summarizing by Group"
- 04_join.R             Section "Joining Tables"
- python/fig_2_1_satisfaction.py  Figure 2.1 as shown in the book (figures/fig_2_1_satisfaction_py.png)
- fig_2_1_satisfaction.R  Figure 2.1, earlier R version (figures/fig_2_1_satisfaction.png)
- python/ch02_translation.py  earlier pandas translation (superseded by python/ch02_main.py)
- exercises/            planted-error exercises 12 and 13, in Python (.py) and R (.R); run make_exercise_data.R first

Requires Python with pandas and numpy; R with dplyr, tidyr, readr, lubridate, ggplot2, purrr.

## Digital sources (added in the revision)
- 05_clickstream_analysis.R: sessions (reads data/web_events.csv), the timeout choice, gap table, behavioral bot flag.
- 06_api.R: a simulated reviews API (pagination, rate limit, renamed field); writes data/review_db.csv (the platform's
  stored reviews, seed 2063, served by python/fake_reviews_api.py) and data/reviews_from_api.csv.
- 07_consent.R: consent-based tracking versus the full record; weighting; seven-day cookies. Writes
  data/consent_visits.csv (the 60,000 simulated visits, seed 2074) so both languages use the same visitors.
- python/clickstream_sessions.py: an earlier pandas version of the session analysis that computes gaps down the
  whole table instead of within each visitor (kept for the comparison in "Same Analysis in R").
Run each script from this folder.
