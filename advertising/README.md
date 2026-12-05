# Chapter 13: Is the Advertising Working?

Run everything from this folder (the chapter folder); all paths are relative to it (data/..., figures/...). Mossgrove Coffee is a fictional company; all data are simulated.

The chapter is Python first. `python3 python/ch13_main.py` runs every analysis in the chapter body, in order, and writes figures/fig13_2_roi_simulation_py.png, fig13_3_schedules_py.png, fig13_4_response_py.png, fig13_5_sse_by_lambda_py.png and fig13_7_geo_py.png (the images in the book). `python3 python/ch13_longrun.py` runs the section "Short-Run Bumps and Long-Run Shifts" on data/mossgrove_monthly.csv (120 months of seasonally adjusted sales and ad spending, $ thousands) and writes figures/fig13_6_longrun_py.png; data/longrun_truth.csv holds the true cumulative response the section prints; `Rscript ch13_longrun.R` is its R translation (base R plus tseries for the unit root test). `python3 python/ch13_signal.py` runs the section "Measuring When Tracking Fails" and writes figures/fig13_10_signal_loss_py.png (Figure 13.10): data/platform_report.csv (eight weeks of spend, clicks, and tracked conversions by channel and device), data/site_orders.csv (Mossgrove's own visits and orders by device), data/geo_social_holdout.csv (40 regions in 20 matched pairs, social ads off in one region of each pair for six weeks), and data/signal_truth.csv (true cost per incremental order by channel).  `Rscript ch13_same_analysis_in_r.R` is the R translation used in the section "Same Analysis in R" (carryover estimation, break-even search, Monte Carlo, and the repeated geographic test). The R scripts below are the original R versions; they are kept for reference. Do not rerun ch03_simulate.R: it rewrites the data files. ch13_geo.R also rewrites data/geo_full_test.csv and data/geo_small_test.csv, but it now reproduces them byte for byte, including the pair and drift columns.

Data columns added for the Python-first version: data/geo_full_test.csv gains `pair` (the matched pair, 1 to 20, formed by ranking markets on pre-period sales as ch13_geo.R does) and `drift` (each market's multiplicative drift from the pre-period into the test period, exactly the `trend` that ch13_geo.R draws with seed 1313; the repeated tests in Python and R hold it fixed, as ch13_geo.R does); data/touch_data.csv is the visitor-level touch file that ch13_attribution.R builds in memory (visitor, five channel indicators, ordered).

| Script | Book section | What it does |
|---|---|---|
| ch03_simulate.R | 3.7, 3.8 | Generates data/ (weekly sales and spending; media plan, agency copy, price table) |
| ch03_funnel.R | 3.4, 3.5 | Campaign return, compounding, Monte Carlo simulation, break-even values; figures/fig3_roi_simulation.png |
| ch03_schedules.R | 3.6 | Blitz, pulsing, and even schedules; figures/fig3_schedules.png |
| ch03_adstock_estimate.R | 3.7 | Grid search for the carryover rate, with and without the holiday term; figures/fig3_sse_by_lambda.png |
| ch03_media_plan.R | 3.8 | Prices the media plan; shows the default-of-zero error and the join check |
| ch03_adstock_estimate.py | 3.9 | Python translations (faithful and two divergent versions) and brentq() break-even |
| ch13_response.R | How Sales Respond to Spending | Regional test with random spend levels; straight line versus S-shaped (ADBUDG) fit; best budget; calibration from judgments; figures/fig13_response.png |
| ch13_auction.R | Bidding for Search Ads | Generalized second-price auction for one keyword; Mossgrove's profit by bid; effect of quality score |
| ch13_programmatic.R | Buying Display Ads by Machine | Effective cost per thousand impressions after viewability, invalid traffic, and audience (Table 13.1) |
| ch13_geo.R | Geographic Experiments | Two-versus-two test versus a 40-market matched test; repeated simulations; figures/fig13_geo.png |
| ch13_attribution.R | Dividing Credit Among Channels | Last-click, first-click, linear, position-based, and Shapley attribution versus true incremental orders (Table 13.2); budget-shift error |
| ch13_longrun.R | Short-Run Bumps and Long-Run Shifts | Level regression versus unit root tests, vector autoregression in growth rates, Granger tests, cumulative impulse response against the truth, profit of a sustained budget rise |

Section numbers in the table above refer to the old Excel-based numbering for the first six scripts; the chapter is now Chapter 13 and its sections are unnumbered.
