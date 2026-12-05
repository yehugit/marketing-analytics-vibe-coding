# Chapter 1 prompts (Python first)

## Setup
Using Python, I am starting a project that will read CSV files, combine and summarize tables, and draw charts. Tell me which packages your code will need, give me one line that installs any I do not have, and start each notebook with the lines that load them.

## Five operations fragment
Read sales.csv and keep the sales from 2025 on. Attach each store's region from the store file, total revenue by region, and fit a model of revenue on price and month.

## First request (contains the framing error)
I have two files. tallgrass_sales.csv has daily revenue by store, and tallgrass_stores.csv gives each store's region. Revenue in the first quarter of 2026 was much lower than in the fourth quarter of 2025. Why did revenue drop? Break it down by region. Write the Python code.

## Revised request
Compare the first quarter of 2026 with the first quarter of 2025, not with the fourth quarter. Before computing any change, report for each region and year both the number of rows and the number of rows with revenue recorded, and list every store that has missing revenue, with the first and last date missing. Then compute the change in revenue like for like: if a store is missing a day in either year, drop that calendar day for that store in both years.

## Two methods side by side
For each region, compute the change in first-quarter revenue from 2025 to 2026 in two ways and print them side by side. First, average revenue per store-day that has revenue recorded. Second, like for like: drop every store-day that is missing in either year from both years, then compare total revenue.

## Translation
Translate ch01_main.py into R. Keep the same steps, the same column names, and the same output.
