# Chapter 13 online section: Prices That Change with the Medium

Most media plans mix media, and each medium charges its own price per thousand exposures: a day on a social feed costs something different from a day on a short-video app or a podcast, so each day's cost depends on where the ad ran. Many business rules work this way, with a value that changes by case: commissions that vary by product line, shipping that varies by zone, discounts that vary by order size. Code expresses such rules with **conditional logic**, which tests a condition and returns different values depending on the result.

Mossgrove's agency has proposed a four-month plan, from September through December, that assigns one medium to each day and states the exposures to buy, in thousands. The prices are $1.00 per thousand on the social feed, $2.00 on the short-video app, and $1.50 on podcasts.

> **Prompt**
>
> media_plan_agency.csv has one row per day with columns date, medium, and exposures_k (thousands of exposures). Add a column with each day's cost, using prices of $1.00 per thousand for "Social feed", $2.00 for "Short video", and $1.50 for "Podcast". Then summarize days, exposures, and cost by medium, add a running total of cost, and report the total cost of the plan.

A typical answer checks each row's medium against the three names in turn and, for a row that matches none of them, falls back on a price of zero:

```python
agency = pd.read_csv("data/media_plan_agency.csv")
conditions = [agency["medium"] == "Social feed",
              agency["medium"] == "Short video",
              agency["medium"] == "Podcast"]
agency["price_per_k"] = np.select(conditions, [1.00, 2.00, 1.50], default=0)
agency["cost"] = agency["exposures_k"] * agency["price_per_k"]
agency["running_total"] = agency["cost"].cumsum()
print(agency.groupby("medium").agg(days=("date", "size"), exposures_k=("exposures_k", "sum"),
                                   cost=("cost", "sum")))
print(f"Total cost: {agency['cost'].sum():,.0f}")
```

```text
             days  exposures_k    cost
medium
Podcast        31         1914  2871.0
Short Video     7          487     0.0
Short video    31         1860  3720.0
Social feed    53         3307  3307.0
Total cost: 9,898
```

> **What Went Wrong**
>
> The summary has four media, not three. Seven rows of the agency's file, typed by hand, spell the medium "Short Video" with a capital V. To the computer that is a different word, so none of the three conditions is true for those rows, and the fallback default=0 gives them a price of zero. The code ran without a warning and reported a total of $9,898. The plan actually costs $10,872: seven days and 487 thousand exposures, $974 of spending, vanished from the budget.
>
> The default value was a decision, made silently. A default of zero keeps totals adding up and hides every unmatched row. A safer request keeps the prices in a table and refuses to total until every row has found a price:
>
> > **Prompt**
> >
> > Put the three prices in their own table with one row per medium. Attach each day of the plan to its price, and before totaling anything, report how many days found no price. Then report the total cost.
>
> ```python
> prices = pd.read_csv("data/media_prices.csv")
> plan = pd.read_csv("data/media_plan_agency.csv")
> joined = plan.merge(prices, on="medium", how="left")
> joined["cost"] = joined["exposures_k"] * joined["price_per_k"]
> print("Rows with no matching price:", joined["price_per_k"].isna().sum())
> print("Total cost:", joined["cost"].sum())
> print("Total cost, missing values not skipped:", joined["cost"].sum(skipna=False))
> ```
>
> ```text
> Rows with no matching price: 7
> Total cost: 9898.0
> Total cost, missing values not skipped: nan
> ```
>
> The join leaves the unmatched rows without a price, a missing value, NaN in Python. A missing value is the honest answer, but the default sum skips missing values, so the plain total returns $9,898 again and hides the same seven rows. Only a sum told not to skip them returns a missing total instead of a misleading number. Nothing in the output warns that rows were skipped, and filling the gaps with zero hides them just as well. The fix is to correct the data, here by making the spelling consistent, and to keep the check that every row matched.

Three habits generalize from this example. First, keep rules in data, not in code. A price table can be updated in one place and inspected by anyone, while prices typed into the code must be hunted down and edited there. Second, choose defaults deliberately. A default exists for cases you did not anticipate, and unanticipated cases are exactly the ones you want to hear about. Make the default produce something that cannot be missed, such as a missing value or an error, and look at every row that triggers it. Third, treat a column of labels as a category and list its distinct values with their counts before applying any rule to it, as Chapter 2 recommended. "Short Video" would have shown up as a fourth medium before a single cost was computed.

```text

```
