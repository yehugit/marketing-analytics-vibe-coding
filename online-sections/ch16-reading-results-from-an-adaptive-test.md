# Chapter 16 online section: Reading Results from an Adaptive Test

A bandit is built to find and exploit the best version. It is not built to measure it, and two kinds of error follow when its averages are read as if they came from an ordinary test.

The first affects every test that picks a winner, adaptive or not. It is the winner's curse from the section on many tests at once: the version chosen as best tends to show an observed result above its true value, because the choice favors whichever version was lucky as well as good. Across the 500 runs of the equal-split banner test, the winning headline's observed click rate exceeded its true rate by 0.11 points on average, and its reported lead over the runner-up was 0.21 points when the true gap between those two headlines averaged 0.13. Under Thompson sampling the reported lead was 0.24 points against a true 0.18. A lead reported straight from the winner's average overstates the gain from switching, by roughly a third to two thirds in these runs.

The second error is specific to adaptive designs. A version that starts unluckily loses traffic and is rarely shown again, so its early bad luck is never corrected. In the Thompson run above, headline B's observed click rate was 3.07 percent, below its true 3.3 percent. B started unluckily, at 2.79 percent over its first 1,076 views, and was shown only 3,743 times in all. Averaged over 500 runs, the headlines that did not win were understated by 0.20 points under epsilon-greedy and 0.23 points under Thompson sampling, against 0.04 points under the equal split. Comparing the winner with a loser therefore exaggerates the gap from both sides.

The damage grows when the response itself changes while traffic is shifting. Cobblemere's second test pitted its current banner, A, against a new one, B, during the run-up to the holidays, when every shopper became more likely to click. The base click rate rose from 3.0 to 5.0 percent over 30 batches of 2,000 views, with banner B adding 0.3 points throughout. Thompson sampling shifted traffic toward B quickly, keeping at least 5 percent on each banner.

> **Prompt**
>
> The file data/banner_season.csv records Cobblemere's adaptive test of banners A and B: one row per view, with the batch, the banner shown, whether the viewer clicked, and the probability that the view was assigned to B. Estimate how much banner B raises the click rate.

The assistant looked at how traffic was split and compared the two banners' overall click rates:

```python
d = pd.read_csv("data/banner_season.csv")
alloc = d.groupby("batch")["pB"].first()
print("Share of traffic to B in batches 1, 10, 20, 30:", alloc[[1, 10, 20, 30]].round(3).tolist())
print(f"Rates: A {100 * d.y[d.arm == 0].mean():.2f}  B {100 * d.y[d.arm == 1].mean():.2f}")
```

It prints:

```text
Share of traffic to B in batches 1, 10, 20, 30: [0.496, 0.95, 0.95, 0.95]
Rates: A 3.50  B 4.35
```

> **What Went Wrong**
>
> The assistant compared the two banners' overall click rates and reported that B raised clicks from 3.50 to 4.35 percent, a lift of 0.85 points or 24 percent, and the marketing team built its holiday forecast on that figure. The true lift was 0.30 points. The code was correct; the comparison was not. After the tenth batch, 95 percent of views went to banner B, and those were also the weeks when every shopper clicked more: the overall click rate rose from 3.52 percent in the first ten batches to 4.84 percent in the last ten. Banner B's average was drawn mostly from the high season and banner A's mostly from the early weeks, so the comparison credited B with the season. Nothing in the output flagged it. The giveaway is the assignment probability column, which changes from batch to batch: whenever the chance of receiving a version changes over time, a simple difference in averages compares different periods, not different versions.
>
> The season shows in one line:
>
> ```python
> print(f"Click rate in batches 1-10 and 21-30: {100 * d.y[d.batch <= 10].mean():.2f} "
>       f"{100 * d.y[d.batch > 20].mean():.2f}")
> ```
>
> ```text
> Click rate in batches 1-10 and 21-30: 3.52 4.84
> ```
>
> The fix uses the assignment probabilities the bandit recorded. **Inverse-probability weighting** weights each view by one over the probability that it received the banner it did, so the rarely shown banner's views in each period count for as much as the common banner's views. An alternative is to compare the banners within each batch, where both faced the same season, and average those differences. Both are possible only because the design never let either banner's probability fall to zero.

> **Prompt**
>
> Estimate the lift again two ways: weight each view by one over the probability that it received the banner it did, and compare the banners within each batch and average the differences. Show both next to the simple comparison.

The weighted estimate takes three lines inside estimates(), which also computes the within-batch comparison:

```python
def estimates(d):
    naive = d.y[d.arm == 1].mean() - d.y[d.arm == 0].mean()
    w1 = d.arm / d.pB                      # banner B views
    w0 = (1 - d.arm) / (1 - d.pB)          # banner A views
    ipw = (w1 * d.y).sum() / w1.sum() - (w0 * d.y).sum() / w0.sum()
    by = d.groupby("batch").apply(lambda b: pd.Series(
        {"diff": b.y[b.arm == 1].mean() - b.y[b.arm == 0].mean(), "n": len(b)}))
    within = (by["diff"] * by["n"]).sum() / by["n"].sum()
    return pd.Series({"naive": naive, "ipw": ipw, "within_batch": within})


e = estimates(d)
print(f"Estimated lift (points): naive {100 * e.naive:.2f}  IPW {100 * e.ipw:.2f}  "
      f"within-batch {100 * e.within_batch:.2f}  true 0.30")
```

```text
Estimated lift (points): naive 0.85  IPW 0.38  within-batch 0.40  true 0.30
```

Both corrected estimates land close to the truth. One run can be lucky, so the simulation repeated the whole season 300 times. The naive difference averaged 0.71 points, more than twice the true lift, while the weighted and within-batch estimates both averaged 0.28, close to the true 0.30. Their spread, however, was wide: a standard deviation of 0.32 points across repetitions, larger than the effect itself. That is the price of earning while learning. A bandit that sends 95 percent of views to one banner leaves few views of the other, and an effect measured against so few is measured imprecisely. Ordinary confidence intervals computed from adaptive data can also be misleading; Hadad, Hirshberg, Zhan, Wager, and Athey (2021) develop intervals that remain valid.

Three habits follow. Record the assignment probability of every unit at the moment it was assigned; without it, no correction is possible. Keep a floor on every version's share, so that no probability reaches zero. And when the size of the effect matters, for a forecast, a business case, or a decision that will stand for years, follow a bandit with a short fixed test of the leading versions, or run a fixed test from the start.

The checks in this chapter fall into an order, shown in Figure 16.4. An assistant asked whether something worked goes straight to the last box. Each earlier box is a decision or a check that someone has to ask for, and every failure in this chapter came from skipping one of them.

```mermaid
flowchart LR
  A["Plan<br/>unit, outcome, size, looks"] --> B["Randomize<br/>record each probability"]
  B --> C["Check<br/>group sizes and balance"]
  C --> D["Read<br/>only at planned looks"]
  D --> E["Decide<br/>across the interval"]
```

[Figure 16.4: The steps of a trustworthy test, in order. Generated by experiments/figures/fig_16_test_steps.mmd]
