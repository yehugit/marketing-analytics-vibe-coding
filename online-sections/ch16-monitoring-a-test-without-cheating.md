# Chapter 16 online section: Monitoring a Test Without Cheating

The remedies just described are not compromises. They are the principled answer to a real business need: a test that is clearly winning, or clearly harming customers, should be allowed to stop. The rule that broke the opening test was not looking. It was looking with a threshold built for a single look.

A **group sequential design** fixes in advance how many times the test will be examined and sets a stricter boundary for each look, so that the chance of a false winner across all looks together stays at 5 percent. Two classic boundaries come from clinical trials, where stopping a harmful or clearly effective treatment early is an ethical duty. The **Pocock boundary** uses the same strict threshold at every look (Pocock 1977). For four weekly looks it requires a z-statistic above 2.36, which corresponds to a p-value below about 0.018 at each look. The **O'Brien-Fleming boundary** is very strict early and close to the ordinary threshold at the end (O'Brien and Fleming 1979). For four weekly looks its z thresholds are 4.05, 2.86, 2.34, and 2.02, or p-values of about 0.00005, 0.004, 0.019, and 0.043. A test analyzed this way rarely stops in the first week unless the effect is enormous, and its final look is nearly the same test it would have been without the earlier looks.

An **always-valid p-value** goes further and allows a look at any time, as often as the analyst likes. The method of Johari, Koomen, Pekelis, and Walsh (2017) compares the data with an average over plausible effect sizes and keeps a running record of the strongest evidence seen so far. Under the conditions it was derived for, the p-value it reports can be checked every hour and acted on whenever it falls below 0.05 while the false-winner rate stays at or below 5 percent. Conversion is a yes-or-no outcome, and the version here plugs each day's estimated conversion rates into a large-sample approximation, so its guarantee is approximate, as Johari and colleagues (2022) note. For this design, the evidence that it holds is the simulation below. The analyst must state one input in advance: how large an effect is plausible. Cobblemere's analyst set that spread at 0.4 points of conversion, about one-eighth of the base rate.

> **Prompt**
>
> Simulate 4,000 checkout tests with no true effect and 4,000 with a true lift of 0.2 points (base rate 3.2 percent, about 4,000 visitors per group per day, 28 days). For each, apply five rules: one test on day 28; daily looks stopping at p < 0.05; Pocock and O'Brien-Fleming boundaries at days 7, 14, 21, and 28; and an always-valid p-value checked daily. Report each rule's false-winner rate, its power, and the average day a real effect was found.

The always-valid p-value takes only a few lines. Here `diff` is the running difference in conversion rates and `s2` its estimated variance on each day. The rest of the block applies the five rules to the simulated tests:

```python
tau = 0.004   # plausible spread of the lift: 0.4 points


def msprt_p(diff, s2):
    lam = np.sqrt(s2 / (s2 + tau**2)) * np.exp(tau**2 * diff**2 / (2 * s2 * (s2 + tau**2)))
    return np.minimum.accumulate(np.minimum(1, 1 / lam), axis=-1)


looks = np.array([7, 14, 21, 28]) - 1
pocock_z = 2.361                                   # Pocock, 4 looks, two-sided 5%
obf_z = 2.024 * np.sqrt(4 / np.arange(1, 5))       # O'Brien-Fleming, 4 looks


def first_stop(hit, days_index=None):              # day of the first look that crossed, NaN if none
    idx = np.argmax(hit, axis=1)
    day = ((idx if days_index is None else days_index[idx]) + 1).astype(float)
    day[~hit.any(axis=1)] = np.nan
    return day


def monitor(lift, reps=4000, days=28, base=0.032):
    na = rng.poisson(4000, (reps, days)); nb = rng.poisson(4000, (reps, days))
    ya = rng.binomial(na, base); yb = rng.binomial(nb, base + lift)
    NA, NB, YA, YB = na.cumsum(1), nb.cumsum(1), ya.cumsum(1), yb.cumsum(1)
    pa, pb = YA / NA, YB / NB
    pooled = (YA + YB) / (NA + NB)
    z = (pb - pa) / np.sqrt(pooled * (1 - pooled) * (1 / NA + 1 / NB))
    p = 2 * stats.norm.sf(np.abs(z))
    return pd.DataFrame({
        "once_day28": np.where(p[:, 27] < 0.05, 28.0, np.nan),
        "daily_peek": first_stop(p < 0.05),
        "pocock_wk": first_stop(np.abs(z[:, looks]) > pocock_z, looks),
        "obf_wk": first_stop(np.abs(z[:, looks]) > obf_z, looks),
        "always_valid": first_stop(msprt_p(pb - pa, pa * (1 - pa) / NA + pb * (1 - pb) / NB) < 0.05)})


rng = np.random.default_rng(1606)
null_runs, alt_runs = monitor(0), monitor(0.002)
print(pd.DataFrame({"false_winners_pct": 100 * null_runs.notna().mean(),
                    "power_pct": 100 * alt_runs.notna().mean(),
                    "mean_stop_day_when_found": alt_runs.mean()}).round(2))
```

The running record makes the always-valid p-value easy to watch: it can only fall as evidence accumulates, never bounce back and forth around 0.05 the way the daily p-values in the opening did. That shape is a feature of the display, not the source of the guarantee, which comes from how the test is built and, for conversion data, is checked by simulation.

```text
              false_winners_pct  power_pct  mean_stop_day_when_found
once_day28                 4.88      75.42                     28.00
daily_peek                28.12      86.35                     10.10
pocock_wk                  4.58      67.90                     17.49
obf_wk                     4.95      74.58                     21.89
always_valid               1.78      42.18                     16.28
```

Table 16.1 restates the result. The daily peeking rule seems to have the most power, but only because it declares winners freely: more than a quarter of tests with no effect at all were stopped as winners. The three valid rules all hold false winners near or below 5 percent and differ in what they buy with it. The O'Brien-Fleming design keeps almost all the power of a single final test, 74.6 percent against 75.4, while letting a large effect stop the test early. The Pocock design stops a little sooner when it finds an effect but loses more power. The always-valid p-value gives the most freedom, a look at any moment, and pays for it: in this simulation it is conservative, holding false winners to 1.8 percent, and found the 0.2-point lift in only 42 percent of tests. Its power also depends on the plausible spread the analyst chose; a spread far larger or smaller than the true effect weakens it further.

**Table 16.****1****.** Five rules for monitoring a 28-day test, 4,000 simulated tests each. Power is the share of tests with a true lift of 0.2 points declared winners.

| Rule | False winners (no effect) | Power (lift of 0.2 points) | Average day a real effect was found |
|---|---|---|---|
| One test on day 28 | 4.9% | 75.4% | 28.0 |
| Daily looks at p < 0.05 | 28.1% | 86.4% | 10.1 |
| Pocock, weekly looks | 4.6% | 67.9% | 17.5 |
| O'Brien-Fleming, weekly looks | 5.0% | 74.6% | 21.9 |
| Always-valid p-value, daily looks | 1.8% | 42.2% | 16.3 |

Applied to the opening checkout test, the always-valid p-value never fell below 0.27 in 28 days. On day 6, when the ordinary p-value was about 0.02 and the team declared a winner, the always-valid p-value was 0.27. A team using it could have watched the dashboard every morning and would never have been tempted. The general point is that the schedule of looks is part of the design. Choose it before the test starts, write it into the test plan, and use the threshold that matches it.
