# Chapter 12 online section: Learning and Personalizing Prices

An online seller can change a price in seconds, show different prices to different visitors, and observe the response within days. **Dynamic pricing** uses that speed to adjust prices to demand as it changes. Two of its uses raise questions this chapter has prepared for: learning the demand curve while selling, and charging different customers different prices.

## Learning While Earning

A seller that does not know its demand curve faces a dilemma. To earn the most this week, it should charge its best estimate of the profit-maximizing price. To learn the curve, it needs prices that vary, because a regression cannot estimate a slope from a price that never changes. A policy that always charges the current best guess tends to settle on one price, and once prices stop varying the estimate stops improving. If the guess happens to be wrong when that happens, it stays wrong. This is the problem of **incomplete learning**, and den Boer and Zwart (2014) show that deliberately keeping some variation in the price, an amount that shrinks as evidence accumulates, avoids it.

An online candle shop illustrates the dilemma. Its true weekly demand is 500 - 12P candles, with considerable week-to-week noise, and each candle costs $10, so the best price is $25.83. The shop starts with two weeks of sales at $30 and $31. Each week after that, it refits a linear demand curve to all its data and charges the price that curve says is best. A second version does the same but alternates between $2 above and $2 below that price. The code below runs each policy for two years, 1,000 times with different noise, and reports how often the final best guess is more than $2 from the truth.

> **Prompt**
>
> Compare two pricing policies for a candle shop whose true weekly demand is 500 - 12P candles plus noise with a standard deviation of 40, at a cost of $10 a candle. Start with two weeks at $30 and $31. Each week, refit a straight-line demand curve to all the data so far and charge the price it says is best, kept between $15 and $40; in the second policy, alternate between $2 above and $2 below that price. Run each policy for 104 weeks, 1,000 times. Report the median estimated slope, how often the final best guess is more than $2 off, the median profit lost over the two years, and the average loss next year at the final guess.

The assistant replies with code like this:

```python
a, b, cost, sd_e = 500, 12, 10, 40               # true weekly demand q = a - b p + noise
true_best = (a / b + cost) / 2
def true_profit(p):
    return (p - cost) * (a - b * p)
print(f"TRUE best price ${true_best:.2f}, weekly profit ${true_profit(true_best):.0f}")
def best_guess(p, q):
    slope = np.polyfit(p, q, 1)[0] if np.ptp(p) > 0 else np.nan   # straight-line fit
    ah = q.mean() - slope * p.mean(); bh = -slope
    est = (ah / bh + cost) / 2 if np.isfinite(bh) and bh > 0 else 30
    return min(max(est, 15), 40), bh             # keep prices between $15 and $40
def run(explore, seed, weeks=104):
    rng = np.random.default_rng(seed)
    p = np.array([30.0, 31.0])                   # two opening weeks
    q = a - b * p + rng.normal(0, sd_e, 2)
    for t in range(3, weeks + 1):
        pt = best_guess(p, q)[0] + explore * (1 if t % 2 == 0 else -1)   # the only line that differs
        p = np.append(p, pt)
        q = np.append(q, a - b * pt + rng.normal(0, sd_e))
    g, bh = best_guess(p, q)
    return {"final_guess": g, "final_slope": bh,
            "regret": np.sum(true_profit(true_best) - true_profit(p)),
            "next_year": 52 * (true_profit(true_best) - true_profit(g))}
greedy = pd.DataFrame([run(0, 5000 + s) for s in range(1, 1001)])
varied = pd.DataFrame([run(2, 5000 + s) for s in range(1, 1001)])
def summ(m, lab):
    print(f"{lab:22s} median slope {m['final_slope'].median():.1f} (true 12); "
          f"best guess off by > $2 in {100 * (abs(m['final_guess'] - true_best) > 2).mean():.0f}% of runs; "
          f"median profit lost ${m['regret'].median():.0f}; mean loss next year at final guess ${m['next_year'].mean():.0f}")
summ(greedy, "Always the best guess:")
summ(varied, "Best guess +/- $2:")
```

Running it prints:

```text
TRUE best price $25.83, weekly profit $3008
Always the best guess: median slope 11.0 (true 12); best guess off by > $2 in 48% of runs; median profit lost $6146; mean loss next year at final guess $4627
Best guess +/- $2:     median slope 12.1 (true 12); best guess off by > $2 in 7% of runs; median profit lost $8277; mean loss next year at final guess $746
```

The policy that always charges its best guess loses less money during the two years, $6,146 against $8,277, because it never deliberately charges a worse price. But after two years its guess is more than $2 off in almost half the runs, and in the following year that error costs an average of $4,627, against $746 for the policy that kept varying its price. Varying prices is an investment: it costs a little now and pays back in a better price later. The longer the seller expects to keep selling, the more it is worth. Chapter 16 develops the same trade-off between learning and earning for experiments in general, under the name of multi-armed bandits.

The check that would have caught the problem is simple and belongs in any automated pricing system: plot the prices the system has charged. A price series that has stopped moving cannot be teaching the system anything about demand.

## Different Prices for Different Customers

Charging different customers different prices for the same product is **price discrimination**. Economists distinguish three forms. In the first, each customer pays a price tailored to that customer's own willingness to pay. In the second, customers choose among options, such as quantity discounts or versions of a product, and sort themselves by the choice. In the third, the seller sets different prices for identifiable groups, such as students, new customers, or regions. Coupons, student prices, and introductory offers are all price discrimination, and most are uncontroversial.

The candle shop's data distinguish new visitors from returning customers, and the returning customers are less price-sensitive. If the two groups can be charged different prices:

> **Prompt**
>
> New visitors' weekly demand is 320 - 9P candles and returning customers' is 230 - 4P, at a cost of $10 a candle. Find the best price and weekly profit for each group if they can be charged separately, and compare the total with the best single price for everyone.

The assistant replies with code like this:

```python
seg = pd.DataFrame({"segment": ["new visitors", "returning customers"], "a": [320, 230], "b": [9, 4]})
# best price for linear demand: (a/b + cost) / 2
seg["best_price"] = (seg["a"] / seg["b"] + cost) / 2
seg["profit"] = (seg["best_price"] - cost) * (seg["a"] - seg["b"] * seg["best_price"])
# one price for both groups, searched numerically
single = minimize_scalar(lambda p: -np.sum((p - cost) * np.maximum(seg["a"] - seg["b"] * p, 0)),
                         bounds=(10, 60), method="bounded")
print(seg.round(2).to_string(index=False))
print(f"One price for everyone: ${single.x:.2f}, weekly profit ${-single.fun:.0f}; "
      f"separate prices: ${seg['profit'].sum():.0f} (+{100 * (seg['profit'].sum() / -single.fun - 1):.1f}%)")
```

Running it prints:

```text
            segment   a  b  best_price  profit
       new visitors 320  9       22.78 1469.44
returning customers 230  4       33.75 2256.25
One price for everyone: $26.15, weekly profit $3392; separate prices: $3726 (+9.8%)
```

Separate prices raise weekly profit by about 10 percent, under the markup rule of earlier in the chapter applied to each group. The calculation assumes the groups cannot move between prices. In practice a returning customer who sees a lower price offered to new visitors can clear the browser's cookies or open a new account, and some will. The profit gain is therefore an upper bound.

The larger constraints are legal and social. In the United States, the Robinson-Patman Act limits price discrimination between business buyers of the same goods, and laws against discrimination rule out prices based on protected characteristics such as race or sex, including through variables that stand in for them. New York's Algorithmic Pricing Disclosure Act, in effect since November 2025, requires sellers that set a price using a consumer's personal data to say so on or near the price, in the words "THIS PRICE WAS SET BY AN ALGORITHM USING YOUR PERSONAL DATA" (Jones Day 2025).

Customers also judge prices as fair or unfair, and the judgments affect what they buy. In a survey by Kahneman, Knetsch and Thaler (1986), most respondents considered it unfair for a hardware store to raise the price of snow shovels the morning after a snowstorm, but fair to pass on an increase in its own costs. Prices that track a customer's personal circumstances tend to be judged the way the snow shovels were. Amazon learned this in September 2000, when customers discovered that the same DVDs carried different discounts for different shoppers. The company said the discounts had been assigned at random in a five-day test of 68 titles, refunded the difference to 6,896 customers, and said it had never tested prices based on customer demographics and never would (Amazon.com 2000). A pricing analysis that reports only the profit from personalized prices leaves out a cost that can exceed the gain.

> **What This Analysis Cannot Tell You**
>
> The models in this section treat customers' and rivals' behavior as fixed rules. Customers who learn that prices vary change how they shop: they wait for discounts, compare accounts, and complain in public. Rivals who see a competitor's algorithm cut prices may let their own algorithms follow. None of that appears in a demand curve estimated from last year's data, and none of it can be estimated without watching it happen.
