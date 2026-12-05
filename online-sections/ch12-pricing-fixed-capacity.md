# Chapter 12 online section: Pricing Fixed Capacity

A hotel room, an airline seat, or a concert ticket has two features that change the pricing problem. Capacity is fixed in the short run, and an unsold unit is worth nothing once the night, flight, or show has passed. The cost of serving one more customer is close to zero, so the question is not how to cover costs but how to divide a fixed stock among customers who will pay different amounts. **Revenue management** is the set of methods for that division: setting several prices for the same unit, deciding how many units to sell at each, and adjusting as bookings arrive.

The difficulty is timing. In many markets, price-sensitive customers book early and less price-sensitive customers book late. A hotel that sells every room at its discount rate to early bookers has nothing left for the business traveler who would have paid twice as much the week before. A hotel that holds back too many rooms for late bookers may leave them empty. The decision variable is the **protection level**: how many rooms to hold back for the higher rate. Its complement, the number of rooms open at the discount rate, is the **booking limit**.

## Littlewood's Rule

Ken Littlewood, working on airline seat inventory in 1972, gave the answer for two prices (Littlewood 2005). Consider the last room protected for the full rate. Holding it back earns the full rate if full-rate demand exceeds the number of rooms protected, and nothing otherwise. Selling it at the discount rate earns the discount rate for sure. Protect another room as long as the expected full-rate revenue is higher:

```latex
P(D_{\text{full}} > y) \geq \frac{r_{\text{discount}}}{r_{\text{full}}}
```

The best protection level y is the point where the probability of selling the protected room equals the ratio of the two rates. The rule needs only the two rates and a forecast of the distribution of full-rate demand. Everything therefore rests on that forecast.

## Harrowgate Inn's Forecast

Harrowgate Inn has 120 rooms, a discount rate of $95 that books weeks ahead, and a full rate of $210 that books in the final days. Last year it protected 50 rooms each night for full-rate guests and sold the rest at the discount rate, which always found buyers. The file harrowgate_nights.csv has one row per night: discount rooms sold, full-rate rooms sold, and whether the hotel sold out.

> **Prompt**
>
> harrowgate_nights.csv has last year's nightly sales by rate. The discount rate is $95 and the full rate is $210. Estimate the mean and standard deviation of full-rate demand, apply Littlewood's rule assuming normal demand, and report the number of rooms to protect for full-rate guests.

```python
hist = pd.read_csv("data/harrowgate_nights.csv")
full_sold = hist["full_sold"]
r_disc, r_full, rooms = 95, 210, 120
ratio = r_disc / r_full
def littlewood(mu, s):
    return norm.ppf(1 - ratio, mu, s)
y_naive = littlewood(full_sold.mean(), full_sold.std())
print(f"Nights sold out: {hist['sold_out'].sum()} of {len(hist)}")
print(f"Mean full-rate rooms sold: {full_sold.mean():.1f} (sd {full_sold.std():.1f})")
print(f"Fare ratio {ratio:.3f}; protection from bookings: {y_naive:.1f} rooms")
```

Running it prints:

```text
Nights sold out: 247 of 365
Mean full-rate rooms sold: 47.4 (sd 5.2)
Fare ratio 0.452; protection from bookings: 48.0 rooms
```

The assistant recommended protecting 48 rooms, two fewer than last year, and noted that full-rate demand looked stable from night to night.

> **What Went Wrong**
>
> The file records rooms sold, not rooms wanted. With 50 rooms protected, the hotel could never sell more than 50 at the full rate, and it sold out on 247 of 365 nights. On those nights some full-rate guests were turned away, and their demand never reached the data. Rooms sold is a **censored** measure of demand: it equals demand when the hotel had rooms left and understates it when the hotel was full.
>
> Treating sales as demand biases the forecast down, and it also makes demand look far steadier than it is, since every busy night is cut off at the same ceiling. The rule then protects too few rooms. Repeated each year, the error feeds on itself: fewer protected rooms mean fewer full-rate sales, which mean a lower forecast and fewer protected rooms. Revenue managers call this the **spiral down**. In the simulation, protection set from bookings falls from 50 to 48, 47, 46, and 45 over four years.
>
> The simulation behind those numbers repeats the habit for four years on the true demand:
>
> ```python
> # true demand: full rate mean 55, sd 12; discount demand ample
> y_sp = 50
> for yr in range(1, 5):
>     rg = np.random.default_rng(1300 + yr)
>     full_d = np.maximum(0, np.round(rg.normal(55, 12, 365)))
>     disc_d = np.maximum(0, np.round(rg.normal(110, 15, 365)))
>     sold = np.minimum(full_d, rooms - np.minimum(disc_d, rooms - round(y_sp)))   # full-rate rooms sold
>     y_sp = littlewood(sold.mean(), sold.std(ddof=1))
>     print(f"Year {yr}: protection set from bookings = {y_sp:.0f}")
> ```
>
> ```text
> Year 1: protection set from bookings = 48
> Year 2: protection set from bookings = 47
> Year 3: protection set from bookings = 46
> Year 4: protection set from bookings = 45
> ```

The file shows the ceiling plainly (Figure 12.5).

```python
hist.set_index("night").loc[[4, 9, 1, 2]]
```

| night | discount_sold | full_sold | sold_out |
|---|---|---|---|
| 4 | 70 | 29 | False |
| 9 | 70 | 41 | False |
| 1 | 70 | 50 | True |
| 2 | 70 | 50 | True |

[Figure 12.5: Four nights from harrowgate_nights.csv. Every sold-out night records exactly 50 full-rate rooms, the number protected. From pricing/python/ch12_main.py]

All 247 sold-out nights record exactly 50 full-rate rooms, the protection level, while the 118 open nights average 41.8. A column whose maximum equals a known capacity, with many rows sitting at it, is a ceiling, not a measurement. Asking an assistant for each column's maximum and the number of rows at that maximum takes one sentence and reveals the problem before any forecast is built.

The repair uses what the hotel does know about a sold-out night: full-rate demand was at least the number of rooms sold. A **censored likelihood** counts each open night by the probability of its exact sales and each sold-out night by the probability that demand reached at least its sales.

> **Prompt**
>
> On sold-out nights, full-rate demand was at least the number of full-rate rooms sold, not equal to it. Estimate the mean and standard deviation of full-rate demand with those nights treated that way, and apply Littlewood's rule again. Then compare revenue per night from protecting 50 rooms, the level from bookings, the new level, and the level from true demand (mean 55, sd 12), over 20,000 simulated nights, and report the yearly gap between the bookings level and the new one.

The assistant replies with code like this:

```python
def negll(par):
    m, s = par[0], np.exp(par[1])
    open_ = ~hist["sold_out"]
    return -(norm.logpdf(full_sold[open_], m, s).sum() +
             norm.logsf(full_sold[~open_], m, s).sum())
est = minimize(negll, x0=[full_sold.mean(), np.log(full_sold.std())], method="Nelder-Mead")
mu_hat, sd_hat = est.x[0], np.exp(est.x[1])
y_cens = littlewood(mu_hat, sd_hat)
print(f"Censored estimate: mean {mu_hat:.1f}, sd {sd_hat:.1f}; protection {y_cens:.1f} rooms")
print(f"TRUE: mean 55, sd 12; protection {littlewood(55, 12):.1f} rooms")

# revenue per night under each protection level, on 20,000 nights of true demand
rng = np.random.default_rng(1299)
fd = np.maximum(0, np.round(rng.normal(55, 12, 20000)))     # full-rate demand
dd = np.maximum(0, np.round(rng.normal(110, 15, 20000)))    # discount demand, ample
def revenue(y):
    y = round(y)
    ds = np.minimum(dd, rooms - y)                           # discount rooms sold
    fs = np.minimum(fd, rooms - ds)                          # full-rate rooms sold
    return np.mean(r_disc * ds + r_full * fs)
levels = {"old rule (50)": 50, "from bookings": y_naive,
          "censored estimate": y_cens, "true demand": littlewood(55, 12)}
for lab, y in levels.items():
    print(f"{lab:18s} protect {round(y):3d}  revenue per night ${revenue(y):.0f}")
print(f"Gap from bookings vs censored, per year: ${365 * (revenue(y_cens) - revenue(y_naive)):.0f}")
```

Running it prints:

```text
Censored estimate: mean 55.5, sd 12.2; protection 56.9 rooms
TRUE: mean 55, sd 12; protection 56.4 rooms
old rule (50)      protect  50  revenue per night $16582
from bookings      protect  48  revenue per night $16482
censored estimate  protect  57  revenue per night $16730
true demand        protect  56  revenue per night $16729
Gap from bookings vs censored, per year: $90453
```

The censored estimate recovers the true mean and spread, and its protection level of 57 rooms earns within $1 a night of the best possible. The forecast from bookings costs about $248 a night, or $90,000 a year, against the censored estimate. A better source still is a record of the requests the hotel turned away. Many reservation systems log them, and the first question for any revenue management analysis is whether they do.

## Overbooking

Some guests with reservations never arrive. If 8 percent of booked guests are no-shows, a hotel that accepts exactly 120 bookings expects about ten empty rooms a night. **Overbooking** accepts more reservations than rooms and accepts the risk of turning away, or walking, a guest who does show up, at a cost of a room elsewhere and goodwill. The best number of extra bookings balances the revenue from filled no-show rooms against that cost. Assuming each occupied room earns $210, each walked guest costs $350, and each booked guest shows independently with probability 0.92:

> **Prompt**
>
> Find the number of bookings beyond our 120 rooms that maximizes expected profit, if each occupied room earns $210, each walked guest costs $350, and each booked guest shows up independently with probability 0.92. Show expected profit for several numbers of extra bookings and report the best.

The assistant replies with code like this:

```python
show_p, walk_cost = 0.92, 350
ob = pd.DataFrame({"extra": range(16)})
def exp_profit(k):
    booked = 120 + k
    shows = np.arange(booked + 1)
    pr = binom.pmf(shows, booked, show_p)          # chance of each number of arrivals
    return np.sum(pr * (210 * np.minimum(shows, 120) - walk_cost * np.maximum(shows - 120, 0)))
ob["exp_profit"] = ob["extra"].apply(exp_profit).round(2)
print(ob[ob["extra"].isin([0, 4, 6, 8, 10, 12])].to_string(index=False))
print("Best number of extra bookings:", ob.loc[ob["exp_profit"].idxmax(), "extra"])
```

Running it prints:

```text
 extra  exp_profit
     0    23184.00
     4    23950.36
     6    24292.62
     8    24519.37
    10    24540.84
    12    24321.96
Best number of extra bookings: 9
```

Nine extra bookings add about $1,380 a night in expected revenue. Independence is the assumption to check: a canceled conference or a snowstorm makes no-shows arrive together, and a rule tuned to independent no-shows will walk many guests on exactly those nights.
