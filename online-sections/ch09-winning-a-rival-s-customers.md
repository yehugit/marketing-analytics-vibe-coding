# Chapter 9 online section: Winning a Rival's Customers

In markets such as wireless service, banking, insurance, and subscriptions, customers shuttle among a few rivals. Every year some of a firm's customers defect and some of its rival's come over. An incentive to switch is an attempt to buy customers out of that traffic, and the firm needs to know how much it can offer before the deal loses money. These offers are made in the open. T-Mobile, for example, said in January 2014 that it would cover the early termination fees of customers switching from AT&T, Sprint, or Verizon, up to $350 per line and with conditions attached (T-Mobile US 2014).

A simple two-firm model follows two counts from year to year: the firm's customers and the rival's. Call L the chance that one of the firm's customers defects to the rival in a year, and J the chance that a rival's customer comes over to the firm. If N_t customers are with the firm and M_t with the rival in year t, then

```latex
N_{t+1} = (1-L)\,N_t + J\,M_t, \qquad M_{t+1} = L\,N_t + (1-J)\,M_t
```

In the retention model a lost customer never returns; here a customer who leaves can come back.

Suppose Wrenfield considers a one-time payment to 1,000 members of a rival book club who switch. Each year a Wrenfield member moves to the rival with probability 0.30, and a rival member moves to Wrenfield with probability 0.15. A member brings a $70 margin a year, received at the start of the year, and Wrenfield discounts at 10 percent.

Two features of the market complicate the evaluation. First, the payment goes to every switcher, including those who would have switched anyway: with J at 0.15, 150 of the 1,000 would join in the first year without any offer. Second, switching continues in both directions afterward. So the correct comparison sets two full scenarios side by side for the same 1,000 people: one with the payment and one without. The difference between their present values is the offer's **incremental value**, and the **break-even incentive** is the payment per targeted member at which that difference is zero.

> **Prompt**
>
> Project, over 20 years, how many of 1,000 targeted rival members are with Wrenfield each year if Wrenfield pays all of them to switch now, and if it pays no one (in which case 15 percent join in year 1 anyway). Use a leaving probability of 0.30 and a joining probability of 0.15. Value each scenario at $70 a member-year, start-of-year receipts, 10 percent discount rate, and find the payment per targeted member at which paying and not paying are worth the same.

The core of the answer is a loop that moves customers between the two firms each year:

```python
leave, join, m, i, years, n = 0.30, 0.15, 70, 0.10, 20, 1000

def project(N1, M1):           # N: members with Wrenfield, M: with the rival
    N, M = np.zeros(years), np.zeros(years)
    N[0], M[0] = N1, M1
    for t in range(1, years):
        N[t] = (1 - leave) * N[t - 1] + join * M[t - 1]
        M[t] = leave * N[t - 1] + (1 - join) * M[t - 1]
    return N

N_pay = project(n, 0)
N_none = project(join * n, (1 - join) * n)
```

The rest of the answer values the two scenarios and finds the break-even payment:

```python
# value of each scenario: $70 a member-year, start-of-year receipts, 10 percent
v_pay = pv_start(m * N_pay, i)
v_none = pv_start(m * N_none, i)
break_even = (v_pay - v_none) / n          # per targeted member
print("Members with Wrenfield, years 1-3 if it pays:   ",
      ", ".join(f"{v:g}" for v in N_pay[:3].round(1)))
print("Members with Wrenfield, years 1-3 if it doesn't:",
      ", ".join(f"{v:g}" for v in N_none[:3].round(1)))
print(f"Long-run members either way: {n * join / (leave + join):.1f}")
print(f"Value of the group if it pays (before incentive): ${v_pay:.2f}")
print(f"Value if it does not pay: ${v_none:.2f}")
print(f"Break-even incentive per targeted member: ${break_even:.2f}")
print(f"Value per switcher, ignoring what happens without the offer: ${v_pay / n:.2f}")
```

Running it prints:

```text
Members with Wrenfield, years 1-3 if it pays:    1000, 700, 535
Members with Wrenfield, years 1-3 if it doesn't: 150, 232.5, 277.9
Long-run members either way: 333.3
Value of the group if it pays (before incentive): $311848.05
Value if it does not pay: $192848.16
Break-even incentive per targeted member: $119.00
Value per switcher, ignoring what happens without the offer: $311.85
```

Two checks confirm the projection before its values are trusted. Every year, the members with Wrenfield and with the rival must add to 1,000. And both scenarios must drift toward the same long-run count, 1,000 x 0.15 / (0.30 + 0.15) = 333.3, because in the long run a member spends that share of time with Wrenfield whichever club they start in.

Wrenfield can pay up to $119.00 per targeted member. The figure is far below the $311.85 each switcher appears to be worth on its own. Treating $311.85 as the affordable payment ignores the $192.85 per targeted member that Wrenfield collects without paying anyone, and would overpay by a factor of more than two and a half. Where customers switch both ways, an acquisition incentive buys a head start that fades, not a customer for good: the gap between the scenarios shrinks to 55 percent of its size each year, since 1 - L - J = 0.55, from 850 members in year 1 to about 468 in year 2 and 257 in year 3.

The break-even incentive depends on the two probabilities, and paying an incentive can shift them. Customers drawn in by a payment may be the quickest to switch again, which raises L for the switchers. A rival may answer with its own offers. Neither risk needs a new model: rerunning the projection with a higher leaving probability shows how far the break-even falls, and the exercises do so.
