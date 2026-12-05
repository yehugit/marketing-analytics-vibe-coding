# Chapter 11 online section: Price and Advertising in the Diffusion Curve

The Bass model contains no price and no advertising, yet it fits the sales histories of many products well. Bass, Krishnan and Jain (1994) explained why. In the **generalized Bass model**, the adoption hazard is multiplied by a term that reflects the firm's marketing in each period:

```latex
\text{Adoption hazard}(t) = \left[p + q \times F(t)\right] \times x(t)
```

where x(t) equals 1 plus a weight times the percentage change in price that period, plus a weight times the percentage increase in advertising. Marketing in this model speeds up or slows down the passage of time along the diffusion curve. A price cut does not create new adopters out of nothing; it brings forward adoptions that would have happened later.

This explains the paradox. When price falls and advertising grows at steady rates, as they often do for durable goods, x(t) is roughly constant. A constant x simply rescales p and q, so the plain Bass model fits, with coefficients that quietly include the effect of the firm's typical marketing. The decision variables matter, but their effect is hidden in the estimates until the firm departs from its usual pattern.

A simulation with Copperline's true parameters shows the effect of a price that falls 3 percent every month, with a price weight of -1.5, compared with a flat price. In this monthly version of the model:

> **Prompt**
>
> Using Copperline's true parameters, project monthly adopters for 48 months with the generalized Bass model, once with a flat price and once with a price that falls 3 percent every month, using a price weight of -1.5. Report the peak month and the adopters by months 24 and 48 under each.

The assistant replies with code like this:

```python
# month by month: remaining market times the hazard, times x(t)
def gbm_path(months, m, p, q, x):
    N, out = 0.0, np.zeros(months)
    for t in range(months):
        out[t] = (m - N) * (p + q * N / m) * x[t]
        N += out[t]
    return out

months = 48
x_base = np.ones(months)                           # flat price
x_cut = np.full(months, 1 + (-1.5) * (-0.03))      # weight -1.5, price change -3% a month
base = gbm_path(months, truth.m, truth.p, truth.q, x_base)
cut = gbm_path(months, truth.m, truth.p, truth.q, x_cut)
print("Generalized Bass, price falling 3 percent a month:")
print(f"  peak month {base.argmax() + 1} -> {cut.argmax() + 1}")
print(f"  adopters by month 24: {base[:24].sum():.0f} -> {cut[:24].sum():.0f}")
print(f"  adopters by month 48: {base.sum():.0f} -> {cut.sum():.0f}")
```

Running it prints:

```text
Generalized Bass, price falling 3 percent a month:
  peak month 23 -> 22
  adopters by month 24: 105628 -> 113999
  adopters by month 48: 178945 -> 179325
```

The falling price moves the peak a month earlier and adds about 8 percent to adoption in the first two years, but by the fourth year the totals are almost the same. For a firm with a fixed production budget or a successor product in development, earlier sales can matter a great deal. For a firm that hoped a price cut would enlarge the market, this model says it will not.

That last conclusion is a property of the model, not a law of markets. In the generalized Bass model, the market potential is fixed. In real markets, a much lower price can bring in buyers who would never have paid the original price. Some extensions make the market potential depend on price. Which version applies is a judgment about the product, and it changes the answer to the question of whether a price cut grows the business or only borrows from its future.
