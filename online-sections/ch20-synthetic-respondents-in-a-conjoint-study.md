# Chapter 20 online section: Synthetic Respondents in a Conjoint Study

Direct questions about willingness to pay are known to be unreliable even with people, which is why Chapter 10 recommends choice-based conjoint: respondents choose among products that differ in features and price, and willingness to pay is inferred from the trade-offs. A synthetic panel can be put through the same exercise. Each persona sees ten choice tasks of three oat-latte options that vary in size (12 or 16 ounces), sweetness, organic certification, and price ($3.49 to $4.99).

The analysis is the multinomial logit model of Chapter 10, fitted by maximum likelihood. Willingness to pay for a feature is its coefficient divided by the negative of the price coefficient. That ratio is the reason the price coefficient matters so much: if it is too small in magnitude, every dollar value is inflated.

The choice data have a shape of their own. One choice task in cbc_human.csv takes three rows:

| resp | task | alt | size16 | sweet | organic | price | chosen |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 0 | 1 | 1 | 4.99 | 1 |
| 1 | 1 | 2 | 0 | 0 | 0 | 4.99 | 0 |
| 1 | 1 | 3 | 1 | 1 | 1 | 4.49 | 0 |

The file has 9,000 rows, one for each option shown, but the unit the model explains is the choice task, of which there are 3,000: 300 people times ten tasks. Within each task exactly one option is chosen, and the model asks why that option beat the two shown beside it. Two one-line checks follow from the structure: every task should have exactly one chosen row, as all 3,000 do here, and a third of all rows should be chosen. The columns need the same care. Size, sweetness, and organic are coded 1 or 0 against a base product, a 12-ounce unsweetened conventional bottle, and price is a number in dollars. Coded in cents, price would put every willingness-to-pay figure below in cents; coded as a category, it would give no single price coefficient to divide by at all. A model that treats the 9,000 rows as separate yes-or-no decisions loses the comparison within each task, a mistake one of the exercises examines.

> **Prompt**
>
> Fit the choice model to data/cbc_human.csv and to data/cbc_synthetic.csv, treating each task as a choice among the three options shown together. Report each coefficient with its standard error, and the willingness to pay for each feature in dollars.

```python
X_COLS = ["size16", "sweet", "organic", "price"]
def fit_choice(d):
    task = d["resp"].astype(str) + "_" + d["task"].astype(str)   # one choice task = one group of rows
    return ConditionalLogit(d["chosen"], d[X_COLS], groups=task).fit(disp=0)
h = fit_choice(pd.read_csv("data/cbc_human.csv"))
s = fit_choice(pd.read_csv("data/cbc_synthetic.csv"))
def wtp(b):
    return -b[["size16", "sweet", "organic"]] / b["price"]
print(pd.DataFrame({"human": h.params, "human_se": h.bse, "synthetic": s.params, "synthetic_se": s.bse}).round(2))
print(pd.DataFrame({"human": wtp(h.params), "synthetic": wtp(s.params)}).round(3))
```

Running it prints:

```text
         human  human_se  synthetic  synthetic_se
size16    0.48      0.05       0.49          0.05
sweet     0.23      0.05       0.28          0.05
organic   0.59      0.05       0.93          0.05
price    -1.27      0.05      -0.51          0.04
         human  synthetic
size16   0.381      0.947
sweet    0.179      0.535
organic  0.461      1.815
```

Table 20.3. Conjoint estimates from 300 people and 300 synthetic personas

| Attribute | Human coefficient | Synthetic coefficient | Human WTP | Synthetic WTP | True WTP |
|---|---|---|---|---|---|
| 16 oz instead of 12 oz | 0.48 | 0.49 | $0.38 | $0.95 | $0.32 |
| Lightly sweet | 0.23 | 0.28 | $0.18 | $0.54 | $0.21 |
| Organic | 0.59 | 0.93 | $0.46 | $1.82 | $0.39 |
| Price (per dollar) | -1.27 | -0.51 |  |  |  |

The synthetic coefficients for size and sweetness are close to the human ones. The problems are concentrated in two places. The synthetic price coefficient is less than half the human one, as if the personas barely noticed price, and the synthetic coefficient for organic is too large. Together they put the value of organic certification at $1.82, more than four times the true $0.39. A manager pricing the organic version from the synthetic study would set a premium no real market would pay.

Two further features of the synthetic data deserve notice. The personas' choices are almost identical in their preferences, so a latent class model of the kind fitted in Chapter 10 would find a single segment where people have several. And the human estimates themselves are not perfect: the pooled logit understates the human price coefficient slightly (-1.27 against an average of -1.40) because people differ, a point Chapter 10 makes. Their dollar values are nonetheless within 7 cents of the truth, because the understatement affects every coefficient in a similar proportion.
