# Chapter 21 online section: When Competitors Respond

A mix model treats the market as if Larchmont were alone in it. Rival brands appear only as part of the base and the noise. That is a reasonable simplification for reallocating a fixed budget, which rivals may not even notice. It is a poor one for a decision rivals will notice, such as a large increase in total advertising or a price cut. Chapter 12 showed how a price cut that looks profitable against a fixed competitor can lose money once the competitor matches it. Advertising works the same way.

Lilien, Kotler, and Moorthy (1992) organize much of their treatment of competitive strategy around **market share models**, which describe how a brand's share of category sales depends on its own marketing and its rivals'. The most widely used form is the **attraction model**. Each brand has an attraction that grows with its advertising and falls with its price, and its market share is its attraction divided by the total attraction of all brands. Bell, Keeney, and Little (1975) showed that this form follows from a few plausible assumptions, chiefly that a brand's share depends only on its own attraction and the sum of all brands' attractions; Cooper and Nakanishi (1988) developed its estimation in detail. The attraction model is a close relative of the logit choice model of Chapter 3, which divides the exponential of each alternative's utility by the sum over alternatives in the same way.

The attraction model's central lesson for strategy is that share is relative. If Larchmont raises its advertising and its rivals do not, its share rises. If the rivals match, shares return close to where they started, and every brand has spent more for the same sales. Larchmont has two main rivals, Rival A and Rival B. A simple attraction model for the three brands, with advertising entering as its square root (diminishing returns again) and price with an elasticity of -2, gives the following results for a 30 percent increase in Larchmont's advertising:

> **Prompt**
>
> Build an attraction model for Larchmont, Rival A, and Rival B, in which each brand's attraction is a base level times the square root of its advertising times its price to the power -2, and its share is its attraction divided by the total. Weekly advertising is $209,000, $240,000, and $150,000; prices are $12.00, $11.50, and $10.50; Larchmont holds about 30 percent of a category worth $1.7 million a week to it, and its margin is 45 percent. Show Larchmont's share, sales, and profit after advertising today, and after a 30 percent increase in its advertising when no rival, one rival, or both rivals match.

```python
base = np.array([0, 0.1, -0.2])                   # Larchmont, Rival A, Rival B
adv = np.array([209, 240, 150])                   # weekly advertising, $ thousands
price = np.array([12, 11.5, 10.5])
category = 1700 / 0.30                            # weekly category sales, $ thousands
margin = 0.45

def share(adv, price):
    att = np.exp(base) * adv ** 0.5 * price ** -2.0
    return att / att.sum()

def show(label, adv):
    s = share(adv, price)
    profit = margin * s[0] * category - adv[0]
    print(f"{label:<38s} share {100 * s[0]:5.1f}%  sales {s[0] * category:6.0f}  "
          f"profit after advertising {profit:6.0f}")
    return profit

p0 = show("Today", adv)
p1 = show("Larchmont +30%, rivals hold", adv * np.array([1.3, 1, 1]))
p2 = show("Larchmont +30%, Rival A matches", adv * np.array([1.3, 1.3, 1]))
p3 = show("Larchmont +30%, both rivals match", adv * np.array([1.3, 1.3, 1.3]))
print(f"Profit change per week: rivals hold {p1 - p0:+.0f}; one matches {p2 - p0:+.0f}; "
      f"both match {p3 - p0:+.0f}")
```

```text
Today                                  share  31.3%  sales   1773  profit after advertising    589
Larchmont +30%, rivals hold            share  34.2%  sales   1937  profit after advertising    600
Larchmont +30%, Rival A matches        share  32.4%  sales   1837  profit after advertising    555
Larchmont +30%, both rivals match      share  31.3%  sales   1773  profit after advertising    526
Profit change per week: rivals hold +11; one matches -34; both match -63
```

If the rivals hold still, the increase gains about three points of share and adds a little profit, $11,000 a week. If one rival matches, Larchmont loses $34,000 a week relative to today; if both match, shares return exactly to where they started and Larchmont has simply spent $63,000 a week more. The decision therefore turns on a prediction about rivals' behavior, not about consumers. The history of the category helps answer it: have rivals matched past increases, and how quickly? A firm with a model of consumer response and no model of competitor response is answering only half the question.

The same reasoning explains why the chapter's recommendation keeps the total budget fixed. Moving money among channels is hard for rivals to see and leaves the total unchanged, so it invites little response. A visible increase in total spending is a move in a game, and its payoff depends on the other players' replies, just as Chapter 12 found for prices.
