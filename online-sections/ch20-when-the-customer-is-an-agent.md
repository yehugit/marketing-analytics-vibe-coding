# Chapter 20 online section: When the Customer Is an Agent

The second meaning of AI standing in for customers is more literal. An **AI shopping agent** is software that a consumer instructs, in ordinary language, to find and buy something: a grinder under $120 with good reviews, delivered by Friday. The agent searches retailers, reads product pages and reviews, compares options, and may complete the purchase. For the retailer, the visitor is no longer a person browsing a page but a program reading it.

Early evidence suggests agents shop differently from people. Allouah and coauthors (2025) built a simulated store and tested agents powered by several leading models. The agents responded strongly to ratings and reviews, and their choices were sensitive to where a product appeared on the page, even when the page was presented as text. Different models preferred different products, and updating a model could shift its choices. Simple changes to product descriptions moved market shares. These findings come from one research team's simulated store and will change as agents change, but they point to the questions a marketer should ask.

To see what agents could mean for pricing, the chapter simulates five online retailers selling the same espresso grinder. Human shoppers check two retailers at random, because searching takes effort, and choose between them with modest attention to price and rating. Agent shoppers check all five, weigh price heavily, weigh ratings heavily, and give a bonus to whatever is listed first, as the agents in Allouah and coauthors' store did. Retailer A, whose rating is among the best, sets its price against four rivals priced from $99 to $105. Its cost is $80.

> **Prompt**
>
> Simulate 20,000 shoppers choosing among five online retailers that sell the same espresso grinder. Rivals B, C, D, and E charge $99, $105, $100, and $102; ratings are 4.5 for A, 4.2 for B, 4.6 for C, 4.0 for D, and 4.4 for E. A human shopper checks two retailers at random and chooses with modest weight on price and rating. An agent checks all five, weighs price and rating heavily, and favors the retailer listed first. For agent shares of 0, 25, 50, and 75 percent, report retailer A's share at $100, the price elasticity of its demand at $100, and its most profitable price at a cost of $80. Then, with half of shoppers using agents, report the profit per shopper at the price that was best with no agents, and retailer A's share at $100 when the listing order rotates and when A is always listed first.

```python
rng = np.random.default_rng(2025)
n = 20000
others = np.array([99, 105, 100, 102])                 # rivals B, C, D, E
rating = np.array([4.5, 4.2, 4.6, 4.0, 4.4])           # A, B, C, D, E
e_h = rng.gumbel(size=(n, 5)); e_a = rng.gumbel(size=(n, 5))       # random taste shocks
consider = np.argsort(rng.random((n, 5)), axis=1)[:, :2]   # the two retailers each human checks
order = np.argsort(rng.random((n, 5)), axis=1)             # the listing order each agent sees
pos_bonus = np.array([1.2, 0.5, 0.2, 0, 0])                # agent's bonus by listed position
def share_a(p_a, agent_share, a_first=False):
    price = np.concatenate([[p_a], others])
    mask = np.full((n, 5), -np.inf); np.put_along_axis(mask, consider, 0, axis=1)
    human = np.argmax(-0.06 * price + 0.6 * rating + e_h + mask, axis=1)
    o = order.copy()
    if a_first:                                            # move A (column 0) to the top of every list
        o = np.array([np.r_[0, r[r != 0]] for r in order])
    bonus = np.zeros((n, 5)); np.put_along_axis(bonus, o, pos_bonus, axis=1)
    agent = np.argmax(-0.30 * price + 1.0 * rating + bonus + 0.5 * e_a, axis=1)
    is_agent = np.arange(n) < round(agent_share * n)
    return np.mean(np.where(is_agent, agent, human) == 0)
grid_a = np.arange(85, 116)
rows = []
for s_ag in [0, 0.25, 0.5, 0.75]:
    sh = np.array([share_a(p, s_ag) for p in grid_a])
    i = np.where(grid_a == 100)[0][0]
    rows.append({"agent_share": s_ag, "share_at_100": sh[i],
                 "elasticity_at_100": (sh[i + 1] - sh[i - 1]) / sh[i] / (2 / 100),
                 "best_price": grid_a[np.argmax((grid_a - 80) * sh)],
                 "profit_at_best": ((grid_a - 80) * sh).max()})
res = pd.DataFrame(rows)
print("---- Retailer A as the share of shoppers using agents rises ----")
print(res.round(3).to_string(index=False))
p_old = res.loc[0, "best_price"]
print(f"Last year's price ${p_old}: profit per shopper now {(p_old - 80) * share_a(p_old, 0.5):.2f}")
print(f"A's share at $100, half agents: rotating order {share_a(100, 0.5):.3f}, "
      f"A always listed first {share_a(100, 0.5, a_first=True):.3f}")
```

Running it prints:

```text
---- Retailer A as the share of shoppers using agents rises ----
 agent_share  share_at_100  elasticity_at_100  best_price  profit_at_best
        0.00         0.224             -2.726         109           4.876
        0.25         0.253            -10.821          95           6.018
        0.50         0.280            -17.655          95           8.270
        0.75         0.308            -22.779          95          10.477
Last year's price $109: profit per shopper now 2.51
A's share at $100, half agents: rotating order 0.280, A always listed first 0.519
```

[image: Figure 20.3]

[Figure 20.3: Price elasticity of retailer A's demand as the share of shoppers using an AI agent rises. Generated by ai-customers/python/ch20_main.py]

With no agents, retailer A's demand has an elasticity of about -2.7 at $100, and its best price is $109: most shoppers never see the cheaper rivals. When a quarter of shoppers use agents, the elasticity jumps past -10, and the best price falls to $95. Agents remove the search friction that let A charge more, the same force that comparison websites exerted on a smaller scale. Retailer A still does well, because agents also read ratings, and its strong rating wins agent traffic at competitive prices. A retailer with a weak rating would have no such cushion.

The change also breaks old estimates. A price set from last year's demand, when almost no one used agents, would be $109. With half of shoppers using agents, that price earns $2.51 per shopper against $8.27 at the right price of $95. An elasticity is a property of the shoppers who generated the data. When the shoppers change, the estimate expires, a point Chapter 12 makes about prices outside the observed range.

Listing position matters as well. With half of shoppers using agents and A priced at $100, A's share is 0.280 when the listing order rotates and 0.519 when A is always listed first. If agents behave like those in the research, position on a marketplace page becomes the digital version of shelf placement, and something platforms can sell.

The implications reach across the marketing mix. Pricing faces more elastic demand. Advertising aimed at emotion may do little with an agent, while accurate, complete product information, ratings, and reviews may do more. Retailers may compete for the agent's attention through structured data and placement rather than store design. And because a few agent providers could channel a large share of purchases, the providers themselves gain bargaining power over manufacturers and retailers. All of this is early and uncertain. The analytical habit that carries over is the one this book teaches throughout: measure how the new customer actually behaves before assuming it behaves like the old one.
