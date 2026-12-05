# Chapter 11 online section: Seeding a Network

When influence is real, the people a firm reaches first can change how far a product spreads. **Seeding** is the choice of those first people: who gets the free sample, the early access, or the paid post. Three strategies are common. Random seeding picks people at random. Seeding **hubs** picks the people with the most connections. Seeding **bridges** picks people who connect otherwise separate groups, measured by **betweenness**, the share of shortest paths between other people that pass through a person.

Hinz, Skiera, Barrot and Becker (2011) compared seeding strategies in two field experiments and a campaign involving more than 200,000 customers of a mobile phone provider. Seeding well-connected people worked best, and the best strategies were up to eight times as successful as others. The reason was not that hubs persuade their friends more effectively; per connection, they were no more influential than anyone else. Hubs did better because they were more likely to take part in the campaign and they used their larger reach. That distinction matters when hubs must be paid by the size of their audience.

A referral campaign simulated on a network of 5,000 people shows how the strategies compare and how they can be misjudged. The network has a few heavily connected people and many with only a handful of friends, as most social networks do. The firm seeds 50 people. Each new adopter passes the offer to each friend once, and every friendship has the same 5 percent chance of converting, whoever the sender. Some people also adopt on their own, at a rate of 0.15 percent a week, with no referral. The campaign runs 12 weeks, and each strategy is simulated 200 times.

> **Prompt** Using the network in referral_network.csv, compare three ways of choosing 50 seeds for our referral campaign: random, the 50 people with the most friends, and the 50 with the highest betweenness. For each strategy, report how many of the seeds' friends adopted.

The assistant replies with code like this:

```python
net = pd.read_csv("data/referral_network.csv")
g = nx.from_pandas_edgelist(net, "V1", "V2")
n = g.number_of_nodes()                                     # people are numbered 1 to n
deg = np.array([g.degree(i) for i in range(1, n + 1)])
btw_d = nx.betweenness_centrality(g, normalized=False)
btw = np.array([btw_d[i] for i in range(1, n + 1)])
adj = [np.array([], dtype=int)] + [np.array(list(g.neighbors(i)), dtype=int) for i in range(1, n + 1)]
n_seeds, pass_prob, organic, weeks_c, runs = 50, 0.05, 0.0015, 12, 200
rng = np.random.default_rng(1104)

# one 12-week campaign: each new adopter passes the offer to each friend once
def run_campaign(seeds):
    adopted = np.zeros(n + 1, dtype=bool)                   # position 0 unused
    adopted[seeds] = True
    newly = np.asarray(seeds, dtype=int)
    for w in range(weeks_c):
        tries = np.concatenate([adj[i] for i in newly]) if len(newly) else np.array([], dtype=int)
        hit = tries[rng.random(len(tries)) < pass_prob]
        org = np.flatnonzero(~adopted[1:] & (rng.random(n) < organic)) + 1   # no referral
        new_now = np.setdiff1d(np.union1d(hit, org), np.flatnonzero(adopted))
        adopted[new_now] = True
        newly = new_now
    return adopted

strategies = {"random": lambda: rng.choice(np.arange(1, n + 1), n_seeds, replace=False),
              "hubs": lambda: np.argsort(-deg, kind="stable")[:n_seeds] + 1,
              "bridges": lambda: np.argsort(-btw, kind="stable")[:n_seeds] + 1}
# the campaign with no seeds is run first so every strategy is compared with it
baseline = np.array([run_campaign([]).sum() for _ in range(runs)])
rows = []
for s, pick in strategies.items():
    r = []
    for _ in range(runs):
        seeds = pick()
        a = run_campaign(seeds)
        friend_lists = [adj[i] for i in seeds]
        # for each seed, count friends who adopted; then add up across seeds
        dash = sum(a[f].sum() for f in friend_lists)
        r.append({"total": a.sum(), "dashboard": dash,
                  "seed_friends": sum(len(f) for f in friend_lists),
                  "unique_friends": len(np.unique(np.concatenate(friend_lists)))})
    r = pd.DataFrame(r).mean()
    rows.append({"strategy": s, "mean_seed_friends": round(r.seed_friends),
                 "mean_unique_friends": round(r.unique_friends),
                 "dashboard_adopting_friends": round(r.dashboard),
                 "total_adopters": round(r.total)})
res = pd.DataFrame(rows)
print(res[["strategy", "mean_seed_friends", "dashboard_adopting_friends"]].to_string(index=False))
```

The assistant counted, for each seed, the friends who had adopted by the end of the campaign and added the counts across seeds. The output made the decision look easy:

```text
strategy  mean_seed_friends  dashboard_adopting_friends
  random                300                          32
    hubs               2650                         493
 bridges               2625                         508
```

By this measure, hubs and bridges were about 15 times as effective as random seeding.

Two more lines of output show where the dashboard count goes wrong:

```python
print(res[["strategy", "mean_seed_friends", "mean_unique_friends"]].to_string(index=False))
print(f"Adopters with no seeds, average of {runs} campaigns: {baseline.mean():.0f}")
```

```text
strategy  mean_seed_friends  mean_unique_friends
  random                300                  283
    hubs               2650                 1939
 bridges               2625                 1915
Adopters with no seeds, average of 200 campaigns: 138
```

> **What Went Wrong**
>
> The measure answered the wrong question. It counted friends who adopted, not friends who adopted because of the campaign. Two errors inflated it. First, hubs share friends, so the same friend was counted once for every seed who knew her: the 50 hubs had 2,650 friendship links but only 1,939 different friends. Second, the count included people who adopted on their own; with no seeding at all, 138 people adopted during the 12 weeks.
>
> The consequence: a budget allocated on the dashboard would overpay for hubs by a wide margin.
>
> The fix: compare each strategy with the same campaign run without seeds, and count incremental adopters across the whole network.

Measured correctly, the strategies compare as follows, with an illustrative cost of 20 dollars per seed plus 50 cents for each friend the seed reaches:

> **Prompt**
>
> Measure each strategy against the same campaign run with no seeds. Count all adopters across the network, subtract the average with no seeds to get incremental adopters, and compute the cost per incremental adopter at $20 per seed plus 50 cents for each friend a seed reaches.

The assistant replies with code like this:

```python
# adopters the seeds added, over the campaign with no seeds
res["incremental_adopters"] = (res.total_adopters - baseline.mean()).round().astype(int)
# $20 per seed plus 50 cents per friend reached
res["seed_cost"] = (n_seeds * 20 + 0.5 * res.mean_seed_friends).round().astype(int)
res["cost_per_incremental"] = (res.seed_cost / res.incremental_adopters).round(2)
print(res[["strategy", "total_adopters", "incremental_adopters",
           "seed_cost", "cost_per_incremental"]].to_string(index=False))
```

Running it prints:

```text
strategy  total_adopters  incremental_adopters  seed_cost  cost_per_incremental
  random             219                    81       1150                 14.20
    hubs             330                   192       2325                 12.11
 bridges             326                   188       2312                 12.30
```

Hubs and bridges did produce more than twice as many incremental adopters as random seeds, a large advantage but nothing like 15 times. Per dollar, the advantage shrank to about 15 percent, and at a price of one dollar per friend reached, random seeding would be the cheapest per incremental adopter. Whether to seed hubs depends on what hubs cost, which is a question about the market for influencers, not about the network.

[image: Figure 11.4]

[Figure 11.4: The dashboard count of seeds' adopting friends and the incremental adopters for each seeding strategy. Generated by diffusion/python/ch11_main.py]

> **What This Analysis Cannot Tell You**
>
> Diffusion models describe how adoption unfolded; they do not reveal why. The Bass coefficient of imitation summarizes everything that makes adoption accelerate as it spreads, including word of mouth, visible use, falling prices, and retailers adding the product, so a high q is not proof of word of mouth. Network data narrow the question but do not settle it: without random variation in who is exposed, influence, homophily, and common shocks remain tangled, as the Stridewell analysis showed. Seeding simulations are only as good as their assumptions about how strongly and how evenly influence passes along each tie, and those assumptions are exactly what observational data cannot pin down. Finally, every model in this chapter takes the product as given. A product that disappoints its early adopters will not follow any of these curves.
