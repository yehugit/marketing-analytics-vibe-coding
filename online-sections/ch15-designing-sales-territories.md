# Chapter 15 online section: Designing Sales Territories

Allocating one representative's calls takes the territory as given. Someone first has to decide which accounts belong to which representative. A **sales territory** is the set of accounts, usually a set of contiguous counties or postal codes, that one representative serves. Good territories satisfy three criteria at once. They are balanced in **workload**, the hours needed to serve their accounts, so that no representative is overwhelmed while another is idle. They are balanced in **potential**, the sales available, so that pay based on results is fair. And they are compact and contiguous, so that representatives do not drive past each other's accounts.

The criteria conflict. The most compact territories follow geography and ignore where the work is; perfectly balanced workloads can produce territories that sprawl. Territory design is therefore a constrained optimization, and like the location problem it is solved in practice by heuristics that start from a reasonable answer and improve it step by step.

A regional distributor serves 120 counties on a 12-by-10 grid, with a large metropolitan area in the southwest and a smaller one in the northeast. Each county's workload, in hours a month, comes from its account list. The firm has four representatives.

> **Prompt**data/counties.csv has 120 counties with grid positions, monthly workload hours, and monthly margin potential. Divide them into four contiguous sales territories with workloads as equal as possible. Report each territory's counties, hours, and potential, and confirm that every territory is contiguous.

The assistant's first answer clustered the counties by location, which gave four tidy blocks of 30 counties each. Their workloads were 491, 1,409, 442, and 980 hours a month. The representative covering the large metro area would need nearly three times the hours of two colleagues, and the plan would leave the metro's accounts underserved while two representatives ran short of work. Clustering by location answers the compactness criterion and ignores the other two.

The revision asked for a different procedure, one that starts from those blocks and moves one county at a time from the heaviest territory to a neighboring lighter one, accepting a move only when both territories stay contiguous and the gap between the heaviest and lightest territory narrows. It stops when no move helps.

> **Prompt**
>
> Start from those four blocks, which are stored in the block column of data/counties.csv. Move one county at a time from the heaviest territory to a neighboring territory, keep every territory in one piece, and keep a move only if it narrows the gap between the heaviest and lightest territories. Stop when no move helps, and report the same table.

The assistant's code tries every move out of the heaviest territory and keeps the best one:

```python
u = pd.read_csv("data/counties.csv")
K = 4
pos = {(c, r): i for i, (c, r) in enumerate(zip(u["col"], u["row"]))}
nb = [[pos[(c + dc, r + dr)] for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (c + dc, r + dr) in pos]
      for c, r in zip(u["col"], u["row"])]          # neighbors of each county on the grid

def connected(ids):                                 # True if the counties form one piece
    ids = set(ids)
    seen = frontier = {min(ids)} if ids else set()
    while frontier:
        frontier = {j for i in frontier for j in nb[i] if j in ids and j not in seen}
        seen = seen | frontier
    return len(seen) == len(ids)

def loads(a):                                       # hours in each territory
    return np.array([u["hours"][a == k].sum() for k in range(1, K + 1)])

def summary(a):
    rows = {"T%d" % k: [(a == k).sum(), u["hours"][a == k].sum(), u["potential"][a == k].sum() / 1e3,
                        int(connected(np.flatnonzero(a == k)))] for k in range(1, K + 1)}
    return pd.DataFrame(rows, index=["counties", "hours", "potential", "contiguous"]).round(0).astype(int)

a0 = u["block"].to_numpy()                          # the four location-based blocks
a = a0.copy()
while True:
    hi = loads(a).argmax() + 1                      # the heaviest territory
    best, best_range = None, np.ptp(loads(a))
    for i in np.flatnonzero(a == hi):                     # counties in the heaviest territory
        for k in set(a[nb[i]]) - {hi}:                    # neighboring territories
            b = a.copy()
            b[i] = k
            if not connected(np.flatnonzero(b == hi)):    # keep the territory in one piece
                continue
            if np.ptp(loads(b)) < best_range - 1e-9:      # keep the move that narrows the range most
                best, best_range = b, np.ptp(loads(b))
    if best is None:
        break
    a = best
print("After balancing workload with contiguous moves")
print(summary(a).to_string())
print("\nWorkload range: blocks %.0f hours, balanced %.0f hours (total %.0f, %.0f per rep if equal)"
      % (np.ptp(loads(a0)), np.ptp(loads(a)), u["hours"].sum(), u["hours"].sum() / K))
```

```text
After balancing workload with contiguous moves
             T1   T2   T3   T4
counties     38   18   38   26
hours       825  839  823  836
potential   886  889  885  911
contiguous    1    1    1    1

Workload range: blocks 967 hours, balanced 16 hours (total 3322, 831 per rep if equal)
```

The balanced territories differ by at most 16 hours a month, and their potentials, in thousands of dollars of monthly margin, are also close, because potential tracks workload here. The metro territory now has only 18 counties while the rural ones have 38: balance in work means imbalance in area (Figure 15.5). Two checks belong in every territory plan: that each territory is in one piece, which the code tests directly, and that workload and potential are each balanced, which a plan that equalizes counties does not guarantee.

[image: Figure 15.5]

[Figure 15.5: Four territories formed by location only (left) and by balancing workload (right). Numbers are monthly hours in each county. Generated by distribution/python/ch15_main.py]

Real territory design adds constraints this example leaves out: representatives' home bases, accounts that must stay with the person who knows them, and the disruption of reassigning customers. Each reassigned account risks a lost relationship, so most firms rebalance at the margin rather than redraw the map.
