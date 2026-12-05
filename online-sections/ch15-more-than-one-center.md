# Chapter 15 online section: More Than One Center

A second center changes the problem in two ways. There are now four decision variables, a latitude and a longitude for each site. More important, every city now needs a center to serve it, and the obvious rule is to serve it from whichever center is closer. In the objective, city i's distance is then the lesser of its two distances:

```latex
\min_{x_1, y_1, x_2, y_2} \; \sum_{i=1}^{n} w_i \, \min\bigl(d_{i1},\, d_{i2}\bigr)
```

Choosing locations and assigning customers at the same time is a **location-allocation problem**. The minimum makes it harder to search. The objective is no longer a single bowl: it has separate dips, one for each way of splitting the cities between the sites, and a search that heads downhill stops at the bottom of whichever dip it starts above. Such a stopping point is a **local optimum**, the best answer in its neighborhood but not necessarily the best overall. The standard remedy is **multistart**: run the search from many random starting points and keep the best result. When most starts end at the same answer and none beats it, that answer is probably the best one.

> **Prompt**
>
> Extend the warehouse model to two centers, with each city served by the nearer one. Run the search from 40 random starting points with latitudes between 28 and 46 and longitudes between -122 and -75, and report the best pair of sites and the average miles per truckload. Then compare annual trucking cost with one center and with two, at $3.00 per truckload-mile and 52 weeks a year, and compare the savings with the $5.6 million annual fixed cost of a second center.

The first version the assistant wrote is the one from the chapter's opening. At its core is a search repeated from 40 random starts:

```python
def flat_miles(lat1, lon1, lat2, lon2):
    return 69 * np.sqrt((lat2 - lat1) ** 2 + (lon2 - lon1) ** 2)

def total_dist2(p, dist=gc_miles):         # each city served by the nearer site
    return (w * np.minimum(dist(p[0], p[1], lat, lon), dist(p[2], p[3], lat, lon))).sum()

def multistart2(dist, n=40, seed=92):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        st = [rng.uniform(28, 46), rng.uniform(-122, -75), rng.uniform(28, 46), rng.uniform(-122, -75)]
        o = minimize(total_dist2, st, args=(dist,), method="Nelder-Mead", options={"maxiter": 4000})
        out.append(list(o.x) + [o.fun / W])
    out = np.array(out)
    return out[out[:, 4].argsort()]                # best start first

def annual(mean_miles):
    return mean_miles * W * 52 * 3.00

one_f = minimize(total_dist, cog, args=(flat_miles,), method="Nelder-Mead")
two = multistart2(flat_miles)
savings = annual(one_f.fun / W) - annual(two[0, 4])
print("Two sites: %.2f,%.2f and %.2f,%.2f  mean %.1f" % tuple(two[0]))
print("Annual trucking, one center:  $%.2fM" % (annual(one_f.fun / W) / 1e6))
print("Annual trucking, two centers: $%.2fM" % (annual(two[0, 4]) / 1e6))
print("Savings from a second center: $%.2fM  fixed cost $5.60M" % (savings / 1e6))
print("Net gain: $%.2fM" % ((savings - 5.6e6) / 1e6))
```

It prints:

```text
Two sites: 37.67,-85.93 and 34.02,-118.42  mean 526.2
Annual trucking, one center:  $12.97M
Annual trucking, two centers: $6.49M
Savings from a second center: $6.48M  fixed cost $5.60M
Net gain: $0.88M
```

The sites are plausible: one is in Los Angeles, Wexcombe's largest market, and the other near Louisville. A reader who checks only the map has no reason for doubt. A reader who checks the miles does. One center at $12.97 million a year means an average truckload travels about 1,050 miles, and the previous section found 869.4.

> **What Went Wrong**
>
> The assistant's flat_miles() measures distance with a flat-earth formula, 69 times the straight-line distance in degrees. Set against great-circle distance:
>
> ```python
> r = flat_miles(one.x[0], one.x[1], lat, lon) / gc_miles(one.x[0], one.x[1], lat, lon)
> print("Flat over true distance from the best site: median %.2f, largest %.2f" % (np.median(r), r.max()))
> print("New York to Los Angeles: flat %.0f miles, great circle %.0f miles"
>       % (flat_miles(40.6667, -73.9333, 34.0167, -118.4167), gc_miles(40.6667, -73.9333, 34.0167, -118.4167)))
> ```
>
> ```text
> Flat over true distance from the best site: median 1.23, largest 1.29
> New York to Los Angeles: flat 3103 miles, great circle 2460 miles
> ```
>
> The formula treats a degree of longitude as 69 miles, its length at the equator. Across Wexcombe's markets that overstates distance by a median of 23 percent and by up to 29 percent for cities due east or west of the warehouse. The test from the previous section exposes it at once: the formula puts New York 3,103 miles from Los Angeles, against a true 2,460.
>
> The error barely moves the sites, because it inflates every distance by a similar factor. It moves the dollars a great deal. The fix is to rerun with great-circle distance:
>
> > **Prompt**
> >
> > Measure distance with the great-circle function instead, rerun the one-center and two-center searches, and show the annual costs, the savings, and the net gain next to those from the flat formula.
>
> ```python
> one_gc = minimize(total_dist, cog, args=(gc_miles,), method="Nelder-Mead")
> two_gc = multistart2(gc_miles)
> savings_gc = annual(one_gc.fun / W) - annual(two_gc[0, 4])
> rows = [("One center, per year", annual(one_f.fun / W), annual(one_gc.fun / W)),
>         ("Two centers, per year", annual(two[0, 4]), annual(two_gc[0, 4])),
>         ("Savings from second center", savings, savings_gc),
>         ("Net gain after $5.6M cost", savings - 5.6e6, savings_gc - 5.6e6)]
> money = lambda x: ("-$%.2fM" if x < 0 else "$%.2fM") % (abs(x) / 1e6)
> print("%-28s %12s %14s" % ("", "flat formula", "great circle"))
> for name, f, g in rows:
>     print("%-28s %12s %14s" % (name, money(f), money(g)))
> ```
>
> Side by side with the flat formula:
>
> ```text
>                              flat formula   great circle
> One center, per year              $12.97M        $10.71M
> Two centers, per year              $6.49M         $5.63M
> Savings from second center         $6.48M         $5.09M
> Net gain after $5.6M cost          $0.88M        -$0.51M
> ```
>
> The second center saves less in trucking than it costs to run. Approved on the flat-earth figures, it would lose about half a million dollars a year. The fix is the haversine function and a habit: test any distance function on a pair of places whose distance you know before building a decision on it.

The flat formula is a reasonable shortcut for one purpose. When the question is only where a warehouse belongs, an error that stretches all distances by a similar factor leaves the ranking of locations nearly intact. The flat-earth site for one center lies 72 miles south of the true best site, and serving the cities from it costs only 3 more miles per truckload (872.4 against 869.4). When the question is how much, the stretch passes straight through to the answer. An analysis that is good enough to locate a site can still be wrong about whether the site is worth having.

## Is a Third Center Worth It?

With great-circle distance, the best pair of sites is Los Angeles and a point about 10 miles from Louisville, with an average of 456.7 miles per truckload. All 40 starts ended within a mile of that answer, so for two centers the dips in the objective barely mattered. A third center is a different matter. The same multistart with three sites ended in 6 different places.

> **Prompt**
>
> Repeat the search with three centers, each city served by the nearest, from 40 random starting points. Count how many starts ended at each average distance, rounded to the mile.

```python
def total_dist3(p):
    d = np.column_stack([gc_miles(p[2 * j], p[2 * j + 1], lat, lon) for j in range(3)])
    return (w * d.min(axis=1)).sum()

rng = np.random.default_rng(93)
three = []
for _ in range(40):
    st = np.column_stack([rng.uniform(28, 46, 3), rng.uniform(-122, -75, 3)]).ravel()
    o = minimize(total_dist3, st, method="Nelder-Mead", options={"maxiter": 6000})
    three.append(list(o.x) + [o.fun / W])
three = np.array(three)
print("Three centers, mean miles from 40 starts (rounded, count):")
print(pd.Series(np.round(three[:, 6]).astype(int)).value_counts().sort_index().to_frame().T
      .to_string(index=False))
```

It prints:

```text
Three centers, mean miles from 40 starts (rounded, count):
 327  425  426  430  433  457
  31    3    2    1    2    1
```

Thirty-one starts reached the best answer, 327.0 miles per truckload, with sites in Los Angeles, Dallas, and near Parkersburg, West Virginia. The other 9 stopped at local optima as much as 40 percent worse. A single run would have had about one chance in four of reporting one of them as the answer. With an objective like this, the number of starts is part of the analysis, and a result should be reported with how many starts reached it.

The third center would cut trucking by $1.60 million a year, less than a third of its fixed cost. Each added center saves less than the one before, because it serves customers who are already closer to an existing site. Whether a center pays is a comparison of that shrinking saving with a fixed cost that does not shrink.
