# Chapter 15 online section: Routing a Salesperson

## The Traveling Salesperson Problem

Picture a representative who lives in one city, has accounts in several others, and must end the trip back home. The sequence of stops fixes the mileage, and the mileage fixes both the travel bill and the time that remains for selling. The **traveling salesperson problem** seeks the shortest way to leave home, stop in each of the other cities once and only once, and come back. A route of that kind is a **tour**. Measuring a given tour is simple. Finding the shortest tour is notoriously difficult.

The trouble lies in how many tours there are. Fix home as the starting city, and the remaining n - 1 cities can come in (n - 1)! different orders, where k! means 1 x 2 x ... x k. Driving a tour backward covers the same miles, which halves the count of distinct tours to (n - 1)!/2. Five cities allow 12. Thirteen cities, the problem in this section, allow 239,500,800. Twenty cities allow about 6 x 10^16, which a computer checking a million tours a second would need about 1,900 years to list. This growth is called **combinatorial explosion**, and outside small problems it makes checking every tour impossible.

Two kinds of method remain. A **heuristic** is a rule of thumb that reaches a good answer fast but makes no promise that it is the best. The **nearest-neighbor heuristic** leaves home and keeps heading to the nearest city it has not yet seen. It is quick and easy to follow, but it often saves a few far-flung cities for last, and reaching them takes long drives. An improvement heuristic instead takes some existing tour and keeps altering it for as long as the alterations make it shorter. The most widely used, **2-opt**, takes two legs of the tour, removes them, and reconnects the route the other way, which reverses the stretch between them. It is the change that removes a place where a route crosses itself.

An **exact method** finds the shortest tour and proves that it is shortest. For a problem of 13 cities, a technique called dynamic programming does this in under a second: it builds the shortest path through every subset of cities from the shortest paths through smaller subsets, so it never lists whole tours. Its work still grows exponentially, and it becomes impractical somewhere past 20 cities. Specialized solvers, which use bounds to rule out whole families of tours at once, have proved optimal tours through tens of thousands of cities (Applegate, Bixby, Chvátal, and Cook 2006), but they require dedicated software.

## A Week in the Southeast

Wexcombe's representative in Nashville covers 12 cities across the Southeast and the Great Lakes, and makes a loop through all of them every two weeks.

> **Prompt**
>
> data/route_stops.csv lists a sales representative's home city, Nashville, in the first row and 12 cities to visit. Compute great-circle distances between all pairs and find the shortest loop that starts and ends in Nashville and visits every city once. Report the route and its length.

The assistant computed the distances with the haversine function and applied the nearest-neighbor heuristic:

```python
rt = pd.read_csv("data/route_stops.csv")
names = rt["city"].tolist()
D = gc_miles(rt["lat"].values[:, None], rt["lon"].values[:, None],
             rt["lat"].values[None, :], rt["lon"].values[None, :])   # miles between every pair

def tour_len(t, D):                        # length of the loop, back to the start
    return sum(D[t[i], t[(i + 1) % len(t)]] for i in range(len(t)))

def nearest_neighbor(D, start=0):
    t, left = [start], [j for j in range(len(D)) if j != start]
    while left:
        nxt = min(left, key=lambda j: D[t[-1], j])
        t.append(nxt)
        left.remove(nxt)
    return t

nn = nearest_neighbor(D)
print("Nearest neighbor: %.0f miles\n  %s" % (tour_len(nn, D), " > ".join(names[i] for i in nn)))
```

```text
Nearest neighbor: 2966 miles
  Nashville > Louisville > Lexington > Indianapolis > Chicago > Detroit > Cleveland > Columbus > Charlotte > Raleigh > Atlanta > Memphis > New Orleans
```

It reported this as the optimal route.

> **What Went Wrong**
>
> A heuristic's answer was reported as the optimum. Nearest neighbor makes the best choice at each step without looking ahead, and here it pays for that at the end: after Atlanta it doubles back northwest to Memphis, then drives south to New Orleans and all the way back to Nashville. The prompt asked for the shortest loop, and nothing in the code checked whether the loop was shortest.
>
> Two checks expose the problem. Improving the tour with 2-opt shortens it immediately, which proves it was not optimal. Solving the problem exactly, which is feasible at this size, gives the true answer:
>
> > **Prompt**
> >
> > Improve that tour with 2-opt. Then solve the problem exactly, and report both tours, their lengths, and how much longer the nearest-neighbor tour is.
>
> ```python
> def two_opt(t, D):                         # reverse a stretch whenever that shortens the loop
>     t, improved = list(t), True
>     while improved:
>         improved = False
>         for i in range(1, len(t) - 1):
>             for k in range(i + 1, len(t)):
>                 a, b, c, d = t[i - 1], t[i], t[k], t[(k + 1) % len(t)]
>                 if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
>                     t[i:k + 1] = t[i:k + 1][::-1]
>                     improved = True
>     return t
> 
> def held_karp(D):                          # exact shortest loop, built up over subsets of cities
>     m = len(D)
>     C = {(1 << k, k): (D[0, k], 0) for k in range(1, m)}
>     for bits in range(2, 1 << m, 2):       # every set of cities other than home, smaller sets first
>         ks = [k for k in range(1, m) if bits >> k & 1]
>         for k in ks if len(ks) > 1 else []:
>             prev = bits & ~(1 << k)
>             C[(bits, k)] = min((C[(prev, j)][0] + D[j, k], j) for j in ks if j != k)
>     full = sum(1 << k for k in range(1, m))
>     length, last = min((C[(full, k)][0] + D[k, 0], k) for k in range(1, m))
>     tour, bits = [], full
>     while last != 0:
>         tour.append(last)
>         bits, last = bits & ~(1 << last), C[(bits, last)][1]
>     return length, [0] + tour[::-1]
> 
> nn2 = two_opt(nn, D)
> ex_len, ex_tour = held_karp(D)
> print("Nearest neighbor + 2-opt: %.0f miles\n  %s" % (tour_len(nn2, D), " > ".join(names[i] for i in nn2)))
> print("Exact (Held-Karp): %.0f miles\n  %s" % (ex_len, " > ".join(names[i] for i in ex_tour)))
> print("Nearest neighbor is %.1f%% longer than the shortest tour (%.0f miles)"
>       % (100 * (tour_len(nn, D) / ex_len - 1), tour_len(nn, D) - ex_len))
> ```
>
> It prints:
>
> ```text
> Nearest neighbor + 2-opt: 2668 miles
>   Nashville > Lexington > Louisville > Indianapolis > Chicago > Detroit > Cleveland > Columbus > Raleigh > Charlotte > Atlanta > New Orleans > Memphis
> Exact (Held-Karp): 2668 miles
>   Nashville > Lexington > Louisville > Indianapolis > Chicago > Detroit > Cleveland > Columbus > Raleigh > Charlotte > Atlanta > New Orleans > Memphis
> Nearest neighbor is 11.2% longer than the shortest tour (298 miles)
> ```
>
> The reported route is 298 miles longer than necessary on every loop, about five hours of driving every two weeks, or more than three working weeks a year. The fix is to run an improvement heuristic from several starts, and, when the problem is small enough, to confirm the result with an exact method. The word optimal should appear in a report only when something has proved it.

[image: Figure 15.3]

[Figure 15.3: The nearest-neighbor tour and the shortest tour through the 13 cities. Generated by distribution/python/ch15_main.py]

The shortest tour runs north through Kentucky and Indiana to the Great Lakes, east across Ohio, down the Atlantic side to Raleigh and Charlotte, and back through Atlanta, New Orleans, and Memphis (Figure 15.3). It has no crossings, which is a quick visual check on any tour drawn with straight lines between points.

The improvement heuristic is only as good as its start. Started from 20 random tours, 2-opt reached the 2,668-mile tour 14 times and stopped elsewhere the other 6, as far away as 3,046 miles. Each stopping point is a tour that no single reversal can shorten, a local optimum of the same kind as in the location problem. On all 49 of Wexcombe's cities, 30 random starts produced 29 different tours, from 10,768 to 11,903 miles. The shortest of them may or may not be the best possible tour; without an exact solver there is no way to know, and an honest report says so.

## Distances and the Real Problem

Great-circle miles approximate what a representative who flies travels. A representative who drives covers more ground, and by how much varies from leg to leg, so the best tour by air may not be the best by road. Because the model takes any table of distances, times, or costs, driving times from a mapping service can stand in for the straight-line table with no change to the code. Real territories bring conditions the basic problem leaves out: accounts available only on some days, nights away from home, and a workweek that ends even if some cities are still unvisited. Fleet routing software goes further, adding vehicle capacities and many vehicles at a time. All of these variants rest on the same three parts: an order of stops, a table of distances, and a total to make as small as possible.
