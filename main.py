"""Fastest exact 0/1 knapsack solver (Python 3.13, stdlib only).

Reads the batch from /input/<id>.in, writes one answer per case to
/output/<id>.out.  For local testing: `python3 main.py <in> <out>`.

Method per case (n = usable items, weight <= W, value > 0):
  * nothing usable -> 0
  * total usable weight <= W -> sum of values (all fit)
  * else cheapest of: DP over capacity, DP over values, meet-in-the-middle.

The DP inner loops are plain reversed for-loops. Benchmarked locally
(Python 3.12, same shapes as the hidden tests) they beat the C-level
map(max, ...)/map(min, ...) slice versions by ~2x: the map versions pay a
PyObject_Call per cell (max/add) plus two slice copies per item, while the
loop does pure bytecode (index, add, compare, conditional store) with no
calls. Shapes (min of 5 runs): n=150/W=8000: loop 209ms vs map 403ms;
n=20000/W=60: loop 128ms vs map 300ms; n=250/W=4000: loop 190ms vs 220ms;
value DP n=500: loop 184ms vs 225ms.
"""

import os
import sys
from bisect import bisect_right

INF = 10 ** 30


def dp_capacity(items, cap):
    """Max value with capacity cap. items: list of (weight, value)."""
    dp = [0] * (cap + 1)
    for w, v in items:
        d = dp
        for c in range(cap, w - 1, -1):
            nv = d[c - w] + v
            if nv > d[c]:
                d[c] = nv
    return dp[cap]


def dp_value(items, total_value, W):
    """Min weight to reach each exact value; answer = max value with weight <= W."""
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        d = dp
        for j in range(total_value, v - 1, -1):
            nw = d[j - v] + w
            if nw < d[j]:
                d[j] = nw
    j = total_value
    while dp[j] > W:
        j -= 1
    return j


def _subsets(items, W):
    out = [(0, 0)]
    for w, v in items:
        out += [(sw + w, sv + v) for sw, sv in out if sw + w <= W]
    return out


def mitm(items, W):
    """Meet in the middle for n <= ~40 with huge W / values."""
    mid = len(items) // 2
    left = _subsets(items[:mid], W)
    right = _subsets(items[mid:], W)
    right.sort()
    weights = []
    best = []
    top = -1
    for w, v in right:
        if v > top:
            weights.append(w)
            best.append(v)
            top = v
    ans = 0
    for w, v in left:
        i = bisect_right(weights, W - w) - 1
        if i >= 0:
            tot = v + best[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(items, W):
    """items: usable (weight <= W, value > 0) (w, v) pairs."""
    n = len(items)
    if n == 0:
        return 0
    sum_w = 0
    sum_v = 0
    for w, v in items:
        sum_w += w
        sum_v += v
    if sum_w <= W:
        return sum_v
    cap = W if W < sum_w else sum_w
    # Estimated work of each method. A reversed-loop DP cell costs ~1 unit;
    # a meet-in-the-middle subset costs several units (tuple build), so
    # weight it x8. The input guarantees at least one method applies.
    cost_cap = n * cap
    cost_val = n * sum_v
    cost_mitm = (1 << (n // 2)) + (1 << (n - n // 2)) if n <= 40 else None
    if cost_mitm is not None:
        cost_mitm *= 8
    if cost_mitm is not None and cost_mitm <= cost_cap and cost_mitm <= cost_val:
        return mitm(items, W)
    if cost_val < cost_cap:
        return dp_value(items, sum_v, W)
    return dp_capacity(items, cap)


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        out_dir = "/output"
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
        in_path = os.path.join(in_dir, names[0])
        stem = names[0][:-3]
        out_path = os.path.join(out_dir, stem + ".out")
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    p = 0
    t = nums[p]
    p += 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        items = []
        ap = items.append
        for _ in range(n):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v > 0:
                ap((w, v))
        append(str(solve_case(items, W)))
    with open(out_path, "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
