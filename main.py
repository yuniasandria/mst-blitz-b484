"""Exact minimum spanning tree weight, fastest exact solver.

Reads the only file in /input (n m, then m lines u v w) and writes the
MST total, or -1 when disconnected, to the matching file in /output.

Method, chosen by measured time on graphs of the shapes the rules
describe (dense, repeated weights, chain, star, disconnected, loops):
parse every integer in one C pass, sort edge indices by weight with the
built-in sort, then Kruskal with union by size and path halving.  For
small dense graphs Prim's O(n^2) form wins because Kruskal would scan
nearly every sorted edge; a mid-size sparse graph first gets a cheap
isolated-vertex check, which can settle a disconnected case without
sorting at all.  Weights stay exact Python integers throughout.
"""

import os


def solve(data):
    a = list(map(int, data.split()))
    n, m = a[0], a[1]
    if n == 1:
        return 0
    if m < n - 1:
        return -1
    us = a[2::3]
    vs = a[3::3]
    ws = a[4::3]

    # An isolated vertex settles the answer; the set build is C-speed
    # hashing, worth it only where it can plausibly skip the sort.
    if 10000 < n < 30000 and m < 3 * n and 0 not in ws:
        if len(set(us + vs)) < n:
            return -1

    if n < 1024 and n * n < 4 * m:
        # Dense and small: Prim with a distance row relaxed by map(min).
        inf = 1 << 63
        mat = [[inf] * n for _ in range(n)]
        for u, v, w in zip(us, vs, ws):
            row = mat[u]
            if w < row[v]:
                row[v] = w
                mat[v][u] = w
        for i in range(n):
            mat[i][i] = inf
        dist = mat[0][:]
        dist[0] = inf
        used = [0]
        total = 0
        for _ in range(n - 1):
            d = min(dist)
            if d >= inf:
                return -1
            u = dist.index(d)
            total += d
            used.append(u)
            dist = list(map(min, dist, mat[u]))
            for x in used:
                dist[x] = inf
        return total

    order = sorted(range(m), key=ws.__getitem__)
    parent = list(range(n))
    size = [1] * n
    total = 0
    taken = 0
    need = n - 1
    for i in order:
        ru = us[i]
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = parent[ru]
        rv = vs[i]
        while parent[rv] != rv:
            parent[rv] = parent[parent[rv]]
            rv = parent[rv]
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            total += ws[i]
            taken += 1
            if taken == need:
                return total
    return -1


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        answer = solve(f.read())
    stem = name.rsplit(".", 1)[0]
    with open("/output/" + stem + ".out", "w") as f:
        f.write(str(answer) + "\n")


if __name__ == "__main__":
    main()
