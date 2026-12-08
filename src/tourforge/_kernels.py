"""Compiled kernels.

Every function takes its arrays explicitly so Numba compiles one specialisation per array
type, not per instance. A tour is held twice: ``tour[i]`` is the city at position ``i`` and
``pos[c]`` is the position of city ``c``. All moves are expressed as 2-opt moves on
undirected edges, so they stay correct whichever way the array happens to be oriented.

Distance kinds are the integer constants in :mod:`tourforge.instance`.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

_RRR = 6378.388  # TSPLIB Earth radius for GEO distances


@njit(cache=True)
def dist(i, j, kind, xs, ys, mat):
    if kind == 0:
        return mat[i, j]
    dx = xs[i] - xs[j]
    dy = ys[i] - ys[j]
    if kind == 1:
        return math.sqrt(dx * dx + dy * dy)
    if kind == 2:
        return math.floor(math.sqrt(dx * dx + dy * dy) + 0.5)
    if kind == 3:
        return math.ceil(math.sqrt(dx * dx + dy * dy))
    if kind == 4:
        r = math.sqrt((dx * dx + dy * dy) / 10.0)
        t = math.floor(r + 0.5)
        if t < r:
            return t + 1.0
        return t
    if kind == 5:
        if i == j:
            return 0.0
        q1 = math.cos(ys[i] - ys[j])
        q2 = math.cos(xs[i] - xs[j])
        q3 = math.cos(xs[i] + xs[j])
        a = 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)
        a = min(1.0, max(-1.0, a))
        return math.floor(_RRR * math.acos(a) + 1.0)
    if kind == 6:
        return math.floor(abs(dx) + abs(dy) + 0.5)
    return max(math.floor(abs(dx) + 0.5), math.floor(abs(dy) + 0.5))


@njit(cache=True)
def tour_length(tour, kind, xs, ys, mat):
    n = tour.shape[0]
    total = 0.0
    for i in range(n - 1):
        total += dist(tour[i], tour[i + 1], kind, xs, ys, mat)
    if n > 1:
        total += dist(tour[n - 1], tour[0], kind, xs, ys, mat)
    return total


@njit(cache=True)
def candidates(n, k, kind, xs, ys, mat):
    """The ``k`` nearest other cities of every city, nearest first."""
    k = min(k, n - 1)
    out = np.empty((n, k), dtype=np.int32)
    dbuf = np.empty(k, dtype=np.float64)
    ibuf = np.empty(k, dtype=np.int32)
    for i in range(n):
        cnt = 0
        for j in range(n):
            if j == i:
                continue
            dij = dist(i, j, kind, xs, ys, mat)
            if cnt < k:
                p = cnt
                cnt += 1
            elif dij < dbuf[k - 1]:
                p = k - 1
            else:
                continue
            while p > 0 and dbuf[p - 1] > dij:
                dbuf[p] = dbuf[p - 1]
                ibuf[p] = ibuf[p - 1]
                p -= 1
            dbuf[p] = dij
            ibuf[p] = j
        for t in range(k):
            out[i, t] = ibuf[t]
    return out


# --------------------------------------------------------------------------- tour moves


@njit(cache=True)
def succ(tour, pos, n, c):
    p = pos[c] + 1
    if p == n:
        p = 0
    return tour[p]


@njit(cache=True)
def pred(tour, pos, n, c):
    p = pos[c] - 1
    if p < 0:
        p = n - 1
    return tour[p]


@njit(cache=True)
def reverse_path(tour, pos, n, u, v):
    """Reverse the path that runs forward from city ``u`` to city ``v``.

    If that path is longer than half the tour, the complementary path is reversed instead,
    which gives the same cycle with the opposite orientation.
    """
    i = pos[u]
    j = pos[v]
    length = j - i
    if length < 0:
        length += n
    length += 1
    if 2 * length > n:
        ni = j + 1
        if ni == n:
            ni = 0
        nj = i - 1
        if nj < 0:
            nj = n - 1
        i = ni
        j = nj
        length = n - length
    for _ in range(length // 2):
        a = tour[i]
        b = tour[j]
        tour[i] = b
        pos[b] = i
        tour[j] = a
        pos[a] = j
        i += 1
        if i == n:
            i = 0
        j -= 1
        if j < 0:
            j = n - 1


@njit(cache=True)
def move2(tour, pos, n, a, b, x, y):
    """Replace edges {a,b} and {x,y} with {a,x} and {b,y}.

    Precondition: walking the cycle from ``a`` through ``b`` reaches ``x`` and then ``y``.
    """
    if succ(tour, pos, n, a) == b:
        reverse_path(tour, pos, n, b, x)
    else:
        reverse_path(tour, pos, n, x, b)


@njit(cache=True)
def apply_or(tour, pos, n, p, s, e, nx, c, d, want_cs):
    """Move the segment s..e (between p and nx) into the edge {c, d}.

    ``want_cs`` true means the new edges are {c,s} and {e,d}; false means {c,e} and {s,d}.
    The move is three or two 2-opt moves on the cycle p-s..e-nx..c-d..p.
    """
    # Name c and d so that walking from nx away from the segment meets c first.
    if succ(tour, pos, n, e) == nx:
        oc = pos[c] - pos[nx]
        od = pos[d] - pos[nx]
    else:
        oc = pos[nx] - pos[c]
        od = pos[nx] - pos[d]
    if oc < 0:
        oc += n
    if od < 0:
        od += n
    if od < oc:
        c, d = d, c
        want_cs = not want_cs
    move2(tour, pos, n, p, s, c, d)  # p-c..nx-e..s-d
    move2(tour, pos, n, p, c, nx, e)  # p-nx..c-e..s-d
    if want_cs:
        move2(tour, pos, n, c, e, s, d)  # p-nx..c-s..e-d


# --------------------------------------------------------------------------- work queue


@njit(cache=True)
def push(queue, inq, qs, n, c):
    if inq[c]:
        return
    inq[c] = 1
    t = qs[0] + qs[1]
    if t >= n:
        t -= n
    queue[t] = c
    qs[1] += 1


@njit(cache=True)
def pop(queue, inq, qs, n):
    c = queue[qs[0]]
    qs[0] += 1
    if qs[0] == n:
        qs[0] = 0
    qs[1] -= 1
    inq[c] = 0
    return c


# --------------------------------------------------------------------------- local search


@njit(cache=True)
def improve_city(a, tour, pos, n, kind, xs, ys, mat, neigh, queue, inq, qs, eps):
    """Apply the first improving 2-opt or Or-opt move found around city ``a``.

    Returns the change in tour length (negative) or 0.0 when no move improves.
    """
    k = neigh.shape[1]
    # 2-opt: for both tour neighbours b of a, try new edge {a,c} with c a near neighbour.
    for direction in range(2):
        if direction == 0:
            b = succ(tour, pos, n, a)
        else:
            b = pred(tour, pos, n, a)
        dab = dist(a, b, kind, xs, ys, mat)
        for t in range(k):
            c = neigh[a, t]
            dac = dist(a, c, kind, xs, ys, mat)
            if dac >= dab - eps:
                break
            if direction == 0:
                d = succ(tour, pos, n, c)
            else:
                d = pred(tour, pos, n, c)
            if c == b or d == a:
                continue
            delta = dac + dist(b, d, kind, xs, ys, mat) - dab - dist(c, d, kind, xs, ys, mat)
            if delta < -eps:
                move2(tour, pos, n, a, b, c, d)
                push(queue, inq, qs, n, a)
                push(queue, inq, qs, n, b)
                push(queue, inq, qs, n, c)
                push(queue, inq, qs, n, d)
                return delta
    # Or-opt: move a segment of 1 to 3 cities that starts at a, in either direction.
    for direction in range(2):
        s = a
        e = a
        m = a
        for seglen in range(1, 4):
            if seglen + 3 > n:
                break
            if seglen > 1:
                if seglen == 3:
                    m = e
                if direction == 0:
                    e = succ(tour, pos, n, e)
                else:
                    e = pred(tour, pos, n, e)
            if direction == 0:
                p = pred(tour, pos, n, s)
                nx = succ(tour, pos, n, e)
            else:
                p = succ(tour, pos, n, s)
                nx = pred(tour, pos, n, e)
            g1 = (
                dist(p, s, kind, xs, ys, mat)
                + dist(e, nx, kind, xs, ys, mat)
                - dist(p, nx, kind, xs, ys, mat)
            )
            if g1 <= eps:
                continue
            nends = 2 if seglen > 1 else 1
            for endsel in range(nends):
                end = s if endsel == 0 else e
                for t in range(k):
                    c = neigh[end, t]
                    dc = dist(end, c, kind, xs, ys, mat)
                    if dc >= g1 - eps:
                        break
                    if c == s or c == e or c == m:
                        continue
                    for side in range(2):
                        if side == 0:
                            d = succ(tour, pos, n, c)
                        else:
                            d = pred(tour, pos, n, c)
                        if d == s or d == e or d == m:
                            continue
                        add_cs = dist(c, s, kind, xs, ys, mat) + dist(e, d, kind, xs, ys, mat)
                        add_ce = dist(c, e, kind, xs, ys, mat) + dist(s, d, kind, xs, ys, mat)
                        add = min(add_cs, add_ce)
                        delta = add - dist(c, d, kind, xs, ys, mat) - g1
                        if delta < -eps:
                            apply_or(tour, pos, n, p, s, e, nx, c, d, add_cs <= add_ce)
                            push(queue, inq, qs, n, p)
                            push(queue, inq, qs, n, nx)
                            push(queue, inq, qs, n, s)
                            push(queue, inq, qs, n, e)
                            push(queue, inq, qs, n, c)
                            push(queue, inq, qs, n, d)
                            return delta
    return 0.0


@njit(cache=True)
def local_search(tour, pos, n, kind, xs, ys, mat, neigh, queue, inq, qs, eps):
    """Run 2-opt + Or-opt from every queued city until none improves. Returns the change."""
    total = 0.0
    while qs[1] > 0:
        a = pop(queue, inq, qs, n)
        total += improve_city(a, tour, pos, n, kind, xs, ys, mat, neigh, queue, inq, qs, eps)
    return total


# --------------------------------------------------------------------------- perturbation


@njit(cache=True)
def seed(value):
    np.random.seed(value)


@njit(cache=True)
def double_bridge(tour, pos, n, max_seg, buf, kind, xs, ys, mat, queue, inq, qs):
    """Swap two adjacent random segments (A B C D -> A C B D) at a random place.

    Short segments keep the kick local, so the following local search only has to repair
    a small region. Returns the change in tour length.
    """
    lim = min(max_seg, (n - 2) // 2)
    l1 = 1 + np.random.randint(lim)
    l2 = 1 + np.random.randint(lim)
    i0 = np.random.randint(n)
    a = tour[i0]
    b0 = tour[(i0 + 1) % n]
    bl = tour[(i0 + l1) % n]
    c0 = tour[(i0 + l1 + 1) % n]
    cl = tour[(i0 + l1 + l2) % n]
    dn = tour[(i0 + l1 + l2 + 1) % n]
    delta = (
        dist(a, c0, kind, xs, ys, mat)
        + dist(cl, b0, kind, xs, ys, mat)
        + dist(bl, dn, kind, xs, ys, mat)
        - dist(a, b0, kind, xs, ys, mat)
        - dist(bl, c0, kind, xs, ys, mat)
        - dist(cl, dn, kind, xs, ys, mat)
    )
    total = l1 + l2
    for t in range(total):
        buf[t] = tour[(i0 + 1 + t) % n]
    w = (i0 + 1) % n
    for t in range(l2):
        city = buf[l1 + t]
        tour[w] = city
        pos[city] = w
        w += 1
        if w == n:
            w = 0
    for t in range(l1):
        city = buf[t]
        tour[w] = city
        pos[city] = w
        w += 1
        if w == n:
            w = 0
    push(queue, inq, qs, n, a)
    push(queue, inq, qs, n, b0)
    push(queue, inq, qs, n, bl)
    push(queue, inq, qs, n, c0)
    push(queue, inq, qs, n, cl)
    push(queue, inq, qs, n, dn)
    return delta


@njit(cache=True)
def ils(
    tour,
    pos,
    best,
    backup,
    buf,
    n,
    kind,
    xs,
    ys,
    mat,
    neigh,
    queue,
    inq,
    qs,
    cur_len,
    best_len,
    iterations,
    max_seg,
    eps,
):
    """Iterated local search: kick, repair, keep the result if it is no worse.

    ``best`` receives the best tour seen. Returns the current and best lengths.
    """
    for _ in range(iterations):
        backup[:] = tour
        delta = double_bridge(tour, pos, n, max_seg, buf, kind, xs, ys, mat, queue, inq, qs)
        delta += local_search(tour, pos, n, kind, xs, ys, mat, neigh, queue, inq, qs, eps)
        new_len = cur_len + delta
        if new_len <= cur_len + eps:
            cur_len = new_len
            if new_len < best_len - eps:
                best_len = new_len
                best[:] = tour
        else:
            tour[:] = backup
            for i in range(n):
                pos[tour[i]] = i
    return cur_len, best_len


# --------------------------------------------------------------------------- construction


@njit(cache=True)
def nearest_neighbor(n, start, kind, xs, ys, mat):
    tour = np.empty(n, dtype=np.int64)
    used = np.zeros(n, dtype=np.uint8)
    cur = start
    tour[0] = cur
    used[cur] = 1
    for i in range(1, n):
        best = -1
        bd = np.inf
        for j in range(n):
            if used[j]:
                continue
            dj = dist(cur, j, kind, xs, ys, mat)
            if dj < bd:
                bd = dj
                best = j
        tour[i] = best
        used[best] = 1
        cur = best
    return tour


@njit(cache=True)
def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(cache=True)
def greedy(n, neigh, kind, xs, ys, mat):
    """Greedy edge matching on the candidate graph, then join the fragments nearest-first."""
    k = neigh.shape[1]
    eu = np.empty(n * k, dtype=np.int64)
    ev = np.empty(n * k, dtype=np.int64)
    ew = np.empty(n * k, dtype=np.float64)
    cnt = 0
    for i in range(n):
        for t in range(k):
            j = neigh[i, t]
            keep = i < j
            if not keep:
                # keep j<i only when i is not already in j's list, so each edge appears once
                keep = True
                for r in range(k):
                    if neigh[j, r] == i:
                        keep = False
                        break
            if keep:
                eu[cnt] = i
                ev[cnt] = j
                ew[cnt] = dist(i, j, kind, xs, ys, mat)
                cnt += 1
    order = np.argsort(ew[:cnt], kind="mergesort")
    deg = np.zeros(n, dtype=np.int64)
    adj = np.full((n, 2), -1, dtype=np.int64)
    parent = np.arange(n)
    for idx in order:
        u = eu[idx]
        v = ev[idx]
        if deg[u] >= 2 or deg[v] >= 2:
            continue
        ru = _find(parent, u)
        rv = _find(parent, v)
        if ru == rv:
            continue
        parent[ru] = rv
        adj[u, deg[u]] = v
        deg[u] += 1
        adj[v, deg[v]] = u
        deg[v] += 1

    # Collect path fragments, each stored contiguously in `frag_nodes`.
    frag_nodes = np.empty(n, dtype=np.int64)
    frag_start = np.empty(n + 1, dtype=np.int64)
    nfrag = 0
    seen = np.zeros(n, dtype=np.uint8)
    w = 0
    for s in range(n):
        if seen[s] or deg[s] == 2:
            continue
        frag_start[nfrag] = w
        nfrag += 1
        prev = -1
        cur = s
        while True:
            seen[cur] = 1
            frag_nodes[w] = cur
            w += 1
            nxt = -1
            for r in range(deg[cur]):
                if adj[cur, r] != prev:
                    nxt = adj[cur, r]
            if nxt == -1 or seen[nxt]:
                break
            prev = cur
            cur = nxt
    frag_start[nfrag] = w

    tour = np.empty(n, dtype=np.int64)
    used = np.zeros(nfrag, dtype=np.uint8)
    out = 0
    f = 0
    reverse = False
    for _ in range(nfrag):
        used[f] = 1
        lo = frag_start[f]
        hi = frag_start[f + 1]
        if reverse:
            for q in range(hi - 1, lo - 1, -1):
                tour[out] = frag_nodes[q]
                out += 1
        else:
            for q in range(lo, hi):
                tour[out] = frag_nodes[q]
                out += 1
        end = tour[out - 1]
        best = -1
        bd = np.inf
        best_rev = False
        for g in range(nfrag):
            if used[g]:
                continue
            head = frag_nodes[frag_start[g]]
            tail = frag_nodes[frag_start[g + 1] - 1]
            dh = dist(end, head, kind, xs, ys, mat)
            if dh < bd:
                bd = dh
                best = g
                best_rev = False
            dt = dist(end, tail, kind, xs, ys, mat)
            if dt < bd:
                bd = dt
                best = g
                best_rev = True
        if best == -1:
            break
        f = best
        reverse = best_rev
    return tour


# --------------------------------------------------------------------------- exact


@njit(cache=True)
def held_karp(n, kind, xs, ys, mat):
    """Exact dynamic programme for small instances (n <= 16). Returns (length, tour)."""
    m = n - 1
    full = 1 << m
    dp = np.full((full, m), np.inf)
    parent = np.full((full, m), -1, dtype=np.int64)
    for j in range(m):
        dp[1 << j, j] = dist(0, j + 1, kind, xs, ys, mat)
    for mask in range(1, full):
        for j in range(m):
            if not (mask >> j) & 1:
                continue
            cur = dp[mask, j]
            if cur == np.inf:
                continue
            for q in range(m):
                if (mask >> q) & 1:
                    continue
                nm = mask | (1 << q)
                v = cur + dist(j + 1, q + 1, kind, xs, ys, mat)
                if v < dp[nm, q]:
                    dp[nm, q] = v
                    parent[nm, q] = j
    best = np.inf
    last = -1
    for j in range(m):
        v = dp[full - 1, j] + dist(j + 1, 0, kind, xs, ys, mat)
        if v < best:
            best = v
            last = j
    tour = np.empty(n, dtype=np.int64)
    tour[0] = 0
    mask = full - 1
    j = last
    for idx in range(n - 1, 0, -1):
        tour[idx] = j + 1
        pj = parent[mask, j]
        mask ^= 1 << j
        j = pj
    return best, tour
