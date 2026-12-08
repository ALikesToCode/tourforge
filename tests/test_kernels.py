"""Property tests for the compiled moves and searches."""

import itertools

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from tourforge import _kernels as K
from tourforge.instance import Instance


def _inst(n: int, seed: int) -> Instance:
    rng = np.random.default_rng(seed)
    return Instance.from_coords(np.floor(rng.random((n, 2)) * 1000), metric="EUC_2D")


def _args(inst: Instance) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    return inst.kind, inst.xs, inst.ys, inst.matrix


def _state(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    tour = np.random.default_rng(seed).permutation(n).astype(np.int64)
    pos = np.empty(n, dtype=np.int64)
    pos[tour] = np.arange(n)
    return tour, pos


def _edges(tour: np.ndarray) -> set[frozenset[int]]:
    n = tour.shape[0]
    return {frozenset((int(tour[i]), int(tour[(i + 1) % n]))) for i in range(n)}


def _check(tour: np.ndarray, pos: np.ndarray) -> None:
    n = tour.shape[0]
    assert sorted(tour.tolist()) == list(range(n))
    assert np.array_equal(pos[tour], np.arange(n))


@settings(max_examples=200, deadline=None)
@given(n=st.integers(5, 40), seed=st.integers(0, 10_000), data=st.data())
def test_move2_replaces_exactly_two_edges(n: int, seed: int, data: st.DataObject) -> None:
    inst = _inst(n, seed)
    tour, pos = _state(n, seed)
    a = data.draw(st.integers(0, n - 1))
    forward = data.draw(st.booleans())
    step = K.succ if forward else K.pred
    b = step(tour, pos, n, a)
    c = data.draw(st.sampled_from([x for x in range(n) if x not in (a, b)]))
    d = step(tour, pos, n, c)
    if d == a:
        return
    before = _edges(tour)
    length = K.tour_length(tour, *_args(inst))
    K.move2(tour, pos, n, a, b, c, d)
    _check(tour, pos)
    after = _edges(tour)
    assert before - after == {frozenset((a, b)), frozenset((c, d))}
    assert after - before == {frozenset((a, c)), frozenset((b, d))}
    expected = inst.distance(a, c) + inst.distance(b, d) - inst.distance(a, b) - inst.distance(c, d)
    assert K.tour_length(tour, *_args(inst)) - length == expected


@settings(max_examples=300, deadline=None)
@given(n=st.integers(7, 40), seed=st.integers(0, 10_000), data=st.data())
def test_or_move_relocates_segment(n: int, seed: int, data: st.DataObject) -> None:
    inst = _inst(n, seed)
    tour, pos = _state(n, seed)
    forward = data.draw(st.booleans())
    step = K.succ if forward else K.pred
    back = K.pred if forward else K.succ
    seglen = data.draw(st.integers(1, 3))
    s = data.draw(st.integers(0, n - 1))
    seg = [s]
    for _ in range(seglen - 1):
        seg.append(step(tour, pos, n, seg[-1]))
    e = seg[-1]
    p = back(tour, pos, n, s)
    nx = step(tour, pos, n, e)
    c = data.draw(st.sampled_from([x for x in range(n) if x not in seg]))
    d = data.draw(st.sampled_from([K.succ(tour, pos, n, c), K.pred(tour, pos, n, c)]))
    if d in seg:
        return
    want_cs = data.draw(st.booleans())
    before = _edges(tour)
    length = K.tour_length(tour, *_args(inst))
    K.apply_or(tour, pos, n, p, s, e, nx, c, d, want_cs)
    _check(tour, pos)
    new = {frozenset((p, nx))}
    new |= (
        {frozenset((c, s)), frozenset((e, d))}
        if want_cs
        else {frozenset((c, e)), frozenset((s, d))}
    )
    old = {frozenset((p, s)), frozenset((e, nx)), frozenset((c, d))}
    after = _edges(tour)
    # Edges inside the segment and elsewhere are kept; exactly the three are swapped.
    assert after == (before - old) | new
    delta = sum(inst.distance(*sorted(x)) for x in new) - sum(
        inst.distance(*sorted(x)) for x in old
    )
    assert abs(K.tour_length(tour, *_args(inst)) - length - delta) < 1e-9


def _run_local_search(inst: Instance, seed: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Queue every city and search until a full pass changes nothing."""
    n = inst.n
    tour, pos = _state(n, seed)
    neigh = K.candidates(n, k, *_args(inst))
    queue = np.empty(n, dtype=np.int64)
    inq = np.zeros(n, dtype=np.uint8)
    qs = np.zeros(2, dtype=np.int64)
    while True:
        for c in tour:
            K.push(queue, inq, qs, n, c)
        before = K.tour_length(tour, *_args(inst))
        delta = K.local_search(tour, pos, n, *_args(inst), neigh, queue, inq, qs, 1e-7)
        _check(tour, pos)
        assert abs(before + delta - K.tour_length(tour, *_args(inst))) < 1e-6
        if delta == 0.0:
            return tour, pos


@settings(max_examples=25, deadline=None)
@given(n=st.integers(8, 30), seed=st.integers(0, 10_000))
def test_full_neighbourhood_local_search_leaves_no_findable_move(n: int, seed: int) -> None:
    """With full candidate lists no improving 2-opt move survives, and no improving Or-opt
    move survives that the search's gain criterion admits: one new edge from a segment end
    must be shorter than the gain from cutting the segment out."""
    inst = _inst(n, seed)
    tour, _pos = _run_local_search(inst, seed, n - 1)
    d = inst.distance
    # No improving 2-opt move remains.
    for i, j in itertools.combinations(range(n), 2):
        a, b = tour[i], tour[(i + 1) % n]
        c, e = tour[j], tour[(j + 1) % n]
        if len({a, b, c, e}) < 4:
            continue
        assert d(a, c) + d(b, e) - d(a, b) - d(c, e) > -1e-7
    # No improving Or-opt move of 1 to 3 cities remains.
    for i in range(n):
        for seglen in (1, 2, 3):
            seg = [tour[(i + t) % n] for t in range(seglen)]
            p, nx = tour[(i - 1) % n], tour[(i + seglen) % n]
            g = d(p, seg[0]) + d(seg[-1], nx) - d(p, nx)
            for j in range(n):
                c, e = tour[j], tour[(j + 1) % n]
                if c in seg or e in seg:
                    continue
                add = min(d(c, seg[0]) + d(seg[-1], e), d(c, seg[-1]) + d(seg[0], e))
                if add - d(c, e) - g < -1e-7:
                    shortest = min(d(x, y) for x in (seg[0], seg[-1]) for y in (c, e))
                    assert shortest >= g - 1e-7


def test_candidates_match_brute_force() -> None:
    inst = Instance.from_coords(np.random.default_rng(5).random((60, 2)), metric="EUCLIDEAN")
    neigh = K.candidates(60, 8, *_args(inst))
    for i in range(60):
        dists = np.array([inst.distance(i, j) if j != i else np.inf for j in range(60)])
        np.testing.assert_array_equal(neigh[i], np.argsort(dists, kind="stable")[:8])
    assert K.candidates(5, 10, *_args(_inst(5, 1))).shape == (5, 4)


@given(n=st.integers(2, 60), seed=st.integers(0, 1000))
@settings(max_examples=40, deadline=None)
def test_constructions_are_permutations(n: int, seed: int) -> None:
    inst = _inst(n, seed)
    neigh = K.candidates(n, 8, *_args(inst))
    for tour in (K.greedy(n, neigh, *_args(inst)), K.nearest_neighbor(n, seed % n, *_args(inst))):
        assert sorted(tour.tolist()) == list(range(n))


@settings(max_examples=30, deadline=None)
@given(n=st.integers(3, 8), seed=st.integers(0, 1000))
def test_held_karp_matches_brute_force(n: int, seed: int) -> None:
    inst = _inst(n, seed)
    best = min(inst.tour_length((0, *perm)) for perm in itertools.permutations(range(1, n)))
    length, tour = K.held_karp(n, *_args(inst))
    assert length == best
    assert inst.tour_length(tour) == best


def test_double_bridge_keeps_a_permutation_and_reports_delta() -> None:
    inst = _inst(50, 2)
    n = 50
    tour, pos = _state(n, 2)
    queue = np.empty(n, dtype=np.int64)
    inq = np.zeros(n, dtype=np.uint8)
    qs = np.zeros(2, dtype=np.int64)
    buf = np.empty(n, dtype=np.int64)
    K.seed(1)
    for _ in range(200):
        before = K.tour_length(tour, *_args(inst))
        delta = K.double_bridge(tour, pos, n, 10, buf, *_args(inst), queue, inq, qs)
        _check(tour, pos)
        assert K.tour_length(tour, *_args(inst)) - before == delta
        qs[:] = 0
        inq[:] = 0
