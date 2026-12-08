"""The public solving API."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from tourforge import _kernels
from tourforge.instance import Instance, InstanceError, validate_tour

EXACT_LIMIT = 16  # Held-Karp memory grows as n * 2^n; 16 cities is about 8 MB

Callback = Callable[[float, float], None]
"""Called as ``callback(seconds, best_length)`` whenever the best tour improves."""


@dataclass
class Result:
    """Outcome of :func:`solve`.

    Attributes:
        tour: The best tour found, as 0-based city indices.
        length: Its length, recomputed from the tour.
        seconds: Wall time spent in :func:`solve`.
        iterations: Iterated local search rounds run (0 for exact and tiny instances).
        method: ``"exact"``, ``"trivial"`` or ``"ils"``.
        start_length: Length after construction and the first local search, for ILS runs.
        history: ``(seconds, length)`` at each improvement of the best tour.
    """

    tour: NDArray[np.int64]
    length: float
    seconds: float
    iterations: int
    method: str
    start_length: float | None = None
    history: list[tuple[float, float]] = field(default_factory=list)


def solve(
    instance: Instance,
    *,
    time_limit: float | None = 10.0,
    max_iterations: int | None = None,
    seed: int = 0,
    init: str = "greedy",
    neighbors: int = 10,
    max_segment: int = 50,
    exact_up_to: int = 12,
    callback: Callback | None = None,
) -> Result:
    """Find a short tour.

    Instances with at most ``exact_up_to`` cities are solved exactly with the Held-Karp
    dynamic programme. Larger ones get a construction (``"greedy"``, ``"nn"`` or
    ``"random"``), a 2-opt + Or-opt local search on ``neighbors``-nearest candidate lists,
    and then iterated local search with local double-bridge kicks until ``time_limit``
    seconds have passed or ``max_iterations`` rounds have run, whichever comes first.

    With ``time_limit=None`` and a ``max_iterations`` value the run is deterministic for a
    given ``seed``.
    """
    started = time.perf_counter()
    if time_limit is None and max_iterations is None:
        raise ValueError("set time_limit, max_iterations, or both")
    if time_limit is not None and time_limit < 0:
        raise ValueError("time_limit must be non-negative")
    if max_iterations is not None and max_iterations < 0:
        raise ValueError("max_iterations must be non-negative")
    if neighbors < 1:
        raise ValueError("neighbors must be at least 1")
    if max_segment < 1:
        raise ValueError("max_segment must be at least 1")
    if exact_up_to > EXACT_LIMIT:
        raise ValueError(f"exact_up_to cannot exceed {EXACT_LIMIT}")
    if init not in {"greedy", "nn", "random"}:
        raise ValueError("init must be 'greedy', 'nn' or 'random'")

    inst = instance
    n = inst.n
    args = (inst.kind, inst.xs, inst.ys, inst.matrix)

    def finish(
        tour: NDArray[np.int64],
        method: str,
        iterations: int = 0,
        start_length: float | None = None,
        history: list[tuple[float, float]] | None = None,
    ) -> Result:
        t = validate_tour(tour, n)
        return Result(
            tour=t,
            length=float(_kernels.tour_length(t, *args)),
            seconds=time.perf_counter() - started,
            iterations=iterations,
            method=method,
            start_length=start_length,
            history=history or [],
        )

    if n <= 3:
        return finish(np.arange(n, dtype=np.int64), "trivial")
    if n <= max(exact_up_to, 4):
        _, tour = _kernels.held_karp(n, *args)
        return finish(tour, "exact")

    _kernels.seed(seed)
    neigh = _kernels.candidates(n, neighbors, *args)
    if init == "greedy":
        tour = _kernels.greedy(n, neigh, *args)
    elif init == "nn":
        tour = _kernels.nearest_neighbor(n, seed % n, *args)
    else:
        tour = np.random.default_rng(seed).permutation(n).astype(np.int64)
    tour = np.ascontiguousarray(tour, dtype=np.int64)
    pos = np.empty(n, dtype=np.int64)
    pos[tour] = np.arange(n, dtype=np.int64)

    eps = 1e-7
    queue = np.empty(n, dtype=np.int64)
    inq = np.zeros(n, dtype=np.uint8)
    qs = np.zeros(2, dtype=np.int64)
    for c in tour:
        _kernels.push(queue, inq, qs, n, c)
    _kernels.local_search(tour, pos, n, *args, neigh, queue, inq, qs, eps)

    cur_len = float(_kernels.tour_length(tour, *args))
    start_len = cur_len
    best = tour.copy()
    best_len = cur_len
    history = [(time.perf_counter() - started, best_len)]
    if callback is not None:
        callback(history[0][0], best_len)

    backup = np.empty(n, dtype=np.int64)
    buf = np.empty(n, dtype=np.int64)
    iterations = 0
    chunk = 16
    while True:
        now = time.perf_counter()
        if time_limit is not None and now - started >= time_limit:
            break
        if max_iterations is not None and iterations >= max_iterations:
            break
        todo = chunk if max_iterations is None else min(chunk, max_iterations - iterations)
        t0 = time.perf_counter()
        cur_len, new_best = _kernels.ils(
            tour,
            pos,
            best,
            backup,
            buf,
            n,
            *args,
            neigh,
            queue,
            inq,
            qs,
            cur_len,
            best_len,
            todo,
            max_segment,
            eps,
        )
        elapsed = time.perf_counter() - t0
        iterations += todo
        if new_best < best_len - eps:
            best_len = new_best
            stamp = time.perf_counter() - started
            history.append((stamp, best_len))
            if callback is not None:
                callback(stamp, best_len)
        # Aim for chunks of about 20 ms so time limits are kept closely.
        if elapsed < 0.01:
            chunk = min(chunk * 2, 1 << 20)
        elif elapsed > 0.04 and chunk > 1:
            chunk //= 2

    return finish(best, "ils", iterations, start_len, history)


def exact(instance: Instance) -> Result:
    """Solve a small instance (up to 16 cities) to optimality with Held-Karp."""
    if instance.n > EXACT_LIMIT:
        raise InstanceError(f"exact solving is limited to {EXACT_LIMIT} cities")
    return solve(instance, time_limit=None, max_iterations=0, exact_up_to=EXACT_LIMIT)


def warmup() -> None:
    """Compile the kernels on a tiny instance so later timings exclude compilation."""
    rng = np.random.default_rng(0)
    for metric in ("EUCLIDEAN",):
        inst = Instance.from_coords(rng.random((30, 2)) * 100, metric=metric)
        solve(inst, time_limit=None, max_iterations=50)
        for init in ("nn", "random"):
            solve(inst, time_limit=None, max_iterations=5, init=init)
    solve(Instance.from_coords(rng.random((6, 2))), time_limit=None, max_iterations=0)
