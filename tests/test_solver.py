import time

import numpy as np
import pytest

from tourforge import Instance, exact, random_clustered, random_uniform, solve


@pytest.mark.parametrize("seed", range(6))
def test_ils_finds_the_optimum_of_small_instances(seed: int) -> None:
    inst = random_uniform(15, seed=seed, scale=10_000)
    opt = exact(inst)
    assert opt.method == "exact"
    res = solve(inst, time_limit=None, max_iterations=3000, seed=seed, exact_up_to=4)
    assert res.method == "ils"
    assert res.length == opt.length


def test_exact_is_used_for_tiny_instances_and_trivial_cases() -> None:
    assert solve(random_uniform(9, seed=1)).method == "exact"
    for n in (1, 2, 3):
        res = solve(random_uniform(n, seed=1))
        assert res.method == "trivial"
        assert sorted(res.tour.tolist()) == list(range(n))
    with pytest.raises(Exception, match="limited to 16"):
        exact(random_uniform(17))


def test_runs_are_deterministic_by_iteration_count() -> None:
    inst = random_clustered(300, seed=4)
    a = solve(inst, time_limit=None, max_iterations=2000, seed=11)
    b = solve(inst, time_limit=None, max_iterations=2000, seed=11)
    np.testing.assert_array_equal(a.tour, b.tour)
    assert a.length == b.length
    assert a.iterations == 2000


def test_search_improves_on_the_starting_tour() -> None:
    inst = random_uniform(500, seed=2)
    res = solve(inst, time_limit=None, max_iterations=20_000, seed=0)
    assert res.start_length is not None
    assert res.length < res.start_length
    lengths = [length for _, length in res.history]
    assert lengths == sorted(lengths, reverse=True)
    assert lengths[-1] == res.length


@pytest.mark.parametrize("init", ["greedy", "nn", "random"])
def test_inits(init: str) -> None:
    inst = random_uniform(200, seed=3)
    res = solve(inst, time_limit=None, max_iterations=500, init=init)
    assert sorted(res.tour.tolist()) == list(range(200))
    assert inst.tour_length(res.tour) == res.length


def test_time_limit_is_kept() -> None:
    inst = random_uniform(2000, seed=5)
    solve(inst, time_limit=None, max_iterations=10)  # compile and warm caches first
    t0 = time.perf_counter()
    res = solve(inst, time_limit=0.5)
    wall = time.perf_counter() - t0
    assert res.seconds < 1.5
    assert wall < 1.5


def test_callback_sees_every_improvement() -> None:
    seen: list[float] = []
    res = solve(
        random_uniform(300, seed=6),
        time_limit=None,
        max_iterations=5000,
        callback=lambda s, length: seen.append(length),
    )
    assert seen == [length for _, length in res.history]


def test_degenerate_layouts() -> None:
    same = Instance.from_coords(np.zeros((40, 2)))
    assert solve(same, time_limit=None, max_iterations=100).length == 0.0
    line = Instance.from_coords(np.column_stack([np.arange(60.0), np.zeros(60)]))
    assert solve(line, time_limit=None, max_iterations=500).length == pytest.approx(118.0)


def test_exact_euclidean_metric() -> None:
    rng = np.random.default_rng(9)
    inst = Instance.from_coords(rng.random((14, 2)))
    assert solve(inst, time_limit=None, max_iterations=2000, exact_up_to=4).length == (
        pytest.approx(exact(inst).length)
    )


def test_matrix_instance() -> None:
    rng = np.random.default_rng(10)
    upper = np.triu(rng.integers(1, 1000, size=(40, 40)), 1).astype(float)
    inst = Instance.from_matrix(upper + upper.T)
    res = solve(inst, time_limit=None, max_iterations=3000)
    assert sorted(res.tour.tolist()) == list(range(40))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"time_limit": None},
        {"time_limit": -1.0},
        {"max_iterations": -1},
        {"neighbors": 0},
        {"max_segment": 0},
        {"exact_up_to": 20},
        {"init": "christofides"},
    ],
)
def test_bad_arguments(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        solve(random_uniform(30), **kwargs)  # type: ignore[arg-type]
