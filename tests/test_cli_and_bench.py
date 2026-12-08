import json
from pathlib import Path

import numpy as np
import pytest

from tourforge import bench, cli, read_tour
from tourforge.instance import load, random_uniform, write_tsplib
from tourforge.solver import exact
from tourforge.tsplib import SETS, SHA256, FetchError, fetch


def test_random_then_solve_writes_a_valid_tour(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inst_path = tmp_path / "r.tsp"
    assert cli.main(["random", "120", "--seed", "3", "--out", str(inst_path)]) == 0
    tour_path = tmp_path / "r.tour"
    code = cli.main(
        [
            "solve",
            str(inst_path),
            "--iterations",
            "300",
            "--time",
            "30",
            "--out",
            str(tour_path),
            "--quiet",
            "--json",
        ]
    )
    assert code == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    tour = read_tour(tour_path)
    inst = load(inst_path)
    assert summary["n"] == 120
    assert summary["iterations"] == 300
    assert inst.tour_length(tour) == summary["length"]
    assert summary["tour"] == tour.tolist()


def test_lengths_print_without_scientific_notation() -> None:
    assert cli._fmt_length(14672600.0) == "14,672,600"
    assert cli._fmt_length(12.3456) == "12.346"


def test_errors_exit_with_status_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["solve", str(tmp_path / "missing.tsp")]) == 2
    assert "no such file" in capsys.readouterr().err


def test_plot(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    inst_path = tmp_path / "p.tsp"
    write_tsplib(inst_path, random_uniform(40, seed=1))
    tour_path = tmp_path / "p.tour"
    cli.main(["solve", str(inst_path), "--iterations", "50", "--out", str(tour_path), "--quiet"])
    png = tmp_path / "p.png"
    assert cli.main(["plot", str(inst_path), str(tour_path), "--out", str(png)]) == 0
    assert png.read_bytes()[:4] == b"\x89PNG"


def test_bench_reports_gaps_against_known_optima(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst = random_uniform(12, seed=8, scale=5000)
    path = tmp_path / "toy12.tsp"
    write_tsplib(path, inst)
    monkeypatch.setattr(bench, "fetch", lambda name, cache=None: path)
    monkeypatch.setitem(bench.OPTIMA, "toy12", exact(inst).length)
    rows = bench.run(["toy12"], time_limit=0.2, seeds=2)
    assert rows[0].best_gap == 0.0
    assert rows[0].optimal_runs == 2
    env = bench.environment("tourforge bench --instances toy12")
    text = bench.to_markdown(rows, env)
    assert "| toy12 | 12 | EUC_2D |" in text
    data = bench.to_json(rows, env)
    assert data["summary"]["instances_solved_optimally_in_every_run"] == 1.0


def test_bench_rejects_lengths_below_the_optimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "toy.tsp"
    write_tsplib(path, random_uniform(10, seed=1, scale=5000))
    monkeypatch.setattr(bench, "fetch", lambda name, cache=None: path)
    monkeypatch.setitem(bench.OPTIMA, "toy", 1e12)
    with pytest.raises(RuntimeError, match="below the published optimum"):
        bench.run(["toy"], time_limit=0.1, seeds=1)


def test_tables_are_consistent() -> None:
    for names in SETS.values():
        for name in names:
            assert name in SHA256
            assert name in bench.OPTIMA
    with pytest.raises(FetchError, match="not in the pinned table"):
        fetch("nosuch")


def test_fetch_rejects_a_tampered_cache_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "eil51.tsp").write_text("tampered")

    def no_network(*args: object, **kwargs: object) -> None:
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", no_network)
    with pytest.raises(FetchError, match="could not download"):
        fetch("eil51", tmp_path)


@pytest.mark.network
def test_fetch_and_solve_eil51(tmp_path: Path) -> None:
    path = fetch("eil51", tmp_path)
    inst = load(path)
    assert inst.n == 51
    from tourforge import solve

    # A round count, not seconds: the first call also compiles the kernels.
    res = solve(inst, time_limit=None, max_iterations=5000, seed=0)
    assert res.length == 426
    assert np.unique(res.tour).shape[0] == 51
