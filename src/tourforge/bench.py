"""Benchmark against TSPLIB instances with known optimal tour lengths."""

from __future__ import annotations

import datetime as _dt
import os
import platform
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numba
import numpy as np

from tourforge import __version__
from tourforge.instance import load
from tourforge.solver import solve, warmup
from tourforge.tsplib import OPTIMA, fetch


@dataclass
class BenchRow:
    """Results for one instance over several seeded runs."""

    name: str
    n: int
    kind: str
    optimum: float
    runs: int
    time_limit: float
    local_search_gap: float
    best_gap: float
    mean_gap: float
    worst_gap: float
    optimal_runs: int
    mean_iterations: float
    mean_seconds: float


def gap(length: float, optimum: float) -> float:
    """Percentage above the optimum."""
    return 100.0 * (length - optimum) / optimum


def run(
    names: Sequence[str],
    *,
    time_limit: float,
    seeds: int,
    cache_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[BenchRow]:
    """Solve each instance ``seeds`` times with seeds ``0..seeds-1``."""
    if seeds < 1:
        raise ValueError("seeds must be at least 1")
    warmup()
    rows = []
    for name in names:
        if name not in OPTIMA:
            raise ValueError(f"no known optimum for {name!r}")
        inst = load(fetch(name, cache_dir))
        opt = float(OPTIMA[name])
        results = [solve(inst, time_limit=time_limit, seed=s) for s in range(seeds)]
        lengths = [r.length for r in results]
        if min(lengths) < opt - 1e-6:
            raise RuntimeError(
                f"{name}: found length {min(lengths)} below the published optimum {opt}; "
                "the distance function or the optimum table is wrong"
            )
        start = results[0].start_length if results[0].start_length is not None else lengths[0]
        row = BenchRow(
            name=name,
            n=inst.n,
            kind=inst.kind_name,
            optimum=opt,
            runs=seeds,
            time_limit=time_limit,
            local_search_gap=gap(start, opt),
            best_gap=gap(min(lengths), opt),
            mean_gap=gap(statistics.fmean(lengths), opt),
            worst_gap=gap(max(lengths), opt),
            optimal_runs=sum(1 for v in lengths if v <= opt + 1e-6),
            mean_iterations=statistics.fmean(r.iterations for r in results),
            mean_seconds=statistics.fmean(r.seconds for r in results),
        )
        rows.append(row)
        if progress is not None:
            progress(
                f"{name:>10}  n={row.n:<5} mean gap {row.mean_gap:6.3f}%  "
                f"best {row.best_gap:6.3f}%  optimal {row.optimal_runs}/{seeds}"
            )
    return rows


def environment(command: str) -> dict[str, Any]:
    """Facts about the machine and software a benchmark ran on."""
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        load_avg: list[float] | None = [round(v, 1) for v in os.getloadavg()]
    except (OSError, AttributeError):
        load_avg = None
    return {
        "date_utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d %H:%M"),
        "tourforge": __version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "numba": numba.__version__,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "load_average_at_end": load_avg,
        "os": platform.platform(),
        "command": command,
    }


def summary(rows: Sequence[BenchRow]) -> dict[str, float]:
    return {
        "instances": float(len(rows)),
        "mean_of_mean_gaps": statistics.fmean(r.mean_gap for r in rows),
        "max_mean_gap": max(r.mean_gap for r in rows),
        "instances_solved_optimally_in_some_run": float(sum(r.optimal_runs > 0 for r in rows)),
        "instances_solved_optimally_in_every_run": float(
            sum(r.optimal_runs == r.runs for r in rows)
        ),
    }


def to_markdown(rows: Sequence[BenchRow], env: dict[str, Any]) -> str:
    s = summary(rows)
    out = [
        f"Run on {env['date_utc']} UTC with `{env['command']}`.",
        "",
        f"Machine: {env['cpu']}, {env['logical_cpus']} logical CPUs, single-threaded run; "
        f"load average at the end {env['load_average_at_end']}. Python {env['python']}, "
        f"NumPy {env['numpy']}, Numba {env['numba']}, tourforge {env['tourforge']}.",
        "",
        "Gap is the percentage above the published optimal tour length. "
        '"Local search" is the gap after greedy construction plus 2-opt and Or-opt, before '
        "any iterated local search (seed 0).",
        "",
        "| Instance | n | Distance | Optimum | Local search | Best | Mean | Worst "
        "| Optimal runs | Mean ILS rounds |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            f"| {r.name} | {r.n} | {r.kind} | {r.optimum:.0f} | {r.local_search_gap:.2f}% "
            f"| {r.best_gap:.3f}% | {r.mean_gap:.3f}% | {r.worst_gap:.3f}% "
            f"| {r.optimal_runs}/{r.runs} | {r.mean_iterations:,.0f} |"
        )
    out += [
        "",
        f"Over {s['instances']:.0f} instances: mean gap {s['mean_of_mean_gaps']:.3f}%, "
        f"largest mean gap {s['max_mean_gap']:.3f}%, optimum reached in at least one run on "
        f"{s['instances_solved_optimally_in_some_run']:.0f} and in every run on "
        f"{s['instances_solved_optimally_in_every_run']:.0f}.",
        "",
    ]
    return "\n".join(out)


def to_json(rows: Sequence[BenchRow], env: dict[str, Any]) -> dict[str, Any]:
    return {"environment": env, "summary": summary(rows), "rows": [asdict(r) for r in rows]}
