"""Command line interface: ``tourforge solve | bench | fetch | random | plot``."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from tourforge import __version__
from tourforge.instance import (
    InstanceError,
    load,
    random_clustered,
    random_uniform,
    read_tour,
    write_tour,
    write_tsplib,
)


def _fmt_length(length: float) -> str:
    """Whole lengths with thousands separators, others to three decimals."""
    return f"{length:,.0f}" if float(length).is_integer() else f"{length:,.3f}"


def _cmd_solve(args: argparse.Namespace) -> int:
    from tourforge.solver import solve, warmup

    inst = load(args.input)
    if not args.include_compile:
        warmup()

    def report(seconds: float, length: float) -> None:
        if not args.quiet:
            print(f"{seconds:9.3f}s  {_fmt_length(length)}", file=sys.stderr)

    res = solve(
        inst,
        time_limit=args.time,
        max_iterations=args.iterations,
        seed=args.seed,
        init=args.init,
        neighbors=args.neighbors,
        callback=report,
    )
    if args.out:
        write_tour(args.out, res.tour, name=inst.name, length=res.length)
    summary = {
        "instance": inst.name,
        "n": inst.n,
        "distance": inst.kind_name,
        "length": res.length,
        "method": res.method,
        "iterations": res.iterations,
        "seconds": round(res.seconds, 3),
        "seed": args.seed,
    }
    if args.json:
        summary["tour"] = res.tour.tolist()
        print(json.dumps(summary))
    else:
        print(
            f"{inst.name}: length {_fmt_length(res.length)} "
            f"({res.method}, {res.iterations:,} rounds, {res.seconds:.2f}s)"
        )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from tourforge import bench
    from tourforge.tsplib import SETS

    names = [s for s in args.instances.split(",") if s] if args.instances else SETS[args.set]
    command = "tourforge " + shlex.join(args.argv) if args.record_command else "tourforge bench"
    rows = bench.run(
        names,
        time_limit=args.time,
        seeds=args.seeds,
        cache_dir=args.cache,
        progress=lambda line: print(line, file=sys.stderr),
    )
    env = bench.environment(command)
    text = bench.to_markdown(rows, env)
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(bench.to_json(rows, env), indent=2) + "\n")
    print(text)
    if args.max_gap is not None:
        worst = max(rows, key=lambda r: r.mean_gap)
        if worst.mean_gap > args.max_gap:
            print(
                f"FAIL: {worst.name} mean gap {worst.mean_gap:.3f}% exceeds {args.max_gap}%",
                file=sys.stderr,
            )
            return 1
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    from tourforge.tsplib import fetch

    for name in args.names:
        print(fetch(name, args.cache))
    return 0


def _cmd_random(args: argparse.Namespace) -> int:
    make = random_clustered if args.clustered else random_uniform
    inst = make(args.n, seed=args.seed)
    write_tsplib(args.out, inst)
    print(args.out)
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from tourforge.plot import plot_tour

    inst = load(args.input)
    plot_tour(inst, read_tour(args.tour), args.out, title=args.title)
    print(args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tourforge", description=__doc__)
    p.add_argument("--version", action="version", version=f"tourforge {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("solve", help="solve an instance file")
    s.add_argument("input", help="TSPLIB .tsp(.gz), .json, .csv or .txt file")
    s.add_argument("--time", type=float, default=10.0, help="time limit in seconds (default 10)")
    s.add_argument("--iterations", type=int, default=None, help="stop after this many rounds")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--init", choices=["greedy", "nn", "random"], default="greedy")
    s.add_argument("--neighbors", type=int, default=10, help="candidate list size (default 10)")
    s.add_argument("--out", help="write the tour in TSPLIB .tour format")
    s.add_argument("--json", action="store_true", help="print a JSON summary with the tour")
    s.add_argument("--quiet", action="store_true", help="do not print improvements")
    s.add_argument(
        "--include-compile",
        action="store_true",
        help="count JIT compilation in the time limit instead of compiling first",
    )
    s.set_defaults(func=_cmd_solve)

    b = sub.add_parser("bench", help="benchmark on TSPLIB instances with known optima")
    b.add_argument("--set", choices=["smoke", "classic", "large"], default="smoke")
    b.add_argument("--instances", help="comma-separated instance names instead of a set")
    b.add_argument("--time", type=float, default=5.0, help="seconds per run (default 5)")
    b.add_argument("--seeds", type=int, default=3, help="runs per instance (default 3)")
    b.add_argument("--cache", type=Path, default=None, help="download cache directory")
    b.add_argument("--markdown", help="write the result table to this file")
    b.add_argument("--json", help="write full results to this JSON file")
    b.add_argument("--max-gap", type=float, default=None, help="exit 1 if a mean gap exceeds this")
    b.add_argument(
        "--no-record-command",
        dest="record_command",
        action="store_false",
        help="do not copy the command line into the report",
    )
    b.set_defaults(func=_cmd_bench)

    f = sub.add_parser("fetch", help="download and checksum TSPLIB instances")
    f.add_argument("names", nargs="+")
    f.add_argument("--cache", type=Path, default=None)
    f.set_defaults(func=_cmd_fetch)

    r = sub.add_parser("random", help="write a random EUC_2D instance")
    r.add_argument("n", type=int)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--clustered", action="store_true", help="Gaussian clusters, not uniform")
    r.add_argument("--out", required=True)
    r.set_defaults(func=_cmd_random)

    pl = sub.add_parser("plot", help="draw a tour (needs tourforge[plot])")
    pl.add_argument("input")
    pl.add_argument("tour", help="TSPLIB .tour file")
    pl.add_argument("--out", required=True, help="PNG or SVG path")
    pl.add_argument("--title")
    pl.set_defaults(func=_cmd_plot)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = argv
    try:
        code: int = args.func(args)
    except (InstanceError, ValueError, RuntimeError) as exc:
        print(f"tourforge: error: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
