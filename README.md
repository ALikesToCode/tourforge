# tourforge

Fast heuristics for the symmetric travelling salesman problem, in Python with Numba-compiled
kernels. It reads TSPLIB's common 2D distance types and every explicit-matrix format, applies
TSPLIB's exact rounding rules, and checks itself against the published optimal tour lengths.

```console
$ tourforge solve pr1002.tsp --time 10 --out pr1002.tour --quiet
pr1002: length 260,031 (ils, 219,824 rounds, 10.02s)
```

The optimum for pr1002 is 259,045, so that tour is 0.38% longer.

![The pr1002 tour after 10 seconds](docs/pr1002.png)

## Results

All 46 instances come from TSPLIB and have published optimal lengths. Each run is one thread
on an Intel Core Ultra 9 285HX laptop CPU, which was shared with other jobs: the load average
was about 40 on 24 logical CPUs, so a quiet machine should do at least as well.

| Set | Cities | Time per run | Runs | Mean gap to optimum | Optimum reached |
|---|---|---|---|---|---|
| [classic](benchmarks/classic.md), 34 instances | 16 to 1,002 | 5 s | seeds 0, 1, 2 | 0.093% (largest 0.88%, dsj1000) | in some run on 28, in every run on 23 |
| [large](benchmarks/large.md), 12 instances | 1,060 to 5,915 | 30 s | seeds 0, 1 | 0.77% (largest 3.37%, d1291) | none |

The linked tables give each instance's best, mean and worst gap, plus the gap after local
search alone. JSON files with the same data sit beside them.

Reaching the published optimum exactly is also the check on the distance code. GEO
(ulysses16, ulysses22, gr96), ATT (att48), EUC_2D, and the explicit `FULL_MATRIX`,
`UPPER_ROW`, `UPPER_DIAG_ROW` and `LOWER_DIAG_ROW` formats (bays29, brazil58, si175, fri26,
dantzig42, gr120) all hit their optimum to the unit. The benchmark refuses any length below a
published optimum, because that would mean a wrong rounding rule.

Reproduce:

```bash
tourforge bench --set classic --time 5 --seeds 3 --markdown classic.md --json classic.json
tourforge bench --set large --time 30 --seeds 2 --markdown large.md --json large.json
```

## Install

Requires Python 3.11 or newer.

```bash
pip install "tourforge[plot] @ git+https://github.com/ALikesToCode/tourforge"
# or, from a clone
uv sync --extra plot
```

The first call compiles the kernels (about 10 seconds); Numba caches the result, so later runs
start at once.

## Use it

### Command line

```bash
tourforge fetch pcb442                              # download one TSPLIB instance (checksummed)
tourforge solve ~/.cache/tourforge/pcb442.tsp --time 10 --out pcb442.tour
tourforge plot ~/.cache/tourforge/pcb442.tsp pcb442.tour --out pcb442.png
tourforge random 5000 --clustered --seed 1 --out c5000.tsp
tourforge bench --set smoke --time 2 --seeds 2      # gap to the optimum on six small instances
```

`solve` prints each improvement to stderr, then a summary line; `--json` prints the summary and
the tour as JSON. `--iterations N` stops after N search rounds; when those rounds finish
inside `--time`, the run is reproducible for a given `--seed`.

Input files: TSPLIB `.tsp` (or `.tsp.gz`), JSON with `{"coords": [[x, y], ...]}` or
`{"matrix": [[...]]}`, and CSV or text with one `x,y` pair per line.

### Python

```python
import numpy as np
from tourforge import Instance, load, solve

inst = Instance.from_coords(np.random.default_rng(0).random((2000, 2)))
result = solve(inst, time_limit=5.0, seed=0)
print(result.length, result.iterations, result.tour[:10])

pr = load("pr1002.tsp")
print(solve(pr, time_limit=None, max_iterations=50_000, seed=1).length)  # deterministic
```

`solve` returns the tour, its length (recomputed from the tour, not accumulated), the number of
rounds, the starting length and the history of improvements. `callback=` receives
`(seconds, length)` at each improvement.

## How it works

1. **Candidate lists.** Each city keeps its 10 nearest neighbours. Distances are computed on
   demand from coordinates, so memory stays linear except for explicit-matrix instances.
2. **Greedy construction.** Candidate edges are added shortest first when they keep every
   degree at most two and close no cycle (union-find); the remaining path fragments are joined
   nearest end first.
3. **Local search.** A queue holds the cities whose surroundings changed. For each one the
   search tries 2-opt moves (new edge to a neighbour shorter than the edge it replaces) and
   Or-opt moves (relocate a run of one to three cities, either way round, next to a
   neighbour). Every move is written as a sequence of 2-opt moves on undirected edges, so it
   stays correct whichever way the tour array is oriented, and each reversal flips the shorter
   side of the tour.
4. **Iterated local search.** A kick swaps two adjacent random segments of up to 50 cities
   (a local double bridge), the queue repairs the damage, and the new tour is kept if it is no
   longer than the current one. Kicks are local, so a round costs microseconds, not a full
   pass over the tour.
5. **Exact solving.** Instances of up to 12 cities (configurable up to 16) are solved exactly
   with the Held-Karp dynamic programme.

Time limits are checked between batches of rounds sized to take about 20 ms each.

## Supported distances

| TSPLIB type | Rule |
|---|---|
| `EUC_2D` | nearest integer of the Euclidean distance |
| `CEIL_2D` | Euclidean distance rounded up |
| `ATT` | pseudo-Euclidean distance of the att instances |
| `GEO` | great-circle distance on TSPLIB's idealised Earth, in whole kilometres |
| `MAN_2D`, `MAX_2D` | Manhattan and maximum metrics, nearest integer |
| `EXPLICIT` | `FULL_MATRIX` and all eight triangular row and column formats |

Coordinates passed from Python can also use exact, unrounded Euclidean distances. Asymmetric
(ATSP), 3D and the other TSPLIB problem types are rejected with a clear error.

## Tests

`pytest` runs 71 tests in a few seconds once the kernels are compiled. The property tests
(Hypothesis) check that:

- every 2-opt and Or-opt move swaps exactly the intended edges and changes the tour length by
  exactly the predicted amount;
- with full candidate lists, the local search leaves no improving 2-opt move and no improving
  Or-opt move its pruning rule admits (checked by brute force);
- Held-Karp agrees with brute-force enumeration;
- each TSPLIB distance type matches a direct transcription of its definition, and each
  explicit-matrix format round-trips;
- iterated local search reaches the Held-Karp optimum on 15-city instances.

`pytest -m network` also downloads `eil51` and checks the solver reaches its optimum (426).
CI runs lint, mypy (strict), the tests on Linux, macOS and Windows, a benchmark smoke run that
fails above a 1% gap, and an install of the built wheel into a clean environment.

## Limitations

- The tour is an array, so a 2-opt reversal costs up to n/2 swaps. That is fine to a few
  thousand cities; beyond about 10,000 a doubly linked list or a splay tree would serve
  better.
- There is no Lin-Kernighan move. LKH and Concorde reach far smaller gaps on large instances.
- On d1291 both runs stopped about 3.4% above the optimum, far worse than on any other
  instance. The local kicks do not get out of that local optimum. A deeper move such as
  Or-3opt or Lin-Kernighan, or occasional restarts, is the next thing to try.
- Runs are single-threaded, and time-limited results depend on the machine and its load.

## Data

Benchmark instances come from TSPLIB (G. Reinelt, *TSPLIB: A Traveling Salesman Problem
Library*, ORSA Journal on Computing 3(4), 1991). They are not included here: `tourforge fetch`
downloads them from the GitHub mirror [mastqe/tsplib](https://github.com/mastqe/tsplib) at
commit `7755413`, and checks each file's SHA-256 before use. The optimal lengths are the
published TSPLIB values listed in that mirror.

## License

Source-available, not open source: free for noncommercial use, no AI training, and no rights for Anthropic, OpenAI, Google or Meta. See [LICENSE](LICENSE). Versions published before this change stay under the MIT License.
