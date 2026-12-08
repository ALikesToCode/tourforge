"""Problem instances: TSPLIB files, coordinate lists and distance matrices.

An :class:`Instance` keeps distances implicit when it can. Coordinate instances store the
coordinates and a distance kind; the compiled kernels compute each distance on demand with
the exact rounding rule TSPLIB defines for that kind, so published optimal tour lengths are
reproduced to the unit. Only explicit instances store a full matrix.
"""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Distance kinds understood by the kernels. The numbers are part of the kernel contract.
MATRIX = 0
EUCLIDEAN = 1  # exact Euclidean distance, no rounding
EUC_2D = 2  # TSPLIB: nearest integer of the Euclidean distance
CEIL_2D = 3  # TSPLIB: Euclidean distance rounded up
ATT = 4  # TSPLIB: pseudo-Euclidean distance of the att instances
GEO = 5  # TSPLIB: great-circle distance on the idealised Earth, whole kilometres
MAN_2D = 6  # TSPLIB: Manhattan distance, nearest integer
MAX_2D = 7  # TSPLIB: maximum metric, nearest integer

KIND_NAMES = {
    MATRIX: "EXPLICIT",
    EUCLIDEAN: "EUCLIDEAN",
    EUC_2D: "EUC_2D",
    CEIL_2D: "CEIL_2D",
    ATT: "ATT",
    GEO: "GEO",
    MAN_2D: "MAN_2D",
    MAX_2D: "MAX_2D",
}
_COORD_KINDS = {name: kind for kind, name in KIND_NAMES.items() if kind != MATRIX}

_TSPLIB_PI = 3.141592  # TSPLIB fixes this value of pi for GEO instances

_SECTIONS = {
    "NODE_COORD_SECTION",
    "EDGE_WEIGHT_SECTION",
    "DISPLAY_DATA_SECTION",
    "TOUR_SECTION",
    "DEPOT_SECTION",
    "DEMAND_SECTION",
    "FIXED_EDGES_SECTION",
    "EDGE_DATA_SECTION",
    "EOF",
}

_PLACEHOLDER_MATRIX = np.zeros((1, 1), dtype=np.float64)
_EMPTY = np.zeros(0, dtype=np.float64)


class InstanceError(ValueError):
    """Raised when an instance file or array cannot be used."""


@dataclass(frozen=True, eq=False)
class Instance:
    """A symmetric travelling salesman instance.

    Attributes:
        name: Instance name, from the file or given by the caller.
        kind: One of the distance kind constants in this module.
        xs, ys: Coordinates for coordinate kinds. For ``GEO`` they hold latitude and
            longitude already converted to radians. Empty for ``MATRIX``.
        matrix: Full ``(n, n)`` distance matrix for ``MATRIX``, a ``(1, 1)`` placeholder
            otherwise.
        display: ``(n, 2)`` coordinates for drawing the tour, when known.
        comment: The TSPLIB ``COMMENT`` line, if any.
    """

    name: str
    kind: int
    xs: NDArray[np.float64]
    ys: NDArray[np.float64]
    matrix: NDArray[np.float64]
    display: NDArray[np.float64] | None = None
    comment: str = ""

    @property
    def n(self) -> int:
        """Number of cities."""
        if self.kind == MATRIX:
            return int(self.matrix.shape[0])
        return int(self.xs.shape[0])

    @property
    def kind_name(self) -> str:
        return KIND_NAMES[self.kind]

    def distance(self, i: int, j: int) -> float:
        """Distance between cities ``i`` and ``j`` (0-based)."""
        from tourforge import _kernels

        return float(_kernels.dist(i, j, self.kind, self.xs, self.ys, self.matrix))

    def tour_length(self, tour: ArrayLike) -> float:
        """Length of a closed tour given as a permutation of ``0..n-1``."""
        from tourforge import _kernels

        t = validate_tour(tour, self.n)
        return float(_kernels.tour_length(t, self.kind, self.xs, self.ys, self.matrix))

    @classmethod
    def from_coords(
        cls, coords: ArrayLike, *, metric: str = "EUCLIDEAN", name: str = "coords"
    ) -> Instance:
        """Build an instance from an ``(n, 2)`` array of coordinates.

        ``metric`` is ``"EUCLIDEAN"`` (exact distances) or one of the TSPLIB coordinate
        types: ``EUC_2D``, ``CEIL_2D``, ``ATT``, ``GEO``, ``MAN_2D``, ``MAX_2D``.
        """
        pts = np.asarray(coords, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise InstanceError(f"coordinates must have shape (n, 2), got {pts.shape}")
        if pts.shape[0] < 1:
            raise InstanceError("an instance needs at least one city")
        if not np.all(np.isfinite(pts)):
            raise InstanceError("coordinates must be finite numbers")
        key = metric.upper()
        if key not in _COORD_KINDS:
            raise InstanceError(
                f"unknown metric {metric!r}; use one of {', '.join(sorted(_COORD_KINDS))}"
            )
        kind = _COORD_KINDS[key]
        xs = np.ascontiguousarray(pts[:, 0])
        ys = np.ascontiguousarray(pts[:, 1])
        if kind == GEO:
            xs, ys = _geo_radians(xs), _geo_radians(ys)
        return cls(name, kind, xs, ys, _PLACEHOLDER_MATRIX, display=pts.copy())

    @classmethod
    def from_matrix(
        cls,
        matrix: ArrayLike,
        *,
        name: str = "matrix",
        display: ArrayLike | None = None,
        comment: str = "",
    ) -> Instance:
        """Build an instance from a full symmetric distance matrix."""
        m = np.array(matrix, dtype=np.float64)
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise InstanceError(f"distance matrix must be square, got shape {m.shape}")
        if m.shape[0] < 1:
            raise InstanceError("an instance needs at least one city")
        if not np.all(np.isfinite(m)):
            raise InstanceError("distance matrix must contain finite numbers")
        if np.any(m < 0):
            raise InstanceError("distances must be non-negative")
        if not np.allclose(m, m.T, rtol=0.0, atol=1e-9):
            raise InstanceError("distance matrix is not symmetric; asymmetric TSP is not supported")
        np.fill_diagonal(m, 0.0)
        disp = None if display is None else np.asarray(display, dtype=np.float64)
        if disp is not None and disp.shape != (m.shape[0], 2):
            raise InstanceError("display coordinates must have shape (n, 2)")
        return cls(name, MATRIX, _EMPTY, _EMPTY, m, display=disp, comment=comment)


def _geo_radians(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert TSPLIB DDD.MM values (degrees and minutes) to radians, as TSPLIB defines."""
    deg = np.trunc(values)
    minutes = values - deg
    return np.ascontiguousarray(_TSPLIB_PI * (deg + 5.0 * minutes / 3.0) / 180.0)


def validate_tour(tour: ArrayLike, n: int) -> NDArray[np.int64]:
    """Return ``tour`` as an int64 array after checking it visits every city once."""
    t = np.asarray(tour)
    if t.ndim != 1 or t.shape[0] != n:
        raise InstanceError(f"tour must list {n} cities, got shape {t.shape}")
    if not np.issubdtype(t.dtype, np.integer) and not np.all(np.mod(t, 1) == 0):
        raise InstanceError("tour entries must be integers")
    t = t.astype(np.int64)
    if n and (t.min() < 0 or t.max() >= n):
        raise InstanceError("tour contains a city index out of range")
    if np.unique(t).shape[0] != n:
        raise InstanceError("tour visits some city more than once")
    return np.ascontiguousarray(t)


# --------------------------------------------------------------------------- TSPLIB


def _open_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


def _split_header(line: str) -> tuple[str, str] | None:
    if ":" in line:
        key, _, value = line.partition(":")
        return key.strip().upper(), value.strip()
    return None


def parse_tsplib(text: str, *, fallback_name: str = "tsplib") -> Instance:
    """Parse a symmetric TSPLIB ``.tsp`` file."""
    header: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        word = line.split()[0].rstrip(":").upper()
        if word in _SECTIONS:
            current = word
            if word == "EOF":
                break
            sections.setdefault(word, [])
            # Some files put data on the section line itself; keep anything after the keyword.
            rest = line[len(line.split()[0]) :].strip().lstrip(":").strip()
            if rest:
                sections[word].append(rest)
            continue
        kv = _split_header(line) if current is None else None
        if kv is not None:
            header[kv[0]] = kv[1]
            continue
        if current is None:
            raise InstanceError(f"unexpected line outside any section: {line[:60]!r}")
        sections[current].append(line)

    name = header.get("NAME", fallback_name) or fallback_name
    problem_type = header.get("TYPE", "TSP").upper()
    if not problem_type.startswith("TSP"):
        raise InstanceError(
            f"only symmetric TSP instances are supported, file has TYPE {problem_type}"
        )
    try:
        n = int(header["DIMENSION"])
    except (KeyError, ValueError) as exc:
        raise InstanceError("TSPLIB file has no valid DIMENSION") from exc
    if n < 1:
        raise InstanceError("DIMENSION must be positive")
    weight_type = header.get("EDGE_WEIGHT_TYPE", "").upper()
    comment = header.get("COMMENT", "")

    display = None
    if "DISPLAY_DATA_SECTION" in sections:
        display = _read_coords(sections["DISPLAY_DATA_SECTION"], n, "DISPLAY_DATA_SECTION")

    if weight_type == "EXPLICIT":
        fmt = header.get("EDGE_WEIGHT_FORMAT", "").upper()
        if "EDGE_WEIGHT_SECTION" not in sections:
            raise InstanceError("EXPLICIT instance without EDGE_WEIGHT_SECTION")
        values = _numbers(sections["EDGE_WEIGHT_SECTION"])
        matrix = explicit_matrix(fmt, values, n)
        if display is None and "NODE_COORD_SECTION" in sections:
            display = _read_coords(sections["NODE_COORD_SECTION"], n, "NODE_COORD_SECTION")
        inst = Instance.from_matrix(matrix, name=name, display=display, comment=comment)
        return inst

    if weight_type not in _COORD_KINDS or weight_type == "EUCLIDEAN":
        raise InstanceError(f"EDGE_WEIGHT_TYPE {weight_type or '(missing)'} is not supported")
    if "NODE_COORD_SECTION" not in sections:
        raise InstanceError(f"{weight_type} instance without NODE_COORD_SECTION")
    coords = _read_coords(sections["NODE_COORD_SECTION"], n, "NODE_COORD_SECTION")
    inst = Instance.from_coords(coords, metric=weight_type, name=name)
    return Instance(inst.name, inst.kind, inst.xs, inst.ys, inst.matrix, coords, comment)


def _numbers(lines: Iterable[str]) -> NDArray[np.float64]:
    try:
        return np.array([float(tok) for line in lines for tok in line.split()], dtype=np.float64)
    except ValueError as exc:
        raise InstanceError(f"non-numeric value in a data section: {exc}") from exc


def _read_coords(lines: Sequence[str], n: int, section: str) -> NDArray[np.float64]:
    coords = np.full((n, 2), np.nan)
    seen = 0
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            raise InstanceError(f"{section}: expected 'id x y', got {line[:60]!r}")
        try:
            idx = int(parts[0]) - 1
            x, y = float(parts[1]), float(parts[2])
        except ValueError as exc:
            raise InstanceError(f"{section}: bad line {line[:60]!r}") from exc
        if not 0 <= idx < n:
            raise InstanceError(f"{section}: node id {idx + 1} outside 1..{n}")
        coords[idx] = (x, y)
        seen += 1
    if seen != n or np.isnan(coords).any():
        raise InstanceError(f"{section}: expected {n} nodes, found {seen}")
    return coords


def explicit_matrix(fmt: str, values: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    """Expand a TSPLIB ``EDGE_WEIGHT_SECTION`` into a full symmetric matrix."""
    # Column-wise formats of a symmetric matrix list the same sequence as a row-wise
    # format of the other triangle.
    aliases = {
        "UPPER_COL": "LOWER_ROW",
        "LOWER_COL": "UPPER_ROW",
        "UPPER_DIAG_COL": "LOWER_DIAG_ROW",
        "LOWER_DIAG_COL": "UPPER_DIAG_ROW",
    }
    fmt = aliases.get(fmt, fmt)
    m = np.zeros((n, n), dtype=np.float64)
    if fmt == "FULL_MATRIX":
        if values.size != n * n:
            raise InstanceError(f"FULL_MATRIX needs {n * n} values, found {values.size}")
        m = values.reshape(n, n).copy()
        if not np.allclose(m, m.T, rtol=0.0, atol=1e-9):
            raise InstanceError("FULL_MATRIX is not symmetric; asymmetric TSP is not supported")
        return m
    index_sets = {
        "UPPER_ROW": np.triu_indices(n, 1),
        "LOWER_ROW": np.tril_indices(n, -1),
        "UPPER_DIAG_ROW": np.triu_indices(n, 0),
        "LOWER_DIAG_ROW": np.tril_indices(n, 0),
    }
    if fmt not in index_sets:
        raise InstanceError(f"EDGE_WEIGHT_FORMAT {fmt or '(missing)'} is not supported")
    rows, cols = index_sets[fmt]
    if values.size != rows.size:
        raise InstanceError(f"{fmt} needs {rows.size} values for n={n}, found {values.size}")
    m[rows, cols] = values
    m[cols, rows] = values
    np.fill_diagonal(m, 0.0)
    return m


# --------------------------------------------------------------------------- loading


def load(path: str | Path) -> Instance:
    """Load an instance from a file.

    Supported: TSPLIB ``.tsp`` (optionally gzipped); ``.json`` with ``{"coords": [[x, y],
    ...]}`` or ``{"matrix": [[...], ...]}`` and an optional ``"metric"``; ``.csv`` or
    ``.txt`` with one ``x,y`` or ``x y`` pair per line (exact Euclidean distances).
    """
    p = Path(path)
    if not p.is_file():
        raise InstanceError(f"no such file: {p}")
    suffixes = [s.lower() for s in p.suffixes]
    stem = p.name.split(".")[0]
    if ".tsp" in suffixes:
        return parse_tsplib(_open_text(p), fallback_name=stem)
    if suffixes and suffixes[-1] == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise InstanceError("JSON instance must be an object with 'coords' or 'matrix'")
        name = str(data.get("name", stem))
        if "matrix" in data:
            return Instance.from_matrix(data["matrix"], name=name, display=data.get("coords"))
        if "coords" in data:
            return Instance.from_coords(
                data["coords"], metric=str(data.get("metric", "EUCLIDEAN")), name=name
            )
        raise InstanceError("JSON instance must contain 'coords' or 'matrix'")
    if suffixes and suffixes[-1] in {".csv", ".txt"}:
        rows = []
        for line in _open_text(p).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError) as exc:
                if not rows:  # tolerate one header line
                    continue
                raise InstanceError(f"bad coordinate line: {line[:60]!r}") from exc
        return Instance.from_coords(rows, name=stem)
    raise InstanceError(f"unsupported file type: {p.name}")


def random_uniform(n: int, *, seed: int = 0, scale: float = 1_000_000.0) -> Instance:
    """Uniform random cities in a square, with integer coordinates and EUC_2D distances."""
    if n < 1:
        raise InstanceError("n must be positive")
    rng = np.random.default_rng(seed)
    pts = np.floor(rng.random((n, 2)) * scale)
    return Instance.from_coords(pts, metric="EUC_2D", name=f"uniform{n}-s{seed}")


def random_clustered(n: int, *, seed: int = 0, clusters: int | None = None) -> Instance:
    """Gaussian clusters of cities, a harder layout for neighbour-list heuristics."""
    if n < 1:
        raise InstanceError("n must be positive")
    rng = np.random.default_rng(seed)
    k = clusters or max(1, n // 100)
    centres = rng.random((k, 2)) * 1_000_000.0
    which = rng.integers(0, k, size=n)
    spread = 1_000_000.0 / math.sqrt(n) * 2.0
    pts = np.floor(np.clip(centres[which] + rng.normal(0.0, spread, (n, 2)), 0, 1_000_000.0))
    return Instance.from_coords(pts, metric="EUC_2D", name=f"clustered{n}-s{seed}")


# --------------------------------------------------------------------------- tours


def read_tour(path: str | Path) -> NDArray[np.int64]:
    """Read a TSPLIB ``.tour`` file and return the tour as 0-based city indices."""
    text = _open_text(Path(path))
    nodes: list[int] = []
    in_section = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.upper().startswith("TOUR_SECTION"):
            in_section = True
            continue
        if not in_section:
            continue
        for tok in line.split():
            if tok.upper() == "EOF" or tok == "-1":
                in_section = False
                break
            nodes.append(int(tok) - 1)
    if not nodes:
        raise InstanceError("no TOUR_SECTION found")
    return np.array(nodes, dtype=np.int64)


def write_tour(path: str | Path, tour: ArrayLike, *, name: str, length: float) -> None:
    """Write a tour in TSPLIB ``.tour`` format (1-based ids)."""
    t = np.asarray(tour, dtype=np.int64)
    lines = [
        f"NAME : {name}.tour",
        f"COMMENT : Length {_fmt_length(length)}, found by tourforge",
        "TYPE : TOUR",
        f"DIMENSION : {t.shape[0]}",
        "TOUR_SECTION",
        *(str(int(c) + 1) for c in t),
        "-1",
        "EOF",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tsplib(path: str | Path, instance: Instance) -> None:
    """Write a coordinate instance as a TSPLIB ``.tsp`` file."""
    if instance.kind in (MATRIX, EUCLIDEAN, GEO) or instance.display is None:
        raise InstanceError("only EUC_2D, CEIL_2D, ATT, MAN_2D and MAX_2D instances can be written")
    lines = [
        f"NAME : {instance.name}",
        "TYPE : TSP",
        f"DIMENSION : {instance.n}",
        f"EDGE_WEIGHT_TYPE : {instance.kind_name}",
        "NODE_COORD_SECTION",
        *(f"{i + 1} {x:g} {y:g}" for i, (x, y) in enumerate(instance.display)),
        "EOF",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt_length(length: float) -> str:
    return str(int(length)) if float(length).is_integer() else f"{length:.6f}"
