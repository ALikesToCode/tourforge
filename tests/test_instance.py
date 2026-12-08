import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tourforge import Instance, InstanceError, load, read_tour, validate_tour, write_tour
from tourforge.instance import (
    ATT,
    EUC_2D,
    GEO,
    MATRIX,
    explicit_matrix,
    parse_tsplib,
    random_clustered,
    random_uniform,
    write_tsplib,
)

SMALL_EUC = """NAME : tiny5
COMMENT : five cities
TYPE : TSP
DIMENSION : 5
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
1 0 0
2 3 4
3 6 0
4 3 -4
5 1.4 1.4
EOF
"""


def test_parse_euc2d_rounds_to_nearest_integer() -> None:
    inst = parse_tsplib(SMALL_EUC)
    assert inst.name == "tiny5"
    assert inst.n == 5
    assert inst.kind == EUC_2D
    assert inst.comment == "five cities"
    assert inst.distance(0, 1) == 5.0
    assert inst.distance(0, 4) == 2.0  # sqrt(3.92) = 1.98 rounds to 2
    assert inst.display is not None and inst.display.shape == (5, 2)


@pytest.mark.parametrize(
    ("metric", "a", "b", "expected"),
    [
        ("EUC_2D", (0, 0), (1, 1), 1.0),
        ("CEIL_2D", (0, 0), (1, 1), 2.0),
        ("ATT", (0, 0), (30, 40), 16.0),  # r = 15.81, nint 16 is not below r
        ("ATT", (0, 0), (10, 0), 4.0),  # r = 3.16, nint 3 is below r, so 4
        ("MAN_2D", (0, 0), (1.2, 2.2), 3.0),
        ("MAX_2D", (0, 0), (1.2, 2.6), 3.0),
        ("EUCLIDEAN", (0, 0), (1, 1), math.sqrt(2)),
    ],
)
def test_coordinate_metrics(
    metric: str, a: tuple[float, float], b: tuple[float, float], expected: float
) -> None:
    inst = Instance.from_coords([a, b, (100, 100), (50, 0)], metric=metric)
    assert inst.distance(0, 1) == pytest.approx(expected)
    assert inst.distance(1, 0) == inst.distance(0, 1)


def _geo_reference(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Straight transcription of the TSPLIB GEO definition."""
    pi = 3.141592

    def rad(v: float) -> float:
        deg = int(v)
        return pi * (deg + 5.0 * (v - deg) / 3.0) / 180.0

    lat1, lon1, lat2, lon2 = rad(a[0]), rad(a[1]), rad(b[0]), rad(b[1])
    q1 = math.cos(lon1 - lon2)
    q2 = math.cos(lat1 - lat2)
    q3 = math.cos(lat1 + lat2)
    return float(int(6378.388 * math.acos(0.5 * ((1 + q1) * q2 - (1 - q1) * q3)) + 1.0))


def test_geo_matches_tsplib_definition() -> None:
    rng = np.random.default_rng(3)
    pts = np.round(rng.uniform([-60, -170], [60, 170], size=(30, 2)), 2)
    inst = Instance.from_coords(pts, metric="GEO")
    assert inst.kind == GEO
    for i in range(30):
        for j in range(30):
            if i != j:
                assert inst.distance(i, j) == _geo_reference(tuple(pts[i]), tuple(pts[j]))


def _explicit_text(fmt: str, values: list[float], n: int) -> str:
    body = " ".join(str(int(v)) for v in values)
    return (
        f"NAME : m{n}\nTYPE : TSP\nDIMENSION : {n}\nEDGE_WEIGHT_TYPE : EXPLICIT\n"
        f"EDGE_WEIGHT_FORMAT : {fmt}\nEDGE_WEIGHT_SECTION\n{body}\nEOF\n"
    )


def _sequence(m: np.ndarray, fmt: str) -> list[float]:
    n = m.shape[0]
    seq = {
        "FULL_MATRIX": [m[i, j] for i in range(n) for j in range(n)],
        "UPPER_ROW": [m[i, j] for i in range(n) for j in range(i + 1, n)],
        "LOWER_ROW": [m[i, j] for i in range(n) for j in range(i)],
        "UPPER_DIAG_ROW": [m[i, j] for i in range(n) for j in range(i, n)],
        "LOWER_DIAG_ROW": [m[i, j] for i in range(n) for j in range(i + 1)],
        "UPPER_COL": [m[i, j] for j in range(n) for i in range(j)],
        "LOWER_COL": [m[i, j] for j in range(n) for i in range(j + 1, n)],
        "UPPER_DIAG_COL": [m[i, j] for j in range(n) for i in range(j + 1)],
        "LOWER_DIAG_COL": [m[i, j] for j in range(n) for i in range(j, n)],
    }
    return seq[fmt]


@pytest.mark.parametrize(
    "fmt",
    [
        "FULL_MATRIX",
        "UPPER_ROW",
        "LOWER_ROW",
        "UPPER_DIAG_ROW",
        "LOWER_DIAG_ROW",
        "UPPER_COL",
        "LOWER_COL",
        "UPPER_DIAG_COL",
        "LOWER_DIAG_COL",
    ],
)
def test_explicit_formats_round_trip(fmt: str) -> None:
    rng = np.random.default_rng(7)
    n = 6
    upper = np.triu(rng.integers(1, 100, size=(n, n)), 1).astype(float)
    m = upper + upper.T
    inst = parse_tsplib(_explicit_text(fmt, _sequence(m, fmt), n))
    assert inst.kind == MATRIX
    np.testing.assert_array_equal(inst.matrix, m)


def test_explicit_wrong_count_is_rejected() -> None:
    with pytest.raises(InstanceError, match="needs 10 values"):
        explicit_matrix("UPPER_ROW", np.arange(9.0), 5)


def test_asymmetric_inputs_are_rejected() -> None:
    with pytest.raises(InstanceError, match="not symmetric"):
        explicit_matrix("FULL_MATRIX", np.array([0, 1, 2, 0.0]), 2)
    with pytest.raises(InstanceError, match="symmetric"):
        Instance.from_matrix([[0, 1], [2, 0]])
    with pytest.raises(InstanceError, match="only symmetric TSP"):
        parse_tsplib(SMALL_EUC.replace("TYPE : TSP", "TYPE : ATSP"))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (SMALL_EUC.replace("DIMENSION : 5\n", ""), "DIMENSION"),
        (SMALL_EUC.replace("EUC_2D", "EUC_3D"), "not supported"),
        (SMALL_EUC.replace("5 1.4 1.4\n", ""), "expected 5 nodes"),
        (SMALL_EUC.replace("5 1.4 1.4", "9 1.4 1.4"), "outside 1..5"),
        (SMALL_EUC.replace("3 6 0", "3 six 0"), "bad line"),
    ],
)
def test_bad_tsplib_files(text: str, message: str) -> None:
    with pytest.raises(InstanceError, match=message):
        parse_tsplib(text)


def test_matrix_validation() -> None:
    with pytest.raises(InstanceError, match="square"):
        Instance.from_matrix([[0, 1, 2]])
    with pytest.raises(InstanceError, match="non-negative"):
        Instance.from_matrix([[0, -1], [-1, 0]])
    with pytest.raises(InstanceError, match="finite"):
        Instance.from_matrix([[0, np.inf], [np.inf, 0]])


def test_coordinate_validation() -> None:
    with pytest.raises(InstanceError, match=r"shape \(n, 2\)"):
        Instance.from_coords([1, 2, 3])
    with pytest.raises(InstanceError, match="unknown metric"):
        Instance.from_coords([[0, 0]], metric="HAVERSINE")
    with pytest.raises(InstanceError, match="finite"):
        Instance.from_coords([[0, np.nan]])


def test_load_formats(tmp_path: Path) -> None:
    (tmp_path / "a.tsp").write_text(SMALL_EUC)
    with gzip.open(tmp_path / "b.tsp.gz", "wt") as fh:
        fh.write(SMALL_EUC)
    (tmp_path / "c.json").write_text(json.dumps({"coords": [[0, 0], [3, 4], [6, 0]]}))
    (tmp_path / "d.json").write_text(json.dumps({"matrix": [[0, 2, 3], [2, 0, 4], [3, 4, 0]]}))
    (tmp_path / "e.csv").write_text("x,y\n0,0\n3,4\n6,0\n")
    assert load(tmp_path / "a.tsp").n == 5
    assert load(tmp_path / "b.tsp.gz").n == 5
    assert load(tmp_path / "c.json").distance(0, 1) == 5.0
    assert load(tmp_path / "d.json").distance(1, 2) == 4.0
    assert load(tmp_path / "e.csv").distance(1, 2) == 5.0
    with pytest.raises(InstanceError, match="no such file"):
        load(tmp_path / "missing.tsp")
    (tmp_path / "f.xml").write_text("<x/>")
    with pytest.raises(InstanceError, match="unsupported"):
        load(tmp_path / "f.xml")


def test_tour_io_round_trip(tmp_path: Path) -> None:
    tour = np.array([2, 0, 4, 1, 3])
    write_tour(tmp_path / "t.tour", tour, name="tiny5", length=17)
    np.testing.assert_array_equal(read_tour(tmp_path / "t.tour"), tour)
    assert "Length 17" in (tmp_path / "t.tour").read_text()


def test_validate_tour() -> None:
    np.testing.assert_array_equal(validate_tour([1, 0, 2], 3), [1, 0, 2])
    with pytest.raises(InstanceError, match="more than once"):
        validate_tour([0, 0, 1], 3)
    with pytest.raises(InstanceError, match="out of range"):
        validate_tour([0, 1, 3], 3)
    with pytest.raises(InstanceError, match="must list 3"):
        validate_tour([0, 1], 3)


def test_tour_length() -> None:
    inst = parse_tsplib(SMALL_EUC)
    expected = sum(inst.distance(a, b) for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)])
    # city 4 inserted between 3 and 0
    expected += inst.distance(3, 4) + inst.distance(4, 0) - inst.distance(3, 0)
    assert inst.tour_length([0, 1, 2, 3, 4]) == expected


def test_random_instances_and_tsplib_writer(tmp_path: Path) -> None:
    a = random_uniform(50, seed=1)
    b = random_clustered(200, seed=1)
    assert a.n == 50 and b.n == 200
    write_tsplib(tmp_path / "a.tsp", a)
    again = load(tmp_path / "a.tsp")
    assert again.kind == EUC_2D
    np.testing.assert_array_equal(again.xs, a.xs)
    att = Instance.from_coords([[0, 0], [1, 1]], metric="ATT")
    assert att.kind == ATT
    with pytest.raises(InstanceError):
        write_tsplib(tmp_path / "m.tsp", Instance.from_matrix([[0, 1], [1, 0]]))
