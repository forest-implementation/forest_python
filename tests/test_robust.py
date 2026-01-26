import pytest

from forest_python.service import robust


def test_z_score_examples():
    arr = [39.0157, 50.9985, 45.1634, 63.6410, 48.1637, 54.4420, 56.6881, 49.0387, 51.9994, 45.2520]
    lo, hi = robust.z_score(arr, 3)
    assert lo == pytest.approx(29.837277543944065)
    assert hi == pytest.approx(71.04322245605594)

    matrix = [[v] for v in arr]
    lo2, hi2 = robust.z_score_matrix(matrix, 3, 0)
    assert lo2 == pytest.approx(29.837277543944065)
    assert hi2 == pytest.approx(71.04322245605594)


def test_mad_examples():
    lo, hi = robust.mad([1, 2, 3, 4, 5, 6, 7], 3)
    assert lo == pytest.approx(-2.0)
    assert hi == pytest.approx(10.0)

    lo2, hi2 = robust.mad([10, 15, 20, 30, 50], 2)
    assert lo2 == pytest.approx(0.0)
    assert hi2 == pytest.approx(40.0)

    matrix = [[1], [2], [3], [4], [5], [6], [7]]
    lo3, hi3 = robust.mad_matrix(matrix, 3, 0)
    assert lo3 == pytest.approx(-2.0)
    assert hi3 == pytest.approx(10.0)

    matrix2 = [[10], [15], [20], [30], [50]]
    lo4, hi4 = robust.mad_matrix(matrix2, 4, 0)
    assert lo4 == pytest.approx(-20.0)
    assert hi4 == pytest.approx(60.0)


def test_mad_skew_examples():
    lo, hi = robust.mad_skew([1, 2, 3, 4, 5, 6, 7], 3)
    assert lo == pytest.approx(-0.5)
    assert hi == pytest.approx(8.5)

    lo2, hi2 = robust.mad_skew([10, 15, 20, 30, 50], 4)
    assert lo2 == pytest.approx(0.0)
    assert hi2 == pytest.approx(60.0)

    matrix = [[1], [2], [3], [4], [5], [6], [7]]
    lo3, hi3 = robust.mad_skew_matrix(matrix, 3, 0)
    assert lo3 == pytest.approx(-0.5)
    assert hi3 == pytest.approx(8.5)

    matrix2 = [[10], [15], [20], [30], [50]]
    lo4, hi4 = robust.mad_skew_matrix(matrix2, 2, 0)
    assert lo4 == pytest.approx(10.0)
    assert hi4 == pytest.approx(40.0)
