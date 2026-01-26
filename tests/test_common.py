from forest_python.service import common


def test_take_dimension():
    assert common.take_dimension([[1, 2], [3, 4], [4, 5]], 1) == [2, 4, 5]
