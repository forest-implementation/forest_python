import math

import pytest

from forest_python.service import hacko


def test_sum():
    assert hacko.H.sum(0, 5, lambda x: x) == 15
    assert hacko.H.sum(0, 5, lambda x: 2 * x) == 30


def test_h_small():
    assert hacko.H.h(0) == 0
    assert hacko.H.h(1) == 2
    assert hacko.H.h(2) == pytest.approx(8 / 3, abs=1.0e-8)
    assert hacko.H.h(3) == pytest.approx(22 / 7, abs=1.0e-8)


def test_h_bigger():
    assert hacko.H.h(256) == pytest.approx(9.3, abs=0.1)
    assert hacko.H.h(512) == pytest.approx(10.33, abs=0.1)
    assert hacko.H.h(512) - hacko.H.h(256) == pytest.approx(1.0, abs=0.01)
    assert hacko.H.h(512) - math.log2(512) == pytest.approx(1.33, abs=0.01)

