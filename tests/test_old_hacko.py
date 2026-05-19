import math

import pytest

from forest_python.service import old_hacko


EULER_MASCHERONI = 0.5772156649


def exact_c(n: int) -> float:
    """Exact c(n) via harmonic numbers for cross-checking."""
    if n < 2:
        return 0.0
    if n == 2:
        return 1.0
    h_n_minus_1 = sum(1.0 / i for i in range(1, n))
    return 2.0 * h_n_minus_1 - 2.0 * (n - 1) / n


def test_c_exact_small_values():
    assert old_hacko.c(0) == 0.0
    assert old_hacko.c(1) == 0.0
    assert old_hacko.c(2) == pytest.approx(1.0)
    assert old_hacko.c(3) == pytest.approx(5.0 / 3.0)
    assert old_hacko.c(4) == pytest.approx(13.0 / 6.0)
    # cross-check against exact harmonic formula
    for n in range(5):
        assert old_hacko.c(n) == pytest.approx(exact_c(n), abs=1e-12)


def test_c_approximation_close_to_exact():
    """Preiss approximation should be close to exact harmonic formula.

    The approximation ln(n) + γ ≈ H(n) improves as n grows.
    For n >= 50 the relative error is well within 1%.
    """
    for n in [50, 100, 256, 512, 1000]:
        approx = old_hacko.c(n)
        exact = exact_c(n)
        assert approx == pytest.approx(exact, rel=0.01), (
            f"c({n}): approx={approx:.6f}, exact={exact:.6f}"
        )
    # For smaller n the approximation is coarser but still within 5%
    for n in [10, 20]:
        approx = old_hacko.c(n)
        exact = exact_c(n)
        assert approx == pytest.approx(exact, rel=0.05), (
            f"c({n}): approx={approx:.6f}, exact={exact:.6f}"
        )


def test_c_formula_structure():
    """Verify the formula 2*(ln(n)+γ) - 2*(n-1)/n directly."""
    for n in [5, 20, 100]:
        expected = 2.0 * (math.log(n) + EULER_MASCHERONI) - 2.0 * (n - 1) / n
        assert old_hacko.c(n) == pytest.approx(expected, abs=1e-12)


def test_c_monotonically_increasing():
    """c(n) should increase with n (larger samples → deeper average paths)."""
    values = [old_hacko.c(n) for n in range(2, 200)]
    for i in range(len(values) - 1):
        assert values[i] < values[i + 1], (
            f"c not increasing at n={i + 2}: c={values[i]}, c_next={values[i+1]}"
        )
