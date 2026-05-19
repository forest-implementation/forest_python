from __future__ import annotations

import math

EULER_MASCHERONI = 0.5772156649


def c(n: int) -> float:
    """Expected average path length in an iForest BST with n samples.

    Exact values for n < 5, Preiss approximation for n >= 5:
        c(n) ≈ 2 * (ln(n) + γ) - 2*(n-1)/n

    where γ ≈ 0.5772 is the Euler-Mascheroni constant.
    """
    base = {
        0: 0.0,
        1: 0.0,
        2: 1.0,
        3: 5.0 / 3.0,
        4: 13.0 / 6.0,
    }
    if n in base:
        return base[n]
    return 2.0 * (math.log(n) + EULER_MASCHERONI) - 2.0 * (n - 1) / n
