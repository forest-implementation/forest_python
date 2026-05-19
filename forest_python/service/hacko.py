from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable


class H:
    @staticmethod
    def sum(l: int, n: int, func: Callable[[int], float]) -> float:
        return sum(func(x) for x in range(l, n + 1))

    @staticmethod
    @lru_cache(maxsize=None)
    def h(n: int) -> float:
        base = {
            0: 0.0,
            1: 2.0,
            2: 8.0 / 3.0,
            3: 22.0 / 7.0,
            4: 368.0 / 105.0,
            5: 2470.0 / 651.0,
            6: 7880.0 / 1953.0,
            7: 4.240,
            8: 4.421,
            9: 4.581,
            10: 4.725,
        }
        if n in base:
            return base[n]
        return math.log2(n) + 1.333


def h(n: int) -> float:
    return H.h(n)
