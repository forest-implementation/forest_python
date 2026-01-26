from __future__ import annotations

import random
from typing import Any, Callable, Dict, Iterable, List, Tuple


def decision(element: List[float], carrier: Tuple[int, float]) -> bool:
    dimension, sp = carrier
    return element[dimension] < sp


def next_split(dp: Dict[str, Any]) -> Tuple[Tuple[int, float], Dict[str, Any], Dict[str, Any]]:
    data = dp["data"]
    ranges = dp["ranges"]
    depth = dp.get("depth", 0)

    dimension = random.randrange(0, len(data[0]))
    min_v, max_v = ranges[dimension]
    sp = (min_v + max_v) / 2.0

    left_ranges = list(ranges)
    right_ranges = list(ranges)
    left_ranges[dimension] = (min_v, sp)
    right_ranges[dimension] = (sp, max_v)

    left_data = [row for row in data if decision(row, (dimension, sp))]
    right_data = [row for row in data if not decision(row, (dimension, sp))]

    return (
        (dimension, sp),
        {"data": left_data, "ranges": left_ranges, "depth": depth + 1},
        {"data": right_data, "ranges": right_ranges, "depth": depth + 1},
    )


def make_split(max_depth: int) -> Callable[[Any], Tuple]:
    def split(dp: Any) -> Tuple:
        if isinstance(dp, dict) and "data" in dp and "ranges" in dp:
            data = dp["data"]
            depth = dp.get("depth", 0)
            if len(data) <= 1:
                return (dict(dp, depth=depth),)
            if not data:
                return (dict(dp, depth=depth),)
            if depth == max_depth:
                return (dict(dp, depth=depth),)
            return next_split(dict(dp, depth=depth))
        raise ValueError("novelty split expects dict with data and ranges")

    return split


def batch(dp: Dict[str, Any], _i: int) -> Dict[str, Any]:
    data = dp["data"]
    bs = dp.get("batch_size", len(data))
    if bs >= len(data):
        return dict(dp, data=list(data))
    return dict(dp, data=random.sample(list(data), bs))


def avg(depths: Iterable[float]) -> float:
    depths = list(depths)
    return sum(depths) / len(depths)


def harmonic_num(n: int) -> float:
    return sum(1.0 / i for i in range(1, n + 1))


def average_path_length_c(n: int) -> float:
    if n < 2:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * harmonic_num(n - 1) - 2.0 * (n - 1) / n


def anomaly_score(
    depths: Iterable[float],
    batch_size: int,
    h_func: Callable[[int], float] | None = None,
) -> float:
    if h_func is None:
        from .hacko import h as h_func  # defer import to avoid cycles
    return 2.0 ** (-avg(depths) / h_func(batch_size))
