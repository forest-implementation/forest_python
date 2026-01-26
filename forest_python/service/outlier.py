from __future__ import annotations

import random
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .common import take_dimension


def decision(element: List[float], carrier: Tuple[int, float]) -> bool:
    dimension, sp = carrier
    return element[dimension] < sp


def _dimension(data: List[List[float]]) -> Optional[int]:
    dims = list(range(len(data[0])))
    random.shuffle(dims)
    for d in dims:
        col = take_dimension(data, d)
        if len(set(col)) > 1:
            return d
    return None


def _rand_in_range(min_v: float, max_v: float) -> float:
    if min_v == max_v:
        return min_v
    r = random.random()
    while r == 0.0:
        r = random.random()
    return min_v + r * (max_v - min_v)


def next_split(data: List[List[float]], depth: int, dimension: int) -> Tuple[Tuple[int, float], Dict[str, Any], Dict[str, Any]]:
    col = take_dimension(data, dimension)
    min_v, max_v = min(col), max(col)
    sp = _rand_in_range(min_v, max_v)
    left = [row for row in data if decision(row, (dimension, sp))]
    right = [row for row in data if not decision(row, (dimension, sp))]
    return (
        (dimension, sp),
        {"data": left, "depth": depth + 1},
        {"data": right, "depth": depth + 1},
    )


def make_split(max_depth: int) -> Callable[[Any], Tuple]:
    def split_data(dp: Dict[str, Any]) -> Tuple:
        data = dp["data"]
        depth = dp["depth"]
        if len(data) == 1:
            return ({"depth": depth, "data": data[0]},)
        if depth == max_depth:
            return ({"depth": depth, "data": data},)
        dim = _dimension(data)
        if dim is None:
            return ({"depth": depth, "data": data},)
        return next_split(data, depth, dim)

    def split(inp: Any) -> Tuple:
        if isinstance(inp, dict) and "data" in inp:
            depth = inp.get("depth", 0)
            return split_data({"data": inp["data"], "depth": depth})
        if isinstance(inp, list):
            return split_data({"data": inp, "depth": 0})
        raise ValueError("outlier split expects dict with data or list of data")

    return split


def batch(dp: Dict[str, Any], _i: int) -> Dict[str, Any]:
    data = dp["data"]
    bs = dp.get("batch_size", len(data))
    if bs >= len(data):
        return {"data": list(data), "batch_size": bs}
    return {"data": random.sample(list(data), bs), "batch_size": bs}


def ecko(depths: Iterable[float]) -> float:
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


def anomaly_score(depths: Iterable[float], batch_size: int) -> float:
    return 2.0 ** (-ecko(depths) / average_path_length_c(batch_size))
