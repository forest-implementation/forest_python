from __future__ import annotations

from statistics import median, stdev
from typing import Iterable, List, Tuple


def z_score(arr: Iterable[float], threshold: float) -> Tuple[float, float]:
    values = list(arr)
    if not values:
        raise ValueError("arr must not be empty")
    mu = sum(values) / len(values)
    sigma = stdev(values)
    return mu - threshold * sigma, mu + threshold * sigma


def z_score_matrix(matrix: List[List[float]], threshold: float, index: int) -> Tuple[float, float]:
    return z_score([row[index] for row in matrix], threshold)


def mad(arr: Iterable[float], threshold: float = 3.0) -> Tuple[float, float]:
    values = list(arr)
    if not values:
        raise ValueError("arr must not be empty")
    med = median(values)
    deviations = [abs(x - med) for x in values]
    mad_val = median(deviations)
    return med - threshold * mad_val, med + threshold * mad_val


def mad_matrix(matrix: List[List[float]], threshold: float, index: int) -> Tuple[float, float]:
    return mad([row[index] for row in matrix], threshold)


def mad_skew(arr: Iterable[float], threshold: float = 3.0) -> Tuple[float, float]:
    values = list(arr)
    if not values:
        raise ValueError("arr must not be empty")
    med = median(values)
    diff = [x - med for x in values]
    neg = median([x for x in diff if x <= 0])
    pos = median([x for x in diff if x >= 0])
    return med + threshold * neg, med + threshold * pos


def mad_skew_matrix(matrix: List[List[float]], threshold: float, index: int) -> Tuple[float, float]:
    return mad_skew([row[index] for row in matrix], threshold)
