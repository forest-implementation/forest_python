from __future__ import annotations

import random
from typing import List


def split(array: List, percentages: List[int]) -> List[List]:
    if sum(percentages) != 100:
        raise ValueError("Percentages must sum to 100")
    shuffled = list(array)
    random.shuffle(shuffled)
    total = len(shuffled)
    sizes = [total * p // 100 for p in percentages]

    out = []
    start = 0
    for size in sizes:
        out.append(shuffled[start:start + size])
        start += size
    out.append(shuffled[start:])
    return out
