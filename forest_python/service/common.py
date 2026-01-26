from __future__ import annotations

from typing import Any, List, Tuple


def remove_at_index(items: List[Any], index: int) -> Tuple[List[Any], Any]:
    if index < 0:
        raise ValueError("index must be >= 0")
    if index >= len(items):
        return items[:], None
    return items[:index] + items[index + 1 :], items[index]


def take_dimension(list_of_lists: List[List[Any]], n: int) -> List[Any]:
    return [row[n] for row in list_of_lists]
