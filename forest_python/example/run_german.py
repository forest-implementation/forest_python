"""
Run the German novelty example.

How to run:
  cd forest_python
  python -m forest_python.example.run_german
"""

from __future__ import annotations

import random
from typing import List, Tuple

from forest_python.forest import Forest
from forest_python.service import novelty, outlier, robust
from forest_python.service.hacko import h
from forest_python.example.csv_loader import load_csv
from forest_python.example.array_splitter import split


def anomaly_score_map(forest: List, x: List[float], batch_size: int) -> Tuple[List[float], float]:
    depths = [
        node["depth"] + h(len(node["data"]))
        for node in Forest.evaluate(forest, x, outlier.decision)
    ]
    score = novelty.anomaly_score(depths, batch_size)
    return x, score


def group_in_range(data: List[List[float]], ranges: List[Tuple[float, float]]):
    grouped = {True: [], False: []}
    for elem in data:
        ok = all(mn <= v <= mx for (mn, mx), v in zip(ranges, elem))
        grouped[ok].append(elem)
    return grouped


def main() -> None:
    random.seed(123)
    rows = load_csv("forest_python/example/german_processed.csv")
    grouped = {"-1": [], "+1": []}

    for row in rows:
        label = row[0]
        if label not in grouped:
            continue
        grouped[label].append([float(x) for x in row[1:]])

    regular = grouped["-1"]
    novelty_data = grouped["+1"]

    r70, r20, _r10, _ = split(regular, [70, 20, 10])
    n80, _n20, _ = split(novelty_data, [80, 20])

    batch_size = 100

    init_range = [robust.z_score_matrix(r70, 3, i) for i in range(len(r70[0]))]

    print("INIT range", init_range)

    for label, subset in [("german n80", n80), ("german r70", r70), ("german r20", r20)]:
        grouped_in = group_in_range(subset, init_range)
        stats = {
            True: len(grouped_in[True]) / len(subset),
            False: len(grouped_in[False]) / len(subset),
        }
        print(label, stats)

    forest = Forest.init(
        50,
        {"data": r70, "ranges": init_range, "batch_size": batch_size},
        novelty.make_split(50),
        novelty.batch,
    )

    print(f"novelty {len(n80)}")
    novelty_hits = sum(1 for _x, score in (anomaly_score_map(forest, x, batch_size) for x in n80) if score >= 0.5)
    print(novelty_hits)

    print(f"regular {len(r20)}")
    regular_hits = sum(1 for _x, score in (anomaly_score_map(forest, x, batch_size) for x in r20) if score < 0.5)
    print(regular_hits)


if __name__ == "__main__":
    main()
