"""
Run a simple synthetic novelty example.

How to run:
  cd forest_python
  python -m forest_python.example.run_simple
"""

from __future__ import annotations

import random
from typing import List, Tuple

from forest_python.forest import Forest
from forest_python.service import novelty
from forest_python.service.hacko import h


def anomaly_score_map(forest: List, x: List[float], batch_size: int) -> Tuple[List[float], float]:
    depths = [
        node["depth"] + h(len(node["data"]))
        for node in Forest.evaluate(forest, x, novelty.decision)
    ]
    score = novelty.anomaly_score(depths, batch_size)
    return x, score


def main() -> None:
    runs = 100
    regular_sum = 0
    novelty_sum = 0

    for i in range(1, runs + 1):
        random.seed(123 + i)

        train = [[random.uniform(0, 50)] for _ in range(100)]
        test_regular = [[random.uniform(0, 50)] for _ in range(10)]
        test_novelty = [[random.uniform(60, 100)] for _ in range(10)]

        batch_size = len(train)
        init_range = [(0.0, 100.0)]

        forest = Forest.init(
            50,
            {"data": train, "ranges": init_range, "batch_size": batch_size},
            novelty.make_split(50),
            novelty.batch,
        )

        regular_hits = sum(
            1
            for _x, score in (anomaly_score_map(forest, x, batch_size) for x in test_regular)
            if score < 0.5
        )
        novelty_hits = sum(
            1
            for _x, score in (anomaly_score_map(forest, x, batch_size) for x in test_novelty)
            if score >= 0.5
        )

        regular_sum += regular_hits
        novelty_sum += novelty_hits

    print(f"runs {runs}")
    print(f"regular avg {regular_sum / runs}")
    print(f"novelty avg {novelty_sum / runs}")


if __name__ == "__main__":
    main()
