from __future__ import annotations

import csv
from typing import List


def load_csv(path: str) -> List[List[str]]:
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        return [row for row in reader if row]
