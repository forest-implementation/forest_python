from __future__ import annotations

import csv
import glob
import math
import os
import random
from statistics import median
from typing import Any, Callable, Dict, List, Tuple

from forest_python.forest import Forest, INode
from forest_python.service import novelty
from forest_python.service.hacko import h as h_func
from forest_python.service.old_hacko import c as c_func


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PARAMS_DIR = os.path.join(PROJECT_ROOT, "params", "stat_parameters", "adjusted_parameters")


def load_tr_rows(file_path: str) -> List[List[float]]:
    rows: List[List[float]] = []
    with open(file_path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[-1] == "TR":
                rows.append([float(x) for x in row[:-2]])
    return rows


def z_score_range(values: List[float], threshold: float = 3.0) -> Tuple[float, float]:
    if not values:
        raise ValueError("values must not be empty")
    mu = sum(values) / len(values)
    sigma = (sum((x - mu) ** 2 for x in values) / (len(values) - 1)) ** 0.5
    return mu - threshold * sigma, mu + threshold * sigma


def compute_init_ranges_zscore(data: List[List[float]]) -> List[Tuple[float, float]]:
    if not data:
        return []
    return [z_score_range([row[i] for row in data], 3.0) for i in range(len(data[0]))]


def find_tr_files(dataset_name: str | None = None) -> List[str]:
    files: List[str] = []
    pattern = os.path.join(DATA_DIR, "TRVA", "*.csv")
    for path in sorted(glob.glob(pattern)):
        basename = os.path.basename(path)
        if dataset_name:
            if dataset_name in basename and basename.endswith("_TRVA.csv"):
                files.append(path)
        else:
            files.append(path)
    return files


def extract_dataset_name(file_path: str) -> str:
    basename = os.path.basename(file_path)
    return basename.replace("_TRVA.csv", "").replace("_TEVA.csv", "")


def make_split_with_min_split(max_depth: int, min_split: int) -> Callable[[Any], Tuple]:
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

        left_data = [row for row in data if novelty.decision(row, (dimension, sp))]
        right_data = [row for row in data if not novelty.decision(row, (dimension, sp))]

        return (
            (dimension, sp),
            {"data": left_data, "ranges": left_ranges, "depth": depth + 1},
            {"data": right_data, "ranges": right_ranges, "depth": depth + 1},
        )

    def split(dp: Any) -> Tuple:
        if isinstance(dp, dict) and "data" in dp and "ranges" in dp:
            data = dp["data"]
            depth = dp.get("depth", 0)
            if not data:
                return (dict(dp, depth=depth),)
            if len(data) < min_split:
                return (dict(dp, depth=depth),)
            if depth == max_depth:
                return (dict(dp, depth=depth),)
            return next_split(dict(dp, depth=depth))
        raise ValueError("split expects dict with data and ranges")

    return split


def random_walk_depth(node: INode) -> int:
    if node.left is None and node.right is None:
        return 0
    if random.random() < 0.5:
        return 1 + random_walk_depth(node.left)
    return 1 + random_walk_depth(node.right)


def train(
    n_trees: int,
    max_depth: int,
    batch_size: int,
    min_split: int,
    data: List[List[float]],
) -> List[INode]:
    init_ranges = compute_init_ranges_zscore(data)
    return Forest.init(
        n_trees,
        {"data": data, "ranges": init_ranges, "batch_size": batch_size},
        make_split_with_min_split(max_depth, min_split),
        novelty.batch,
    )


def test_probe_single_tree(tree: INode, n_probes: int) -> float:
    depths = [random_walk_depth(tree) for _ in range(n_probes)]
    return sum(depths) / len(depths)


def test_probe(
    forest: List[INode],
    batch_size: int,
    n_probes_per_tree: int = 30,
) -> Tuple[float, float, float, float]:
    tree_avg_depths = [test_probe_single_tree(tree, n_probes_per_tree) for tree in forest]

    mean_d = sum(tree_avg_depths) / len(tree_avg_depths)
    std_d = (sum((d - mean_d) ** 2 for d in tree_avg_depths) / (len(tree_avg_depths) - 1)) ** 0.5 if len(tree_avg_depths) > 1 else 0.0

    s_prime = 2.0 ** (-mean_d / h_func(batch_size))
    s = 2.0 ** (-mean_d / c_func(batch_size))

    return mean_d, std_d, s_prime, s


def main() -> None:
    #random.seed(42)

    n_trees = 30
    max_depth = 30
    min_split = 0
    n_probes_per_tree = 30
    dataset_name = "ALOI"

    tr_files = find_tr_files(dataset_name)
    if not tr_files:
        raise ValueError(f"No TR files found for dataset {dataset_name}")

    all_data: List[List[float]] = []
    for f in tr_files:
        all_data.extend(load_tr_rows(f))

    if not all_data:
        raise ValueError("No TR rows found")

    n_batch_sizes = 30
    min_bs = 16
    max_bs = min(1024, len(all_data))
    batch_sizes = sorted(set(
        max(1, int(min_bs * (max_bs / min_bs) ** (i / (n_batch_sizes - 1))))
        for i in range(n_batch_sizes)
    ))

    print(f"Dataset: {dataset_name} ({len(all_data)} rows)")
    print(f"Trees: {n_trees}, max_depth: {max_depth}, min_split: {min_split}, probes/tree: {n_probes_per_tree}")
    print(f"Init range: Z-score (threshold=3.0)")
    print()
    print(f"{'batch_size':>10} | {'mean_d':>8} | {'std_d':>8} | {'s_prime':>10} | {'s':>10}")
    print("-" * 60)

    all_mean_d: List[float] = []
    all_std_d: List[float] = []
    all_s_prime: List[float] = []
    all_s: List[float] = []

    for bs in batch_sizes:
        forest = train(n_trees, max_depth, bs, min_split, all_data)
        mean_d, std_d, s_prime, s = test_probe(forest, bs, n_probes_per_tree)
        all_mean_d.append(mean_d)
        all_std_d.append(std_d)
        all_s_prime.append(s_prime)
        all_s.append(s)
        print(f"{bs:>10} | {mean_d:>8.4f} | {std_d:>8.4f} | {s_prime:>10.6f} | {s:>10.6f}")

    print("-" * 60)

    def stats(vals: List[float]) -> Tuple[float, float]:
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        return m, sd

    m_md, s_md = stats(all_mean_d)
    m_sd, s_sd = stats(all_std_d)
    m_sp, s_sp = stats(all_s_prime)
    m_s, s_s = stats(all_s)

    print(f"{'mean':>10} | {m_md:>8.4f} | {m_sd:>8.4f} | {m_sp:>10.6f} | {m_s:>10.6f}")
    print(f"{'std':>10} | {s_md:>8.4f} | {s_sd:>8.4f} | {s_sp:>10.6f} | {s_s:>10.6f}")

    output_dir = os.path.join(PROJECT_ROOT, "data_results")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{dataset_name}_probe_results.csv")

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["batch_size", "mean_d", "std_d", "s_prime", "s"])
        for i, bs in enumerate(batch_sizes):
            writer.writerow([bs, all_mean_d[i], all_std_d[i], all_s_prime[i], all_s[i]])
        writer.writerow(["mean", m_md, m_sd, m_sp, m_s])
        writer.writerow(["std", s_md, s_sd, s_sp, s_s])

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
