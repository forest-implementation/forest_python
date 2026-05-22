from __future__ import annotations

import csv
import glob
import math
import os
import random
from statistics import median
from typing import Any, Callable, List, Tuple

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


def load_te_rows(file_path: str) -> List[Tuple[List[float], int]]:
    rows: List[Tuple[List[float], int]] = []
    with open(file_path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[-1] == "TE":
                rows.append(([float(x) for x in row[:-2]], int(row[-2])))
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


def find_te_files(dataset_name: str | None = None) -> List[str]:
    files: List[str] = []
    for subdir in ["TEVA", "TRVA"]:
        pattern = os.path.join(DATA_DIR, subdir, "*.csv")
        for path in sorted(glob.glob(pattern)):
            basename = os.path.basename(path)
            if dataset_name:
                if dataset_name in basename:
                    files.append(path)
            else:
                files.append(path)
    return files


def make_split_with_min_split(max_depth: int, min_split: int) -> Callable[[Any], Tuple]:
    def next_split(dp: dict) -> Tuple[Tuple[int, float], dict, dict]:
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


def data_depth(forest: List[INode], point: List[float]) -> float:
    depths = []
    for tree in forest:
        d = 0
        node = tree
        while node.left is not None and node.right is not None:
            dim, sp = node.carrier
            if point[dim] < sp:
                node = node.left
            else:
                node = node.right
            d += 1
        depths.append(d)
    return sum(depths) / len(depths)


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


def test_probe(
    forest: List[INode],
    batch_size: int,
    n_probes_per_tree: int = 30,
) -> Tuple[float, float]:
    tree_avg_depths = [test_probe_single_tree(tree, n_probes_per_tree) for tree in forest]
    mean_d = sum(tree_avg_depths) / len(tree_avg_depths)
    std_d = (sum((d - mean_d) ** 2 for d in tree_avg_depths) / (len(tree_avg_depths) - 1)) ** 0.5 if len(tree_avg_depths) > 1 else 0.0
    return mean_d, std_d


def test_probe_single_tree(tree: INode, n_probes: int) -> float:
    depths = [random_walk_depth(tree) for _ in range(n_probes)]
    return sum(depths) / len(depths)


def evaluate_with_func(
    forest: List[INode],
    batch_size: int,
    novelty_data: List[List[float]],
    normal_data: List[List[float]],
    rw_mean_d: float,
    score_func,
) -> dict:
    threshold = 2.0 ** (-rw_mean_d / score_func(batch_size))

    tp = fp = tn = fn = 0
    nov_scores_sum = 0.0
    norm_scores_sum = 0.0
    nov_depths_sum = 0.0
    norm_depths_sum = 0.0

    for point in novelty_data:
        d = data_depth(forest, point)
        score = 2.0 ** (-d / score_func(batch_size))
        nov_scores_sum += score
        nov_depths_sum += d
        if score > threshold:
            tp += 1
        else:
            fn += 1

    for point in normal_data:
        d = data_depth(forest, point)
        score = 2.0 ** (-d / score_func(batch_size))
        norm_scores_sum += score
        norm_depths_sum += d
        if score > threshold:
            fp += 1
        else:
            tn += 1

    avg_nov_score = nov_scores_sum / len(novelty_data) if novelty_data else 0.0
    avg_norm_score = norm_scores_sum / len(normal_data) if normal_data else 0.0
    avg_nov_depth = nov_depths_sum / len(novelty_data) if novelty_data else 0.0
    avg_norm_depth = norm_depths_sum / len(normal_data) if normal_data else 0.0

    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "total_pos": len(novelty_data), "total_neg": len(normal_data),
        "avg_nov_score": avg_nov_score, "avg_norm_score": avg_norm_score,
        "avg_nov_depth": avg_nov_depth, "avg_norm_depth": avg_norm_depth,
    }


def main() -> None:
    #random.seed(42)

    n_trees = 30
    max_depth = 30
    min_split = 0
    n_probes_per_tree = 30
    n_normal_sample = 1000
    dataset_name = "ALOI"

    tr_files = find_tr_files(dataset_name)
    if not tr_files:
        raise ValueError(f"No TR files found for dataset {dataset_name}")

    te_files = find_te_files(dataset_name)
    if not te_files:
        raise ValueError(f"No TE files found for dataset {dataset_name}")

    all_tr_data: List[List[float]] = []
    for f in tr_files:
        all_tr_data.extend(load_tr_rows(f))

    all_te_with_labels: List[Tuple[List[float], int]] = []
    for f in te_files:
        all_te_with_labels.extend(load_te_rows(f))

    if not all_tr_data:
        raise ValueError("No TR rows found")
    if not all_te_with_labels:
        raise ValueError("No TE rows found")

    novelty_data = [x for x, label in all_te_with_labels if label == 1]
    normal_te_data = [x for x, label in all_te_with_labels if label == 0]

    if normal_te_data:
        normal_data = normal_te_data
    else:
        normal_data = random.sample(all_tr_data, min(n_normal_sample, len(all_tr_data)))

    te_total = len(all_te_with_labels)
    te_novelty = len(novelty_data)
    te_normal = len(normal_te_data)
    normal_source = "TE" if normal_te_data else f"TR(sampled={len(normal_data)})"

    n_batch_sizes = 30
    min_bs = 16
    max_bs = min(1024, len(all_tr_data))
    batch_sizes = sorted(set(
        max(1, int(min_bs * (max_bs / min_bs) ** (i / (n_batch_sizes - 1))))
        for i in range(n_batch_sizes)
    ))

    print(f"Dataset: {dataset_name}")
    print(f"TR rows: {len(all_tr_data)}")
    print(f"TE total: {te_total} (normal=0: {te_normal}, anomaly=1: {te_novelty})")
    print(f"Normal ref: {normal_source}")
    print(f"Trees: {n_trees}, max_depth: {max_depth}, min_split: {min_split}, probes/tree: {n_probes_per_tree}")
    print(f"Init range: Z-score (threshold=3.0)")
    print()

    for func_name, score_func in [("s' = 2^(-d/h(n))", h_func), ("s = 2^(-d/c(n))", c_func)]:
        print(f"=== {func_name} ===")
        print()
        header = f"{'batch_size':>10} | {'rw_mean_d':>9} | {'rw_score':>10} | {'nov_mean_d':>10} | {'reg_mean_d':>10} | {'nov_detected':>14} | {'reg_correct':>12} | {'avg_nov_sc':>11} | {'avg_norm_sc':>12}"
        print(header)
        print("-" * 110)

        all_rows: List[List] = []

        for bs in batch_sizes:
            forest = train(n_trees, max_depth, bs, min_split, all_tr_data)
            rw_mean_d, rw_std_d = test_probe(forest, bs, n_probes_per_tree)
            rw_score = 2.0 ** (-rw_mean_d / score_func(bs))
            res = evaluate_with_func(forest, bs, novelty_data, normal_data, rw_mean_d, score_func)

            nov_label = f"{res['tp']}/{res['total_pos']}"
            reg_label = f"{res['tn']}/{res['total_neg']}"

            print(f"{bs:>10} | {rw_mean_d:>9.4f} | {rw_score:>10.6f} | {res['avg_nov_depth']:>10.4f} | {res['avg_norm_depth']:>10.4f} | {nov_label:>14} | {reg_label:>12} | {res['avg_nov_score']:>11.6f} | {res['avg_norm_score']:>12.6f}")

            all_rows.append([bs, rw_mean_d, rw_std_d, rw_score,
                             res["tp"], res["fp"], res["tn"], res["fn"],
                             res["avg_nov_score"], res["avg_norm_score"],
                             res["avg_nov_depth"], res["avg_norm_depth"]])

        print("-" * 110)

        def stats(vals: List[float]) -> Tuple[float, float]:
            m = sum(vals) / len(vals)
            sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
            return m, sd

        rw_score_vals = [r[3] for r in all_rows]
        m_rw, s_rw = stats(rw_score_vals)

        print(f"{'mean':>10} | {m_rw:>9.4f} | {m_rw:>10.6f}")
        print(f"{'std':>10} | {s_rw:>9.4f} | {s_rw:>10.6f}")
        print()

        output_dir = os.path.join(PROJECT_ROOT, "data_results")
        os.makedirs(output_dir, exist_ok=True)
        suffix = "h" if score_func == h_func else "c"
        out_path = os.path.join(output_dir, f"{dataset_name}_novelty_{suffix}.csv")

        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["batch_size", "rw_mean_d", "rw_std_d", "rw_score",
                             "tp", "fp", "tn", "fn", "avg_nov_score", "avg_norm_score",
                             "nov_mean_d", "reg_mean_d"])
            for row in all_rows:
                writer.writerow(row)
            writer.writerow(["mean", "", "", m_rw, "", "", "", "", "", "", "", ""])
            writer.writerow(["std", "", "", s_rw, "", "", "", "", "", "", "", ""])

        print(f"Results saved to {out_path}")
        print()


if __name__ == "__main__":
    main()
