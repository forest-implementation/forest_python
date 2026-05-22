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


def test_probe_30rn(
    forest: List[INode],
    batch_size: int,
    ref_points: List[List[float]],
) -> Tuple[float, float, float, float]:
    depths = [data_depth(forest, p) for p in ref_points]
    mean_d = sum(depths) / len(depths)
    std_d = (sum((d - mean_d) ** 2 for d in depths) / (len(depths) - 1)) ** 0.5 if len(depths) > 1 else 0.0

    s_prime = 2.0 ** (-mean_d / h_func(batch_size))
    s = 2.0 ** (-mean_d / c_func(batch_size))

    return mean_d, std_d, s_prime, s


def evaluate_novelty(
    forest: List[INode],
    batch_size: int,
    novelty_data: List[List[float]],
    normal_data: List[List[float]],
    ref_mean_d: float,
) -> dict:
    threshold_s_prime = 2.0 ** (-ref_mean_d / h_func(batch_size))
    threshold_s = 2.0 ** (-ref_mean_d / c_func(batch_size))

    tp_sp = fp_sp = tn_sp = fn_sp = 0
    tp_s = fp_s = tn_s = fn_s = 0

    for point in novelty_data:
        d = data_depth(forest, point)
        sp = 2.0 ** (-d / h_func(batch_size))
        s = 2.0 ** (-d / c_func(batch_size))
        if sp > threshold_s_prime:
            tp_sp += 1
        else:
            fn_sp += 1
        if s > threshold_s:
            tp_s += 1
        else:
            fn_s += 1

    for point in normal_data:
        d = data_depth(forest, point)
        sp = 2.0 ** (-d / h_func(batch_size))
        s = 2.0 ** (-d / c_func(batch_size))
        if sp > threshold_s_prime:
            fp_sp += 1
        else:
            tn_sp += 1
        if s > threshold_s:
            fp_s += 1
        else:
            tn_s += 1

    return {
        "sp_tp": tp_sp, "sp_fp": fp_sp, "sp_tn": tn_sp, "sp_fn": fn_sp,
        "s_tp": tp_s, "s_fp": fp_s, "s_tn": tn_s, "s_fn": fn_s,
        "total_pos": len(novelty_data), "total_neg": len(normal_data),
    }


def main() -> None:
    random.seed(42)

    n_trees = 30
    max_depth = 30
    min_split = 2
    n_ref = 30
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
        normal_data = random.sample(all_tr_data, min(1000, len(all_tr_data)))

    ref_nov = random.sample(novelty_data, min(n_ref, len(novelty_data)))
    ref_reg = random.sample(normal_data, min(n_ref, len(normal_data)))
    ref_points = ref_nov + ref_reg

    te_total = len(all_te_with_labels)
    te_novelty = len(novelty_data)
    te_normal = len(normal_te_data)
    normal_source = "TE" if normal_te_data else f"TR(sampled={len(normal_data)})"

    n_batch_sizes = 30
    min_bs = 32
    max_bs = min(1024, len(all_tr_data))
    batch_sizes = sorted(set(
        max(1, int(min_bs * (max_bs / min_bs) ** (i / (n_batch_sizes - 1))))
        for i in range(n_batch_sizes)
    ))
    # TODO: TADY SI MUZES HRAT
    #batch_sizes = [32]*30

    print(f"Dataset: {dataset_name}")
    print(f"TR rows: {len(all_tr_data)}")
    print(f"TE total: {te_total} (normal=0: {te_normal}, anomaly=1: {te_novelty})")
    print(f"Normal ref: {normal_source}")
    print(f"Ref points: {len(ref_nov)} nov + {len(ref_reg)} reg = {len(ref_points)} total")
    print(f"Trees: {n_trees}, max_depth: {max_depth}, min_split: {min_split}")
    print(f"Init range: Z-score (threshold=3.0)")
    print()

    header = f"{'batch_size':>10} | {'ref_mean_d':>10} | {'ref_std_d':>9} | {'s_prime':>10} | {'s':>10} | {'nov_detected_sp':>15} | {'reg_correct_sp':>14} || {'nov_detected_s':>14} | {'reg_correct_s':>13}"
    print(header)
    print("-" * 115)

    all_rows: List[List] = []

    for bs in batch_sizes:
        forest = train(n_trees, max_depth, bs, min_split, all_tr_data)
        ref_mean_d, ref_std_d, s_prime, s = test_probe_30rn(forest, bs, ref_points)
        res = evaluate_novelty(forest, bs, novelty_data, normal_data, ref_mean_d)

        sp_nov = f"{res['sp_tp']}/{res['total_pos']}"
        sp_reg = f"{res['sp_tn']}/{res['total_neg']}"
        s_nov = f"{res['s_tp']}/{res['total_pos']}"
        s_reg = f"{res['s_tn']}/{res['total_neg']}"

        print(f"{bs:>10} | {ref_mean_d:>10.4f} | {ref_std_d:>9.4f} | {s_prime:>10.6f} | {s:>10.6f} | {sp_nov:>15} | {sp_reg:>14} || {s_nov:>14} | {s_reg:>13}")

        all_rows.append([bs, ref_mean_d, ref_std_d, s_prime, s,
                         res["sp_tp"], res["sp_fp"], res["sp_tn"], res["sp_fn"],
                         res["s_tp"], res["s_fp"], res["s_tn"], res["s_fn"]])

    print("-" * 115)

    def stats(vals: List[float]) -> Tuple[float, float]:
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
        return m, sd

    s_prime_vals = [r[3] for r in all_rows]
    s_vals = [r[4] for r in all_rows]

    m_sp, s_sp = stats(s_prime_vals)
    m_s, s_s = stats(s_vals)

    print(f"{'mean':>10} | {'':>10} | {'':>9} | {m_sp:>10.6f} | {m_s:>10.6f}")
    print(f"{'std':>10} | {'':>10} | {'':>9} | {s_sp:>10.6f} | {s_s:>10.6f}")

    output_dir = os.path.join(PROJECT_ROOT, "data_results")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{dataset_name}_novelty30rn.csv")

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["batch_size", "ref_mean_d", "ref_std_d", "s_prime", "s",
                         "sp_tp", "sp_fp", "sp_tn", "sp_fn",
                         "s_tp", "s_fp", "s_tn", "s_fn"])
        for row in all_rows:
            writer.writerow(row)
        writer.writerow(["mean", "", "", m_sp, m_s, "", "", "", "", "", "", "", ""])
        writer.writerow(["std", "", "", s_sp, s_s, "", "", "", "", "", "", "", ""])

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
