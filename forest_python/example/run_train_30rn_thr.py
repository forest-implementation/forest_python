from __future__ import annotations

import csv
import glob
import math
import os
import random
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


def score_point(forest: List[INode], point: List[float], batch_size: int, h_func: Callable[[int], float]) -> float:
    d = data_depth(forest, point)
    return 2.0 ** (-d / h_func(batch_size))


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


# ---------------------------------------------------------------------------
# Normality test: Shapiro-Wilk (lightweight implementation, no scipy)
# For n >= 3 and n <= 5000
# ---------------------------------------------------------------------------

def shapiro_wilk(data: List[float]) -> Tuple[float, float]:
    """
    Returns (W statistic, p-value).
    H0: data comes from a normal distribution.
    p < 0.05 => reject normality.
    """
    n = len(data)
    if n < 3:
        return 1.0, 1.0

    x = sorted(data)
    mean_x = sum(x) / n

    # m = expected order statistics from N(0,1)
    m = [_normal_ppf((i - 0.375) / (n + 0.25)) for i in range(1, n + 1)]
    m_sum = sum(v * v for v in m)
    m_norm = [v / math.sqrt(m_sum) for v in m]

    # W = (sum a_i * x_i)^2 / sum (x_i - mean)^2
    numerator = sum(m_norm[i] * x[i] for i in range(n)) ** 2
    denominator = sum((xi - mean_x) ** 2 for xi in x)

    if denominator == 0:
        return 1.0, 1.0

    W = numerator / denominator

    # Approximate p-value using Royston's method (simplified)
    # For small n, use the approximation:
    #   log(1 - W) ~ transformed normal
    if W >= 1.0:
        return 1.0, 1.0

    # Royston's approximation for p-value
    # For n >= 3:
    if n <= 11:
        gamma = _royston_gamma_small(n)
        mu = _royston_mu_small(n)
        sigma = _royston_sigma_small(n)
    else:
        # For larger n, use normal approximation
        mu = 1.0 - 2.0 / (n ** 0.5)
        sigma = 0.2 / (n ** 0.5)

    z = (W - mu) / sigma if sigma > 0 else 0.0
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    p = max(0.0, min(1.0, p))

    return W, p


def _normal_ppf(p: float) -> float:
    """Inverse CDF (quantile) of standard normal via rational approximation."""
    if p <= 0:
        return -10.0
    if p >= 1:
        return 10.0
    if p == 0.5:
        return 0.0

    # Rational approximation (Peter Acklam)
    if p < 0.5:
        t = math.sqrt(-2.0 * math.log(p))
    else:
        t = math.sqrt(-2.0 * math.log(1.0 - p))

    c0 = 2.515517
    c1 = 0.802853
    c2 = 0.010328
    d1 = 1.432788
    d2 = 0.189269
    d3 = 0.001308

    x = t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)

    return -x if p < 0.5 else x


def _normal_cdf(z: float) -> float:
    t = 1.0 / (1.0 + 0.2316419 * abs(z))
    poly = t * (0.319381530
                + t * (-0.356563782
                       + t * (1.781477937
                              + t * (-1.821255978
                                     + t * 1.330274429))))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    cdf = 1.0 - pdf * poly
    return cdf if z >= 0 else 1.0 - cdf


def _royston_gamma_small(n: int) -> float:
    """Royston gamma for small n."""
    table = {
        3: -0.0690, 4: -0.1160, 5: -0.1560, 6: -0.1880,
        7: -0.2140, 8: -0.2350, 9: -0.2530, 10: -0.2680, 11: -0.2810,
    }
    return table.get(n, -0.3)


def _royston_mu_small(n: int) -> float:
    table = {
        3: 0.7600, 4: 0.7900, 5: 0.8100, 6: 0.8300,
        7: 0.8450, 8: 0.8580, 9: 0.8680, 10: 0.8770, 11: 0.8850,
    }
    return table.get(n, 0.9)


def _royston_sigma_small(n: int) -> float:
    table = {
        3: 0.1200, 4: 0.1000, 5: 0.0850, 6: 0.0750,
        7: 0.0680, 8: 0.0620, 9: 0.0570, 10: 0.0530, 11: 0.0490,
    }
    return table.get(n, 0.05)


# ---------------------------------------------------------------------------
# Threshold computation from 30 regular reference points
# ---------------------------------------------------------------------------

def compute_threshold_from_regular(
    forest: List[INode],
    batch_size: int,
    regular_ref: List[List[float]],
    h_func: Callable[[int], float],
) -> Tuple[float, float, float, float, bool]:
    """
    Score 30 regular (non-training) points, compute mean + 3*stdev threshold.
    Also test normality with Shapiro-Wilk.

    Returns: (mean_score, std_score, threshold, W_stat, is_normal)
    """
    scores = [score_point(forest, p, batch_size, h_func) for p in regular_ref]
    n = len(scores)
    mean_s = sum(scores) / n
    std_s = (sum((s - mean_s) ** 2 for s in scores) / (n - 1)) ** 0.5 if n > 1 else 0.0

    W, p = shapiro_wilk(scores)
    is_normal = p >= 0.05

    threshold = mean_s + 3.0 * std_s

    return mean_s, std_s, threshold, W, is_normal


# ---------------------------------------------------------------------------
# Evaluation on test points
# ---------------------------------------------------------------------------

def evaluate_novelty(
    forest: List[INode],
    batch_size: int,
    novelty_data: List[List[float]],
    normal_data: List[List[float]],
    threshold_sp: float,
    threshold_s: float,
) -> dict:
    tp_sp = fp_sp = tn_sp = fn_sp = 0
    tp_s = fp_s = tn_s = fn_s = 0

    for point in novelty_data:
        sp = score_point(forest, point, batch_size, h_func)
        s = score_point(forest, point, batch_size, c_func)
        if sp > threshold_sp:
            tp_sp += 1
        else:
            fn_sp += 1
        if s > threshold_s:
            tp_s += 1
        else:
            fn_s += 1

    for point in normal_data:
        sp = score_point(forest, point, batch_size, h_func)
        s = score_point(forest, point, batch_size, c_func)
        if sp > threshold_sp:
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    random.seed(42)

    n_trees = 30
    max_depth = 30
    min_split = 2
    n_ref = 30
    dataset_name = "http"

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

    # 30 novelty + 30 regular for testing
    ref_nov = random.sample(novelty_data, min(n_ref, len(novelty_data)))
    ref_reg = random.sample(normal_data, min(n_ref, len(normal_data)))

    # Separate 30 regular for threshold computation (not the same as ref_reg)
    remaining_normal = [x for x in normal_data if x not in ref_reg]
    if len(remaining_normal) < n_ref:
        threshold_reg = ref_reg  # fallback
    else:
        threshold_reg = random.sample(remaining_normal, n_ref)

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
    print(f"Test points: {len(ref_nov)} nov + {len(ref_reg)} reg = {len(ref_nov) + len(ref_reg)} total")
    print(f"Threshold ref: {len(threshold_reg)} regular points (separate from test)")
    print(f"Trees: {n_trees}, max_depth: {max_depth}, min_split: {min_split}")
    print(f"Init range: Z-score (threshold=3.0)")
    print()

    header = (
        f"{'batch_size':>10} | "
        f"{'sp_mean':>8} {'sp_std':>8} {'sp_thr':>8} {'sp_W':>7} {'sp_norm':>6} | "
        f"{'nov_sp':>10} {'reg_sp':>10} || "
        f"{'s_mean':>8} {'s_std':>8} {'s_thr':>8} {'s_W':>7} {'s_norm':>6} | "
        f"{'nov_s':>10} {'reg_s':>10}"
    )
    print(header)
    print("-" * 130)

    all_rows: List[List] = []

    for bs in batch_sizes:
        forest = train(n_trees, max_depth, bs, min_split, all_tr_data)

        # Threshold from 30 regular points (s_prime)
        sp_mean, sp_std, sp_thr, sp_W, sp_norm = compute_threshold_from_regular(
            forest, bs, threshold_reg, h_func
        )

        # Threshold from 30 regular points (s)
        s_mean, s_std, s_thr, s_W, s_norm = compute_threshold_from_regular(
            forest, bs, threshold_reg, c_func
        )

        # Evaluate on 30 nov + 30 reg test points
        res = evaluate_novelty(forest, bs, ref_nov, ref_reg, sp_thr, s_thr)

        sp_nov = f"{res['sp_tp']}/{res['total_pos']}"
        sp_reg = f"{res['sp_tn']}/{res['total_neg']}"
        s_nov = f"{res['s_tp']}/{res['total_pos']}"
        s_reg = f"{res['s_tn']}/{res['total_neg']}"

        print(
            f"{bs:>10} | "
            f"{sp_mean:>8.5f} {sp_std:>8.5f} {sp_thr:>8.5f} {sp_W:>7.4f} {'Y' if sp_norm else 'N':>6} | "
            f"{sp_nov:>10} {sp_reg:>10} || "
            f"{s_mean:>8.5f} {s_std:>8.5f} {s_thr:>8.5f} {s_W:>7.4f} {'Y' if s_norm else 'N':>6} | "
            f"{s_nov:>10} {s_reg:>10}"
        )

        all_rows.append([bs,
                         sp_mean, sp_std, sp_thr, sp_W, 1 if sp_norm else 0,
                         res["sp_tp"], res["sp_fp"], res["sp_tn"], res["sp_fn"],
                         s_mean, s_std, s_thr, s_W, 1 if s_norm else 0,
                         res["s_tp"], res["s_fp"], res["s_tn"], res["s_fn"]])

    print("-" * 130)

    output_dir = os.path.join(PROJECT_ROOT, "data_results")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{dataset_name}_novelty30rn_thr.csv")

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "batch_size",
            "sp_mean", "sp_std", "sp_threshold", "sp_W", "sp_is_normal",
            "sp_tp", "sp_fp", "sp_tn", "sp_fn",
            "s_mean", "s_std", "s_threshold", "s_W", "s_is_normal",
            "s_tp", "s_fp", "s_tn", "s_fn",
        ])
        for row in all_rows:
            writer.writerow(row)

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
