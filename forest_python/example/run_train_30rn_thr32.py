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
# Normality test: Shapiro-Wilk
# ---------------------------------------------------------------------------

def shapiro_wilk(data: List[float]) -> Tuple[float, float]:
    n = len(data)
    if n < 3:
        return 1.0, 1.0

    x = sorted(data)
    mean_x = sum(x) / n

    m = [_normal_ppf((i - 0.375) / (n + 0.25)) for i in range(1, n + 1)]
    m_sum = sum(v * v for v in m)
    m_norm = [v / math.sqrt(m_sum) for v in m]

    numerator = sum(m_norm[i] * x[i] for i in range(n)) ** 2
    denominator = sum((xi - mean_x) ** 2 for xi in x)

    if denominator == 0:
        return 1.0, 1.0

    W = numerator / denominator

    if W >= 1.0:
        return 1.0, 1.0

    if n <= 11:
        mu = _royston_mu_small(n)
        sigma = _royston_sigma_small(n)
    else:
        mu = 1.0 - 2.0 / (n ** 0.5)
        sigma = 0.2 / (n ** 0.5)

    z = (W - mu) / sigma if sigma > 0 else 0.0
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    p = max(0.0, min(1.0, p))

    return W, p


def _normal_ppf(p: float) -> float:
    if p <= 0:
        return -10.0
    if p >= 1:
        return 10.0
    if p == 0.5:
        return 0.0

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
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    n_runs = 30
    batch_size = 32
    n_trees = 30
    max_depth = 30
    min_split = 2
    n_ref = 30
    dataset_name = "http"

    random.seed(42)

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

    # Fixní testovací body (30 nov + 30 reg)
    ref_nov = random.sample(novelty_data, min(n_ref, len(novelty_data)))
    ref_reg = random.sample(normal_data, min(n_ref, len(normal_data)))

    te_total = len(all_te_with_labels)
    te_novelty = len(novelty_data)
    te_normal = len(normal_te_data)
    normal_source = "TE" if normal_te_data else f"TR(sampled={len(normal_data)})"

    print(f"Dataset: {dataset_name}")
    print(f"TR rows: {len(all_tr_data)}")
    print(f"TE total: {te_total} (normal=0: {te_normal}, anomaly=1: {te_novelty})")
    print(f"Normal ref: {normal_source}")
    print(f"Test points: {len(ref_nov)} nov + {len(ref_reg)} reg")
    print(f"Runs: {n_runs}, batch_size: {batch_size} (fixní)")
    print(f"Trees: {n_trees}, max_depth: {max_depth}, min_split: {min_split}")
    print()

    # Phase 1: run 30 forests, collect mean scores from 30 regular ref points each
    run_means_sp: List[float] = []
    run_means_s: List[float] = []
    run_details: List[dict] = []

    for run_id in range(n_runs):
        seed = 42 + run_id
        random.seed(seed)

        forest = train(n_trees, max_depth, batch_size, min_split, all_tr_data)

        # Nový sample 30 regular bodů pro threshold v každém runu
        remaining_normal = [x for x in normal_data if x not in ref_reg]
        if len(remaining_normal) >= n_ref:
            threshold_reg = random.sample(remaining_normal, n_ref)
        else:
            threshold_reg = random.sample(normal_data, min(n_ref, len(normal_data)))

        scores_sp = [score_point(forest, p, batch_size, h_func) for p in threshold_reg]
        scores_s = [score_point(forest, p, batch_size, c_func) for p in threshold_reg]

        mean_sp = sum(scores_sp) / len(scores_sp)
        mean_s = sum(scores_s) / len(scores_s)

        run_means_sp.append(mean_sp)
        run_means_s.append(mean_s)

        run_details.append({
            "run": run_id,
            "mean_sp": mean_sp,
            "mean_s": mean_s,
            "scores_sp": scores_sp,
            "scores_s": scores_s,
        })

        print(f"  run {run_id:>2}: mean_sp={mean_sp:.5f}  mean_s={mean_s:.5f}")

    # Phase 2: test normality on the 30 run-means
    W_sp, p_sp = shapiro_wilk(run_means_sp)
    W_s, p_s = shapiro_wilk(run_means_s)

    is_normal_sp = p_sp >= 0.05
    is_normal_s = p_s >= 0.05

    # Phase 3: compute threshold from the 30 run-means
    global_mean_sp = sum(run_means_sp) / len(run_means_sp)
    global_std_sp = (sum((v - global_mean_sp) ** 2 for v in run_means_sp) / (len(run_means_sp) - 1)) ** 0.5 if len(run_means_sp) > 1 else 0.0
    threshold_sp = global_mean_sp + 3.0 * global_std_sp

    global_mean_s = sum(run_means_s) / len(run_means_s)
    global_std_s = (sum((v - global_mean_s) ** 2 for v in run_means_s) / (len(run_means_s) - 1)) ** 0.5 if len(run_means_s) > 1 else 0.0
    threshold_s = global_mean_s + 3.0 * global_std_s

    print()
    print(f"=== Normality test on {n_runs} run-means ===")
    print(f"  s' (hacko):     W={W_sp:.4f}  p={p_sp:.4f}  normal={'YES' if is_normal_sp else 'NO'}")
    print(f"  s  (old_hacko): W={W_s:.4f}  p={p_s:.4f}  normal={'YES' if is_normal_s else 'NO'}")
    print()
    print(f"=== Threshold (mean + 3*std) ===")
    print(f"  s': mean={global_mean_sp:.5f}  std={global_std_sp:.5f}  thr={threshold_sp:.5f}")
    print(f"  s:  mean={global_mean_s:.5f}  std={global_std_s:.5f}  thr={threshold_s:.5f}")
    print()

    # Phase 4: evaluate on fixed test points using a fresh forest
    random.seed(42)
    forest_eval = train(n_trees, max_depth, batch_size, min_split, all_tr_data)

    tp_sp = fp_sp = tn_sp = fn_sp = 0
    tp_s = fp_s = tn_s = fn_s = 0

    for point in ref_nov:
        sp = score_point(forest_eval, point, batch_size, h_func)
        s = score_point(forest_eval, point, batch_size, c_func)
        if sp > threshold_sp:
            tp_sp += 1
        else:
            fn_sp += 1
        if s > threshold_s:
            tp_s += 1
        else:
            fn_s += 1

    for point in ref_reg:
        sp = score_point(forest_eval, point, batch_size, h_func)
        s = score_point(forest_eval, point, batch_size, c_func)
        if sp > threshold_sp:
            fp_sp += 1
        else:
            tn_sp += 1
        if s > threshold_s:
            fp_s += 1
        else:
            tn_s += 1

    print(f"=== Evaluation on test points ===")
    print(f"  s': nov={tp_sp}/{len(ref_nov)}  reg={tn_sp}/{len(ref_reg)}")
    print(f"  s:  nov={tp_s}/{len(ref_nov)}  reg={tn_s}/{len(ref_reg)}")

    output_dir = os.path.join(PROJECT_ROOT, "data_results")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{dataset_name}_novelty30rn_thr32_agg.csv")

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "run", "mean_sp", "mean_s",
        ])
        for d in run_details:
            writer.writerow([d["run"], d["mean_sp"], d["mean_s"]])
        writer.writerow([])
        writer.writerow(["normality_summary"])
        writer.writerow(["metric", "W", "p", "is_normal", "global_mean", "global_std", "threshold"])
        writer.writerow(["sp", W_sp, p_sp, 1 if is_normal_sp else 0, global_mean_sp, global_std_sp, threshold_sp])
        writer.writerow(["s", W_s, p_s, 1 if is_normal_s else 0, global_mean_s, global_std_s, threshold_s])
        writer.writerow([])
        writer.writerow(["evaluation"])
        writer.writerow(["metric", "tp", "fp", "tn", "fn", "total_pos", "total_neg"])
        writer.writerow(["sp", tp_sp, fp_sp, tn_sp, fn_sp, len(ref_nov), len(ref_reg)])
        writer.writerow(["s", tp_s, fp_s, tn_s, fn_s, len(ref_nov), len(ref_reg)])

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
