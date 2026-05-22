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
# Kolmogorov-Smirnov test against normal distribution
# ---------------------------------------------------------------------------

def kolmogorov_smirnov(data: List[float]) -> Tuple[float, float]:
    n = len(data)
    if n < 2:
        return 0.0, 1.0

    x = sorted(data)
    mean_x = sum(x) / n
    std_x = (sum((v - mean_x) ** 2 for v in x) / (n - 1)) ** 0.5

    if std_x == 0:
        return 0.0, 1.0

    d_max = 0.0
    for i, xi in enumerate(x):
        z = (xi - mean_x) / std_x
        f_normal = _normal_cdf(z)
        f_empirical_low = i / n
        f_empirical_high = (i + 1) / n
        d_max = max(d_max, abs(f_empirical_low - f_normal), abs(f_empirical_high - f_normal))

    if d_max == 0:
        return 0.0, 1.0

    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d_max
    p = _kolmogorov_p(lam)

    return d_max, p


def _kolmogorov_p(lam: float) -> float:
    if lam < 0.01:
        return 1.0
    if lam > 3.0:
        return 0.0

    p = 0.0
    for k in range(1, 20):
        term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
        p += term
        if abs(term) < 1e-10:
            break
    return max(0.0, min(1.0, p))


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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    n_runs = 30
    n_trees = 30
    max_depth = 30
    min_split = 2
    n_ref = 30
    dataset_name = "ALOI"

    min_bs = 32
    max_bs = 1024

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

    ref_nov = random.sample(novelty_data, min(n_ref, len(novelty_data)))
    ref_reg = random.sample(normal_data, min(n_ref, len(normal_data)))

    max_bs = min(max_bs, len(all_tr_data))
    batch_sizes = sorted(set(
        max(min_bs, int(min_bs * (max_bs / min_bs) ** (i / 29)))
        for i in range(30)
    ))

    te_total = len(all_te_with_labels)
    te_novelty = len(novelty_data)
    te_normal = len(normal_te_data)
    normal_source = "TE" if normal_te_data else f"TR(sampled={len(normal_data)})"

    print(f"Dataset: {dataset_name}")
    print(f"TR rows: {len(all_tr_data)}")
    print(f"TE total: {te_total} (normal=0: {te_normal}, anomaly=1: {te_novelty})")
    print(f"Normal ref: {normal_source}")
    print(f"Test points: {len(ref_nov)} nov + {len(ref_reg)} reg")
    print(f"Runs per batch: {n_runs}, batch_sizes: {len(batch_sizes)} ({min_bs}-{max_bs})")
    print(f"Trees: {n_trees}, max_depth: {max_depth}, min_split: {min_split}")
    print(f"Normality test: Kolmogorov-Smirnov (alpha=0.05)")
    print()

    all_rows: List[dict] = []

    # Collect ALL run-means across all batch sizes for global stats
    global_means_sp: List[float] = []
    global_means_s: List[float] = []

    for bs_idx, bs in enumerate(batch_sizes):
        print(f"[{bs_idx+1}/{len(batch_sizes)}] batch_size={bs}")

        run_means_sp: List[float] = []
        run_means_s: List[float] = []

        for run_id in range(n_runs):
            seed = 42 + bs_idx * 1000 + run_id
            random.seed(seed)

            forest = train(n_trees, max_depth, bs, min_split, all_tr_data)

            remaining_normal = [x for x in normal_data if x not in ref_reg]
            if len(remaining_normal) >= n_ref:
                threshold_reg = random.sample(remaining_normal, n_ref)
            else:
                threshold_reg = random.sample(normal_data, min(n_ref, len(normal_data)))

            scores_sp = [score_point(forest, p, bs, h_func) for p in threshold_reg]
            scores_s = [score_point(forest, p, bs, c_func) for p in threshold_reg]

            mean_sp = sum(scores_sp) / len(scores_sp)
            mean_s = sum(scores_s) / len(scores_s)

            run_means_sp.append(mean_sp)
            run_means_s.append(mean_s)
            global_means_sp.append(mean_sp)
            global_means_s.append(mean_s)

        D_sp, p_sp = kolmogorov_smirnov(run_means_sp)
        D_s, p_s = kolmogorov_smirnov(run_means_s)

        is_normal_sp = p_sp >= 0.05
        is_normal_s = p_s >= 0.05

        local_mean_sp = sum(run_means_sp) / len(run_means_sp)
        local_std_sp = (sum((v - local_mean_sp) ** 2 for v in run_means_sp) / (len(run_means_sp) - 1)) ** 0.5 if len(run_means_sp) > 1 else 0.0
        local_thr_sp = local_mean_sp + 3.0 * local_std_sp

        local_mean_s = sum(run_means_s) / len(run_means_s)
        local_std_s = (sum((v - local_mean_s) ** 2 for v in run_means_s) / (len(run_means_s) - 1)) ** 0.5 if len(run_means_s) > 1 else 0.0
        local_thr_s = local_mean_s + 3.0 * local_std_s

        random.seed(42 + bs_idx * 1000 + n_runs)
        forest_eval = train(n_trees, max_depth, bs, min_split, all_tr_data)

        tp_sp = fp_sp = tn_sp = fn_sp = 0
        tp_s = fp_s = tn_s = fn_s = 0

        for point in ref_nov:
            sp = score_point(forest_eval, point, bs, h_func)
            s = score_point(forest_eval, point, bs, c_func)
            if sp > local_thr_sp:
                tp_sp += 1
            else:
                fn_sp += 1
            if s > local_thr_s:
                tp_s += 1
            else:
                fn_s += 1

        for point in ref_reg:
            sp = score_point(forest_eval, point, bs, h_func)
            s = score_point(forest_eval, point, bs, c_func)
            if sp > local_thr_sp:
                fp_sp += 1
            else:
                tn_sp += 1
            if s > local_thr_s:
                fp_s += 1
            else:
                tn_s += 1

        print(f"  sp: D={D_sp:.4f} p={p_sp:.4f} norm={'Y' if is_normal_sp else 'N'} | mean={local_mean_sp:.5f} std={local_std_sp:.5f} thr={local_thr_sp:.5f} | nov={tp_sp}/{len(ref_nov)} reg={tn_sp}/{len(ref_reg)}")
        print(f"  s:  D={D_s:.4f} p={p_s:.4f} norm={'Y' if is_normal_s else 'N'} | mean={local_mean_s:.5f} std={local_std_s:.5f} thr={local_thr_s:.5f} | nov={tp_s}/{len(ref_nov)} reg={tn_s}/{len(ref_reg)}")

        all_rows.append({
            "bs": bs,
            "sp_D": D_sp, "sp_p": p_sp, "sp_norm": 1 if is_normal_sp else 0,
            "sp_mean": local_mean_sp, "sp_std": local_std_sp, "sp_thr": local_thr_sp,
            "sp_tp": tp_sp, "sp_fp": fp_sp, "sp_tn": tn_sp, "sp_fn": fn_sp,
            "s_D": D_s, "s_p": p_s, "s_norm": 1 if is_normal_s else 0,
            "s_mean": local_mean_s, "s_std": local_std_s, "s_thr": local_thr_s,
            "s_tp": tp_s, "s_fp": fp_s, "s_tn": tn_s, "s_fn": fn_s,
        })

    # -----------------------------------------------------------------------
    # Global stats: mean + std across ALL batch sizes (30 x 30 = 900 run-means)
    # -----------------------------------------------------------------------

    print()
    print("=" * 80)
    print("GLOBAL threshold: mean + 3*std across ALL batch sizes")
    print("=" * 80)

    g_mean_sp = sum(global_means_sp) / len(global_means_sp)
    g_std_sp = (sum((v - g_mean_sp) ** 2 for v in global_means_sp) / (len(global_means_sp) - 1)) ** 0.5 if len(global_means_sp) > 1 else 0.0
    g_thr_sp = g_mean_sp + 3.0 * g_std_sp

    g_mean_s = sum(global_means_s) / len(global_means_s)
    g_std_s = (sum((v - g_mean_s) ** 2 for v in global_means_s) / (len(global_means_s) - 1)) ** 0.5 if len(global_means_s) > 1 else 0.0
    g_thr_s = g_mean_s + 3.0 * g_std_s

    D_g_sp, p_g_sp = kolmogorov_smirnov(global_means_sp)
    D_g_s, p_g_s = kolmogorov_smirnov(global_means_s)

    print(f"  s': N={len(global_means_sp)}  mean={g_mean_sp:.5f}  std={g_std_sp:.5f}  thr={g_thr_sp:.5f}  D={D_g_sp:.4f}  p={p_g_sp:.4f}  norm={'Y' if p_g_sp >= 0.05 else 'N'}")
    print(f"  s:  N={len(global_means_s)}  mean={g_mean_s:.5f}  std={g_std_s:.5f}  thr={g_thr_s:.5f}  D={D_g_s:.4f}  p={p_g_s:.4f}  norm={'Y' if p_g_s >= 0.05 else 'N'}")
    print()

    # Evaluate with global threshold on each batch size
    print("Evaluation with GLOBAL threshold per batch size:")
    print(f"  {'batch_size':>10} | {'nov_sp':>8} {'reg_sp':>8} | {'nov_s':>8} {'reg_s':>8}")
    print("  " + "-" * 55)

    g_tp_sp_total = 0
    g_tn_sp_total = 0
    g_tp_s_total = 0
    g_tn_s_total = 0

    for bs_idx, bs in enumerate(batch_sizes):
        random.seed(42 + bs_idx * 1000 + n_runs)
        forest_eval = train(n_trees, max_depth, bs, min_split, all_tr_data)

        tp_sp = fp_sp = tn_sp = fn_sp = 0
        tp_s = fp_s = tn_s = fn_s = 0

        for point in ref_nov:
            sp = score_point(forest_eval, point, bs, h_func)
            s = score_point(forest_eval, point, bs, c_func)
            if sp > g_thr_sp:
                tp_sp += 1
            else:
                fn_sp += 1
            if s > g_thr_s:
                tp_s += 1
            else:
                fn_s += 1

        for point in ref_reg:
            sp = score_point(forest_eval, point, bs, h_func)
            s = score_point(forest_eval, point, bs, c_func)
            if sp > g_thr_sp:
                fp_sp += 1
            else:
                tn_sp += 1
            if s > g_thr_s:
                fp_s += 1
            else:
                tn_s += 1

        g_tp_sp_total += tp_sp
        g_tn_sp_total += tn_sp
        g_tp_s_total += tp_s
        g_tn_s_total += tn_s

        print(f"  {bs:>10} | {tp_sp:>3}/{len(ref_nov):>3}  {tn_sp:>3}/{len(ref_reg):>3} | {tp_s:>3}/{len(ref_nov):>3}  {tn_s:>3}/{len(ref_reg):>3}")

    print("  " + "-" * 55)
    total_nov = len(ref_nov) * len(batch_sizes)
    total_reg = len(ref_reg) * len(batch_sizes)
    print(f"  {'TOTAL':>10} | {g_tp_sp_total:>3}/{total_nov:>3}  {g_tn_sp_total:>3}/{total_reg:>3} | {g_tp_s_total:>3}/{total_nov:>3}  {g_tn_s_total:>3}/{total_reg:>3}")

    output_dir = os.path.join(PROJECT_ROOT, "data_results")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{dataset_name}_novelty30rn_thr_batch_ks.csv")

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "batch_size",
            "sp_D", "sp_p", "sp_is_normal", "sp_mean", "sp_std", "sp_threshold",
            "sp_tp", "sp_fp", "sp_tn", "sp_fn",
            "s_D", "s_p", "s_is_normal", "s_mean", "s_std", "s_threshold",
            "s_tp", "s_fp", "s_tn", "s_fn",
        ])
        for r in all_rows:
            writer.writerow([
                r["bs"], r["sp_D"], r["sp_p"], r["sp_norm"], r["sp_mean"], r["sp_std"], r["sp_thr"],
                r["sp_tp"], r["sp_fp"], r["sp_tn"], r["sp_fn"],
                r["s_D"], r["s_p"], r["s_norm"], r["s_mean"], r["s_std"], r["s_thr"],
                r["s_tp"], r["s_fp"], r["s_tn"], r["s_fn"],
            ])
        writer.writerow([])
        writer.writerow(["global_threshold"])
        writer.writerow(["metric", "N", "mean", "std", "threshold", "D", "p", "is_normal"])
        writer.writerow(["sp", len(global_means_sp), g_mean_sp, g_std_sp, g_thr_sp, D_g_sp, p_g_sp, 1 if p_g_sp >= 0.05 else 0])
        writer.writerow(["s", len(global_means_s), g_mean_s, g_std_s, g_thr_s, D_g_s, p_g_s, 1 if p_g_s >= 0.05 else 0])
        writer.writerow([])
        writer.writerow(["global_evaluation"])
        writer.writerow(["metric", "tp_total", "tn_total", "total_nov", "total_reg"])
        writer.writerow(["sp", g_tp_sp_total, g_tn_sp_total, total_nov, total_reg])
        writer.writerow(["s", g_tp_s_total, g_tn_s_total, total_nov, total_reg])

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
