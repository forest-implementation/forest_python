# TENTO PROJEKT JE HLAVNI COMPARISON PROJEKT MEZI HACKO A CECKO S FIXNIM THRESHOLDEM TREBA 0.5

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

N_TREES = 30
MAX_DEPTH = 30
MIN_SPLIT = 0
BATCH_SIZE = 256
N_RUNS = 30
N_REF = 30
THRESHOLD = 0.7

# Datasety k vynechani (bez appendixu, napr. "9_census")
SKIP_DATASETS: List[str] = ["9_census"]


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
# McNemar's test
# ---------------------------------------------------------------------------

def mcnemar_test(labels: List[int], scores_a: List[float], scores_b: List[float], threshold: float) -> Tuple[float, float]:
    b_count = 0
    c_count = 0

    for label, sa, sb in zip(labels, scores_a, scores_b):
        pred_a = 1 if sa > threshold else 0
        pred_b = 1 if sb > threshold else 0
        a_correct = (pred_a == label)
        b_correct = (pred_b == label)

        if a_correct and not b_correct:
            b_count += 1
        elif not a_correct and b_correct:
            c_count += 1

    total = b_count + c_count
    if total == 0:
        return 0.0, 1.0

    chi2 = (abs(b_count - c_count) - 1) ** 2 / (b_count + c_count)
    p = _chi2_pvalue(chi2, df=1)
    return chi2, p


def _chi2_pvalue(chi2: float, df: int) -> float:
    if chi2 <= 0:
        return 1.0
    x = math.sqrt(chi2 / 2.0)
    return _erfc(x)


def _erfc(x: float) -> float:
    t = 1.0 / (1.0 + 0.5 * abs(x))
    tau = t * math.exp(-x * x - 1.26551223
                       + t * (1.00002368
                              + t * (0.37409196
                                     + t * (0.09678418
                                            + t * (-0.18628806
                                                   + t * (0.27886807
                                                          + t * (-1.13520398
                                                                 + t * (1.48851587
                                                                        + t * (-0.82215223
                                                                               + t * 0.17087277)))))))))
    return tau if x >= 0 else 2.0 - tau


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank test
# ---------------------------------------------------------------------------

def wilcoxon_signed_rank(a: List[float], b: List[float]) -> Tuple[float, float]:
    diffs = [x - y for x, y in zip(a, b) if x != y]
    if not diffs:
        return 0.0, 1.0
    abs_diffs = [abs(d) for d in diffs]
    sorted_abs = sorted(enumerate(abs_diffs), key=lambda x: x[1])

    ranks = [0.0] * len(diffs)
    i = 0
    while i < len(sorted_abs):
        j = i
        while j < len(sorted_abs) - 1 and sorted_abs[j + 1][1] == sorted_abs[i][1]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[sorted_abs[k][0]] = avg_rank
        i = j + 1

    w_plus = sum(r for d, r in zip(diffs, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(diffs, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)

    n = len(diffs)
    mean_w = n * (n + 1) / 4.0
    std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if std_w == 0:
        return w_stat, 1.0
    z = (w_stat - mean_w) / std_w
    z_abs = abs(z)
    if z_abs > 8.0:
        log_p = math.log(2) - 0.5 * z_abs ** 2 - 0.5 * math.log(2 * math.pi) - math.log(z_abs)
        p = math.exp(log_p)
    else:
        p = 2.0 * (1.0 - _normal_cdf(z_abs))
    p = max(0.0, min(1.0, p))
    return w_stat, p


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

def get_dataset_names() -> List[str]:
    names = set()
    for f in os.listdir(os.path.join(DATA_DIR, "TRVA")):
        if f.endswith("_TRVA.csv"):
            names.add(f.replace("_TRVA.csv", ""))
    return sorted(names)


def run_dataset(dataset_name: str) -> dict | None:
    tr_files = find_tr_files(dataset_name)
    te_files = find_te_files(dataset_name)
    if not tr_files or not te_files:
        return None

    train_data: List[List[float]] = []
    for f in tr_files:
        train_data.extend(load_tr_rows(f))

    te_with_labels: List[Tuple[List[float], int]] = []
    for f in te_files:
        te_with_labels.extend(load_te_rows(f))

    if not train_data or not te_with_labels:
        return None

    test_data = [x for x, _ in te_with_labels]
    test_labels = [l for _, l in te_with_labels]
    n_novelty = sum(1 for l in test_labels if l == 1)
    n_normal = sum(1 for l in test_labels if l == 0)
    batch_size = min(BATCH_SIZE, len(train_data))

    # Accumulate across 30 runs
    all_scores_h: List[float] = []
    all_scores_o: List[float] = []
    all_labels: List[int] = []

    total_nov_det_h = 0
    total_nov_det_o = 0
    total_reg_det_h = 0
    total_reg_det_o = 0

    for run_id in range(N_RUNS):
        random.seed(42 + run_id)

        forest = train(N_TREES, MAX_DEPTH, batch_size, MIN_SPLIT, train_data)

        scores_h = [score_point(forest, x, batch_size, h_func) for x in test_data]
        scores_o = [score_point(forest, x, batch_size, c_func) for x in test_data]

        all_scores_h.extend(scores_h)
        all_scores_o.extend(scores_o)
        all_labels.extend(test_labels)

        for s, l in zip(scores_h, test_labels):
            if l == 1 and s > THRESHOLD:
                total_nov_det_h += 1
            if l == 0 and s <= THRESHOLD:
                total_reg_det_h += 1

        for s, l in zip(scores_o, test_labels):
            if l == 1 and s > THRESHOLD:
                total_nov_det_o += 1
            if l == 0 and s <= THRESHOLD:
                total_reg_det_o += 1

    # Statistical tests on aggregated scores (30 * N test points)
    chi2, p_mcnemar = mcnemar_test(all_labels, all_scores_h, all_scores_o, THRESHOLD)
    w_stat, p_wilcoxon = wilcoxon_signed_rank(all_scores_h, all_scores_o)

    total_tests = len(all_labels)

    return {
        "dataset": dataset_name,
        "n_train": len(train_data),
        "n_test": n_novelty + n_normal,
        "n_novelty": n_novelty,
        "n_normal": n_normal,
        "batch_size": batch_size,
        "n_runs": N_RUNS,
        "total_tests": total_tests,
        "nov_det_h": total_nov_det_h,
        "nov_det_o": total_nov_det_o,
        "reg_det_h": total_reg_det_h,
        "reg_det_o": total_reg_det_o,
        "nov_rate_h": total_nov_det_h / (n_novelty * N_RUNS) if n_novelty > 0 else 0.0,
        "nov_rate_o": total_nov_det_o / (n_novelty * N_RUNS) if n_novelty > 0 else 0.0,
        "reg_rate_h": total_reg_det_h / (n_normal * N_RUNS) if n_normal > 0 else 0.0,
        "reg_rate_o": total_reg_det_o / (n_normal * N_RUNS) if n_normal > 0 else 0.0,
        "mcnemar_chi2": chi2,
        "mcnemar_p": p_mcnemar,
        "mcnemar_pass": "ANO" if p_mcnemar < 0.05 else "NE",
        "wilcoxon_w": w_stat,
        "wilcoxon_p": p_wilcoxon,
        "wilcoxon_pass": "ANO" if p_wilcoxon < 0.05 else "NE",
    }


def main() -> None:
    all_datasets = get_dataset_names()

    # Apply skip list first
    datasets = [d for d in all_datasets if d not in SKIP_DATASETS]

    if SKIP_DATASETS:
        print(f"Skipped: {', '.join(SKIP_DATASETS)}")

    # --- uncomment to run ALL (non-skipped) datasets ---
    datasets = datasets

    # --- currently running only first 3 ---
    #datasets = datasets[:3]

    print(f"Datasets found: {len(all_datasets)}, running: {len(datasets)}")
    print(f"Settings: trees={N_TREES}, depth={MAX_DEPTH}, min_split={MIN_SPLIT}, batch={BATCH_SIZE}, runs={N_RUNS}, thr={THRESHOLD}")
    print(f"Datasets: {', '.join(datasets)}")
    print()

    results = []
    for i, ds in enumerate(datasets, 1):
        print(f"[{i}/{len(datasets)}] {ds}...", end=" ", flush=True)
        r = run_dataset(ds)
        if r is None:
            print("SKIP")
            continue
        results.append(r)
        print(f"train={r['n_train']} test={r['n_test']} nov={r['n_novelty']} norm={r['n_normal']} | "
              f"h: nov={r['nov_rate_h']:.2%} reg={r['reg_rate_h']:.2%} | "
              f"o: nov={r['nov_rate_o']:.2%} reg={r['reg_rate_o']:.2%} | "
              f"McNemar={r['mcnemar_pass']} Wilcoxon={r['wilcoxon_pass']}")

    if not results:
        print("No results.")
        return

    # Summary table
    print()
    print("=" * 110)
    print(f"{'Dataset':<20} {'N':>6} {'Nov':>6} | {'h nov_det':>12} {'h reg_det':>12} | {'o nov_det':>12} {'o reg_det':>12} | McNemar | Wilcoxon")
    print("-" * 110)

    h_nov_total = 0
    h_reg_total = 0
    o_nov_total = 0
    o_reg_total = 0
    total_nov = 0
    total_norm = 0
    mcnemar_sig = 0
    wilcoxon_sig = 0

    for r in results:
        nov_total = r['n_novelty'] * N_RUNS
        reg_total = r['n_normal'] * N_RUNS
        print(f"{r['dataset']:<20} {r['n_test']:>6} {r['n_novelty']:>6} | "
              f"{r['nov_det_h']:>6}/{nov_total:<5} ({r['nov_rate_h']:.2%})  "
              f"{r['reg_det_h']:>6}/{reg_total:<5} ({r['reg_rate_h']:.2%}) | "
              f"{r['nov_det_o']:>6}/{nov_total:<5} ({r['nov_rate_o']:.2%})  "
              f"{r['reg_det_o']:>6}/{reg_total:<5} ({r['reg_rate_o']:.2%}) | "
              f"{r['mcnemar_pass']:>7}  {r['wilcoxon_pass']:>8}")

        h_nov_total += r['nov_det_h']
        h_reg_total += r['reg_det_h']
        o_nov_total += r['nov_det_o']
        o_reg_total += r['reg_det_o']
        total_nov += nov_total
        total_norm += reg_total
        if r['mcnemar_pass'] == "ANO":
            mcnemar_sig += 1
        if r['wilcoxon_pass'] == "ANO":
            wilcoxon_sig += 1

    print("-" * 110)
    print(f"{'TOTAL':<20} {'':>6} {'':>6} | "
          f"{h_nov_total:>6}/{total_nov:<5} ({h_nov_total/total_nov:.2%})  "
          f"{h_reg_total:>6}/{total_norm:<5} ({h_reg_total/total_norm:.2%}) | "
          f"{o_nov_total:>6}/{total_nov:<5} ({o_nov_total/total_nov:.2%})  "
          f"{o_reg_total:>6}/{total_norm:<5} ({o_reg_total/total_norm:.2%}) | "
          f"{'':>7}  {'':>8}")
    print()
    print(f"McNemar significant (p<0.05): {mcnemar_sig}/{len(results)} datasets")
    print(f"Wilcoxon significant (p<0.05): {wilcoxon_sig}/{len(results)} datasets")

    # Save CSV
    output_dir = os.path.join(PROJECT_ROOT, "data_results")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"comparison_threshold{THRESHOLD}.csv")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "n_train", "n_test", "n_novelty", "n_normal", "batch_size", "n_runs", "total_tests",
            "nov_det_h", "nov_det_o", "reg_det_h", "reg_det_o",
            "nov_rate_h", "nov_rate_o", "reg_rate_h", "reg_rate_o",
            "mcnemar_chi2", "mcnemar_p", "mcnemar_pass",
            "wilcoxon_w", "wilcoxon_p", "wilcoxon_pass",
        ])
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
