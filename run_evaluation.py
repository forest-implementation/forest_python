"""
Evaluation pipeline: hacko vs old_hacko across 44 ADBench datasets.

For each dataset:
  1. Load best init_range params (method + per-feature thresholds) from params/
  2. Train novelty forest on TRVA (TR rows, label=0 only)
  3. Evaluate on TEVA (TE rows) with both hacko and old_hacko h_func
  4. Save per-dataset results to data_results/<dataset>/

Skipped datasets (too large / missing params): 3_backdoor, 9_census, 31_satimage-2
"""

from __future__ import annotations

import csv
import math
import os
import random
import statistics
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from forest_python.forest import Forest
from forest_python.service import novelty, robust
from forest_python.service.hacko import h as hacko_h
from forest_python.service.old_hacko import c as old_hacko_c

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SKIP_DATASETS = {"3_backdoor", "9_census", "31_satimage-2"}
PARAMS_DIR = "params"
DATA_TRVA = "data/TRVA"
DATA_TEVA = "data/TEVA"
RESULTS_DIR = "data_results"

N_TREES = 30
MAX_DEPTH = 30
BATCH_SIZE = 1024
SEED = 42

METHODS = ["adjusted", "mad", "zscore"]


# ---------------------------------------------------------------------------
# old_hacko h_func wrapper
# old_hacko.c(n) is defined for the outlier/iForest formula.
# For novelty (HST) scoring we use the same 2^(-avg/norm) pattern,
# but substitute c(n) as the normalizer instead of h(n).
# ---------------------------------------------------------------------------

def old_hacko_h(n: int) -> float:
    return old_hacko_c(n)


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_csv(path: str) -> List[List[str]]:
    with open(path, newline="") as f:
        return [row for row in csv.reader(f) if row]


# ---------------------------------------------------------------------------
# Params loading: find best (method, run_id) by median AUC across seeds
# ---------------------------------------------------------------------------

def _parse_auc_from_filename(fname: str) -> Optional[float]:
    """Extract AUC from filename like 6_cardio_t100_1_auc0p932280.csv"""
    try:
        stem = fname.replace(".csv", "")
        auc_part = stem.split("_auc")[-1]
        return float(auc_part.replace("p", "."))
    except Exception:
        return None


def best_method_and_params(dataset_name: str) -> Tuple[str, Dict[int, float], float]:
    """
    Returns (best_method, {feature_index: param_opt}, best_auc).

    Strategy:
      - For each method, collect AUC values from all run files for this dataset.
      - Pick the method with the highest median AUC.
      - From that method's files, pick the single run_id with the highest AUC.
      - Return per-feature param_opt from that run file.
    """
    best_method = None
    best_median_auc = -1.0
    best_auc = -1.0
    best_params: Dict[int, float] = {}

    for method in METHODS:
        method_dir = os.path.join(PARAMS_DIR, "params_per_feature", method)
        if not os.path.isdir(method_dir):
            continue

        # Collect all files for this dataset
        files = [
            f for f in os.listdir(method_dir)
            if f.startswith(dataset_name + "_") and f.endswith(".csv")
        ]
        if not files:
            continue

        aucs = []
        for fname in files:
            auc = _parse_auc_from_filename(fname)
            if auc is not None:
                aucs.append((auc, fname))

        if not aucs:
            continue

        median_auc = statistics.median(a for a, _ in aucs)
        if median_auc > best_median_auc:
            best_median_auc = median_auc
            best_method = method

            # Best single run for this method
            best_auc, best_fname = max(aucs, key=lambda x: x[0])
            fpath = os.path.join(method_dir, best_fname)
            params: Dict[int, float] = {}
            with open(fpath, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fi = int(row["feature_index"])
                    params[fi] = float(row["param_opt"])
            best_params = params

    return best_method, best_params, best_auc


# ---------------------------------------------------------------------------
# stat_parameters loading: get feature stats needed to compute range
# ---------------------------------------------------------------------------

def load_stat_parameters(dataset_name: str, method: str) -> List[Dict]:
    """
    Load per-feature stats from stat_parameters/<method>_parameters/<dataset>.csv
    Returns list of row dicts, one per feature, sorted by feature_index.
    """
    method_folder = {
        "adjusted": "adjusted_parameters",
        "mad": "MAD_parameters",
        "zscore": "zscore_parameters",
    }[method]

    path = os.path.join(PARAMS_DIR, "stat_parameters", method_folder, f"{dataset_name}.csv")
    if not os.path.exists(path):
        return []

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    rows.sort(key=lambda r: int(r["feature_index"]))
    return rows


# ---------------------------------------------------------------------------
# Range computation per feature
# ---------------------------------------------------------------------------

def compute_range_for_feature(
    stat_row: Dict,
    param_opt: float,
    method: str,
    train_col: List[float],
) -> Tuple[float, float]:
    """
    Compute (range_l, range_u) for one feature.

    For discrete (minmax / fallback): use min_train, max_train directly.
    For continuous:
      - zscore:    mean ± param_opt * std
      - mad:       median ± param_opt * MAD
      - adjusted:  adjusted boxplot using medcouple, q1, q3, param_opt
                   (Brys et al. formula)
    """
    strategy = stat_row.get("range_strategy", "")

    # Discrete fallback — use minmax
    if strategy == "minmax" or param_opt == 0.0:
        lo = float(stat_row["min_train"])
        hi = float(stat_row["max_train"])
        return lo, hi

    if method == "zscore":
        mean = float(stat_row["mean"])
        std = float(stat_row["std"])
        if std == 0.0:
            return mean, mean
        return mean - param_opt * std, mean + param_opt * std

    if method == "mad":
        med = float(stat_row["median"])
        scaled_mad = float(stat_row["scaled_mad"])  # already MAD * scale_factor
        # scaled_mad in the CSV is already the MAD value (not yet multiplied by threshold)
        if scaled_mad == 0.0:
            return med, med
        return med - param_opt * scaled_mad, med + param_opt * scaled_mad

    if method == "adjusted":
        # Adjusted boxplot (Brys et al.):
        #   h = param_opt (the whisker factor, like 1.5 in standard boxplot)
        #   MC = medcouple
        #   lower = Q1 - h * exp(-4*MC) * IQR   if MC >= 0
        #         = Q1 - h * exp(-3*MC) * IQR   if MC < 0
        #   upper = Q3 + h * exp( 3*MC) * IQR   if MC >= 0
        #         = Q3 + h * exp( 4*MC) * IQR   if MC < 0
        q1_s = stat_row.get("q1", "")
        q3_s = stat_row.get("q3", "")
        mc_s = stat_row.get("medcouple", "")
        if not q1_s or not q3_s or not mc_s:
            # Fallback to minmax
            return float(stat_row["min_train"]), float(stat_row["max_train"])
        q1 = float(q1_s)
        q3 = float(q3_s)
        mc = float(mc_s)
        iqr = q3 - q1
        h = param_opt
        if mc >= 0:
            lo = q1 - h * math.exp(-4 * mc) * iqr
            hi = q3 + h * math.exp(3 * mc) * iqr
        else:
            lo = q1 - h * math.exp(-3 * mc) * iqr
            hi = q3 + h * math.exp(4 * mc) * iqr
        return lo, hi

    # Unknown strategy — fall back to minmax
    return float(stat_row["min_train"]), float(stat_row["max_train"])


def build_init_range(
    dataset_name: str,
    method: str,
    feature_params: Dict[int, float],
    train_data: List[List[float]],
) -> List[Tuple[float, float]]:
    """
    Build init_range list (one tuple per feature) using precomputed stat params
    and the optimal threshold per feature.
    """
    stat_rows = load_stat_parameters(dataset_name, method)
    n_features = len(train_data[0])

    init_range = []
    for fi in range(n_features):
        param_opt = feature_params.get(fi, 0.0)
        train_col = [row[fi] for row in train_data]

        if fi < len(stat_rows):
            stat_row = stat_rows[fi]
            lo, hi = compute_range_for_feature(stat_row, param_opt, method, train_col)
        else:
            # No stat row available — fall back to minmax of training data
            lo, hi = min(train_col), max(train_col)

        # Safety: ensure lo < hi (degenerate features)
        if lo >= hi:
            lo, hi = min(train_col), max(train_col)
        if lo >= hi:
            lo, hi = lo - 1.0, hi + 1.0

        init_range.append((lo, hi))

    return init_range


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_dataset(trva_path: str, teva_path: str):
    """
    Dataset structure:
      TRVA — contains only normal samples (label=0), split in {TR, VA, TE}
      TEVA — contains only anomaly samples (label=1), split in {VA, TE}

    Returns:
      train_data  — List[List[float]], label=0, split=TR from TRVA
      test_data   — List[List[float]], TE normals (TRVA) + TE anomalies (TEVA)
      test_labels — List[int], 0 for normals, 1 for anomalies
    """
    train_data = []
    test_data = []
    test_labels = []

    for row in load_csv(trva_path):
        label = int(row[-2])
        split = row[-1].strip()
        features = [float(x) for x in row[:-2]]
        if split == "TR" and label == 0:
            train_data.append(features)
        elif split == "TE" and label == 0:
            test_data.append(features)
            test_labels.append(0)

    for row in load_csv(teva_path):
        split = row[-1].strip()
        if split == "TE":
            test_data.append([float(x) for x in row[:-2]])
            test_labels.append(int(row[-2]))

    return train_data, test_data, test_labels


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_all(
    forest: List,
    test_data: List[List[float]],
    batch_size: int,
    h_func: Callable[[int], float],
) -> List[float]:
    """Compute anomaly score for every test point."""
    scores = []
    for x in test_data:
        leaves = Forest.evaluate(forest, x, novelty.decision)
        depths = [
            node["depth"] + h_func(len(node["data"]))
            for node in leaves
        ]
        score = novelty.anomaly_score(depths, batch_size, h_func=h_func)
        scores.append(score)
    return scores


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def roc_curve(labels: List[int], scores: List[float]) -> Tuple[List[float], List[float], float]:
    """Compute FPR, TPR lists and AUC (trapezoidal)."""
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos

    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], 0.5

    fprs, tprs = [0.0], [0.0]
    tp = fp = 0
    for score, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        fprs.append(fp / n_neg)
        tprs.append(tp / n_pos)

    # AUC via trapezoidal rule
    auc = sum(
        (fprs[i + 1] - fprs[i]) * (tprs[i + 1] + tprs[i]) / 2
        for i in range(len(fprs) - 1)
    )
    return fprs, tprs, auc


def confusion_at_threshold(
    labels: List[int], scores: List[float], threshold: float = 0.5
) -> Dict[str, int]:
    tp = fp = tn = fn = 0
    for label, score in zip(labels, scores):
        pred = 1 if score >= threshold else 0
        if pred == 1 and label == 1:
            tp += 1
        elif pred == 1 and label == 0:
            fp += 1
        elif pred == 0 and label == 0:
            tn += 1
        else:
            fn += 1
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0


def pr_auc(labels: List[int], scores: List[float]) -> float:
    """Average Precision (area under precision-recall curve), trapezoidal."""
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    n_pos = sum(labels)
    if n_pos == 0:
        return 0.0
    tp = 0
    fp = 0
    precisions = []
    recalls = []
    for score, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        precisions.append(safe_div(tp, tp + fp))
        recalls.append(safe_div(tp, n_pos))
    # Prepend (recall=0, precision=1) sentinel
    precisions = [1.0] + precisions
    recalls = [0.0] + recalls
    return sum(
        (recalls[i + 1] - recalls[i]) * (precisions[i + 1] + precisions[i]) / 2
        for i in range(len(recalls) - 1)
    )


def f1_at_optimal_threshold(labels: List[int], scores: List[float]) -> Tuple[float, float]:
    """F1 maximised over all possible thresholds. Returns (best_f1, best_threshold)."""
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.5
    tp = fp = 0
    best_f1 = 0.0
    best_thr = paired[0][0]
    for score, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        fn = n_pos - tp
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = score
    return best_f1, best_thr


def metrics_from_confusion(cm: Dict[str, int]) -> Dict[str, float]:
    tp, fp, tn, fn = cm["TP"], cm["FP"], cm["TN"], cm["FN"]
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    accuracy = safe_div(tp + tn, tp + fp + tn + fn)
    fpr = safe_div(fp, fp + tn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "fpr_at_05": fpr,
        "tpr_at_05": recall,
    }


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank test (two-sided, no scipy)
# Tests H0: median(d) = 0 where d = scores_a - scores_b
# Returns W statistic and approximate z-score p-value
# ---------------------------------------------------------------------------

def wilcoxon_signed_rank(a: List[float], b: List[float]) -> Tuple[float, float]:
    diffs = [x - y for x, y in zip(a, b) if x != y]
    if not diffs:
        return 0.0, 1.0
    abs_diffs = [abs(d) for d in diffs]
    sorted_abs = sorted(enumerate(abs_diffs), key=lambda x: x[1])

    # Assign ranks (average for ties)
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
    # For extreme z (> ~8) the normal CDF approximation saturates to 0.
    # Use the log-space survival function approximation instead:
    #   log(2 * P(Z > z)) ≈ log(2) - 0.5*z^2 - 0.5*log(2π) - log(z)  for large z
    if z_abs > 8.0:
        log_p = math.log(2) - 0.5 * z_abs ** 2 - 0.5 * math.log(2 * math.pi) - math.log(z_abs)
        p = math.exp(log_p)
    else:
        p = 2.0 * (1.0 - _normal_cdf(z_abs))
    # Clamp to [0, 1] against floating-point noise
    p = max(0.0, min(1.0, p))
    return w_stat, p


def _normal_cdf(z: float) -> float:
    """Abramowitz & Stegun approximation of standard normal CDF."""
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
# Depth statistics
# ---------------------------------------------------------------------------

def depth_stats(
    forest: List,
    data: List[List[float]],
    label: int,
    h_func: Callable[[int], float],
    batch_size: int,
) -> Dict[str, float]:
    """Average adjusted depth for all points with given label."""
    all_depths = []
    for x in data:
        leaves = Forest.evaluate(forest, x, novelty.decision)
        depths = [node["depth"] + h_func(len(node["data"])) for node in leaves]
        all_depths.append(sum(depths) / len(depths))
    return {
        "mean": statistics.mean(all_depths) if all_depths else 0.0,
        "median": statistics.median(all_depths) if all_depths else 0.0,
        "stdev": statistics.stdev(all_depths) if len(all_depths) > 1 else 0.0,
        "depths": all_depths,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_roc(
    fprs_h: List[float], tprs_h: List[float], auc_h: float,
    fprs_o: List[float], tprs_o: List[float], auc_o: float,
    dataset_name: str,
    out_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fprs_h, tprs_h, label=f"$c'(n)$  AUC={auc_h:.4f}", color="steelblue", lw=2)
    ax.plot(fprs_o, tprs_o, label=f"$c(n)$  AUC={auc_o:.4f}", color="tomato", lw=2, linestyle="--")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_score_distributions(
    scores_h: List[float], scores_o: List[float],
    labels: List[int],
    dataset_name: str,
    out_path: str,
) -> None:
    """Score histogram split by normal/anomaly, hacko vs old_hacko."""
    norm_h = [s for s, l in zip(scores_h, labels) if l == 0]
    anom_h = [s for s, l in zip(scores_h, labels) if l == 1]
    norm_o = [s for s, l in zip(scores_o, labels) if l == 0]
    anom_o = [s for s, l in zip(scores_o, labels) if l == 1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    bins = np.linspace(0, 1, 40)

    for ax, norm, anom, title in [
        (axes[0], norm_h, anom_h, "hacko"),
        (axes[1], norm_o, anom_o, "old_hacko"),
    ]:
        ax.hist(norm, bins=bins, alpha=0.6, label="normal (0)", color="steelblue", density=True)
        ax.hist(anom, bins=bins, alpha=0.6, label="anomaly (1)", color="tomato", density=True)
        ax.axvline(0.5, color="black", lw=1, linestyle="--", alpha=0.6)
        ax.set_xlabel("anomaly score")
        ax.set_ylabel("density")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_depth_comparison(
    depths_normal_h: List[float], depths_anom_h: List[float],
    depths_normal_o: List[float], depths_anom_o: List[float],
    dataset_name: str,
    out_path: str,
) -> None:
    """Box plots of avg adjusted depths per point for normal vs anomaly x hacko vs old_hacko."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

    for ax, dn, da, title in [
        (axes[0], depths_normal_h, depths_anom_h, "hacko"),
        (axes[1], depths_normal_o, depths_anom_o, "old_hacko"),
    ]:
        data_to_plot = [dn, da]
        bp = ax.boxplot(data_to_plot, patch_artist=True, notch=False,
                        labels=["normal", "anomaly"])
        bp["boxes"][0].set_facecolor("steelblue")
        bp["boxes"][0].set_alpha(0.7)
        if len(bp["boxes"]) > 1:
            bp["boxes"][1].set_facecolor("tomato")
            bp["boxes"][1].set_alpha(0.7)
        ax.set_ylabel("avg adjusted depth per point")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_depth_separation(
    depths_normal_h: List[float], depths_anom_h: List[float],
    depths_normal_o: List[float], depths_anom_o: List[float],
    dataset_name: str,
    out_path: str,
) -> None:
    """
    Single comparison plot: mean depth of normal vs anomaly for both h_funcs.
    Shows whether new hacko shifts depths closer to the theoretical expectation
    (anomalies shallower, normals deeper).
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    categories = ["normal", "anomaly"]
    mean_h = [
        statistics.mean(depths_normal_h) if depths_normal_h else 0,
        statistics.mean(depths_anom_h) if depths_anom_h else 0,
    ]
    mean_o = [
        statistics.mean(depths_normal_o) if depths_normal_o else 0,
        statistics.mean(depths_anom_o) if depths_anom_o else 0,
    ]

    x = np.arange(len(categories))
    width = 0.35
    bars_h = ax.bar(x - width / 2, mean_h, width, label="$c'(n)$", color="steelblue", alpha=0.8)
    bars_o = ax.bar(x + width / 2, mean_o, width, label="$c(n)$", color="tomato", alpha=0.8)

    ax.set_ylabel("mean avg adjusted depth")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()

    for bar in list(bars_h) + list(bars_o):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}",
                ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def write_report(
    path: str,
    dataset_name: str,
    method: str,
    best_auc_params: float,
    n_train: int,
    n_test: int,
    n_anomalies: int,
    auc_h: float,
    auc_o: float,
    cm_h: Dict,
    cm_o: Dict,
    met_h: Dict,
    met_o: Dict,
    w_stat: float,
    p_value: float,
    mean_depth_normal_h: float,
    mean_depth_anom_h: float,
    mean_depth_normal_o: float,
    mean_depth_anom_o: float,
) -> None:
    anomaly_rate = n_anomalies / n_test if n_test > 0 else 0.0
    sep_h = mean_depth_normal_h - mean_depth_anom_h
    sep_o = mean_depth_normal_o - mean_depth_anom_o

    lines = []
    lines.append(f"# Evaluation report: {dataset_name}")
    lines.append("")
    lines.append("## Dataset overview")
    lines.append(f"  Training samples (normal only, TR split): {n_train}")
    lines.append(f"  Test samples (TE split):                  {n_test}")
    lines.append(f"  Anomalies in test set:                    {n_anomalies} ({anomaly_rate:.1%})")
    lines.append(f"  Best init_range method:                   {method}  (AUC from grid search: {best_auc_params:.6f})")
    lines.append("")
    lines.append("## Model parameters")
    lines.append(f"  Trees:      {N_TREES}")
    lines.append(f"  Max depth:  {MAX_DEPTH}")
    lines.append(f"  Batch size: {BATCH_SIZE}")
    lines.append(f"  Seed:       {SEED}")
    lines.append("")
    lines.append("## AUC comparison")
    lines.append(f"  hacko:     {auc_h:.6f}")
    lines.append(f"  old_hacko: {auc_o:.6f}")
    diff_auc = auc_h - auc_o
    lines.append(f"  difference (hacko - old_hacko): {diff_auc:+.6f}")
    if abs(diff_auc) < 0.001:
        lines.append("  Interpretation: AUC values are essentially identical — consistent with")
        lines.append("  the expectation that ROC is threshold-invariant; the score ordering")
        lines.append("  is nearly the same, only the absolute scale differs.")
    elif diff_auc > 0:
        lines.append("  Interpretation: hacko achieves higher AUC, suggesting its depth")
        lines.append("  normalization produces a better score ranking on this dataset.")
    else:
        lines.append("  Interpretation: old_hacko achieves higher AUC on this dataset.")
    lines.append("")
    lines.append("  Note: ROC/AUC is threshold-agnostic. The more meaningful comparison")
    lines.append("  is depth separation (see below) — whether the normalizer maps depths")
    lines.append("  to scores that better reflect true anomalousness.")
    lines.append("")
    lines.append("## Confusion matrix at threshold = 0.5")
    lines.append(f"  {'':20s} {'hacko':>10s}  {'old_hacko':>10s}")
    for key in ["TP", "FP", "TN", "FN"]:
        lines.append(f"  {key:20s} {cm_h[key]:>10d}  {cm_o[key]:>10d}")
    lines.append("")
    lines.append("## Classification metrics at threshold = 0.5")
    lines.append(f"  {'Metric':20s} {'hacko':>10s}  {'old_hacko':>10s}")
    for key in ["precision", "recall", "f1", "accuracy", "fpr_at_05", "tpr_at_05"]:
        lines.append(f"  {key:20s} {met_h[key]:>10.4f}  {met_o[key]:>10.4f}")
    lines.append("")
    lines.append("## Depth analysis")
    lines.append("  Average adjusted depth per test point, grouped by true label:")
    lines.append(f"  {'':20s} {'hacko':>10s}  {'old_hacko':>10s}")
    lines.append(f"  {'normal (label=0)':20s} {mean_depth_normal_h:>10.4f}  {mean_depth_normal_o:>10.4f}")
    lines.append(f"  {'anomaly (label=1)':20s} {mean_depth_anom_h:>10.4f}  {mean_depth_anom_o:>10.4f}")
    lines.append(f"  {'separation (N-A)':20s} {sep_h:>10.4f}  {sep_o:>10.4f}")
    lines.append("")
    lines.append("  Interpretation:")
    lines.append("  A larger separation means the normalizer better distinguishes")
    lines.append("  normals (deeper) from anomalies (shallower) in score space.")
    if sep_h > sep_o:
        lines.append(f"  hacko has greater depth separation ({sep_h:.4f} vs {sep_o:.4f}),")
        lines.append("  meaning its h(n) maps the raw depths to a scale that aligns")
        lines.append("  more realistically with the expected BST path length.")
    elif sep_o > sep_h:
        lines.append(f"  old_hacko has greater depth separation ({sep_o:.4f} vs {sep_h:.4f}).")
    else:
        lines.append("  Depth separation is identical for both normalizers.")
    lines.append("")
    lines.append("## Statistical test: Wilcoxon signed-rank on per-point scores")
    lines.append("  H0: median(score_hacko - score_old_hacko) = 0  (two-sided)")
    p_str = f"{p_value:.2e}" if p_value < 0.001 else f"{p_value:.6f}"
    lines.append(f"  W statistic: {w_stat:.4f}")
    lines.append(f"  p-value:     {p_str}")
    if p_value < 0.05:
        lines.append("  Result: SIGNIFICANT (p < 0.05) — the two scoring functions produce")
        lines.append("  systematically different score distributions on this dataset.")
    else:
        lines.append("  Result: NOT significant (p >= 0.05) — no systematic difference")
        lines.append("  in score distributions detected.")
    lines.append("")
    lines.append("## Files in this directory")
    lines.append("  report.txt          — this file")
    lines.append("  roc_curve.pdf       — ROC curves: hacko (blue) vs old_hacko (red dashed)")
    lines.append("  score_distributions.pdf — score histograms by class")
    lines.append("  depth_boxplots.pdf  — boxplots of avg adjusted depth per point")
    lines.append("  depth_separation.pdf — bar chart: mean depth normal vs anomaly")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_cesky(
    path: str,
    dataset_name: str,
    method: str,
    best_auc_params: float,
    n_train: int,
    n_test: int,
    n_anomalies: int,
    auc_h: float,
    auc_o: float,
    met_h: Dict,
    met_o: Dict,
    w_stat: float,
    p_value: float,
    mean_depth_normal_h: float,
    mean_depth_anom_h: float,
    mean_depth_normal_o: float,
    mean_depth_anom_o: float,
) -> None:
    anomaly_rate = n_anomalies / n_test if n_test > 0 else 0.0
    sep_h = mean_depth_normal_h - mean_depth_anom_h
    sep_o = mean_depth_normal_o - mean_depth_anom_o
    diff_auc = auc_h - auc_o
    diff_sep = sep_h - sep_o
    p_str = f"{p_value:.2e}" if p_value < 0.001 else f"{p_value:.4f}"

    # --- kdo vyhrava celkove ---
    hacko_body = 0
    old_body = 0
    if diff_auc > 0.001:
        hacko_body += 1
    elif diff_auc < -0.001:
        old_body += 1
    if diff_sep > 0.01:
        hacko_body += 1
    elif diff_sep < -0.01:
        old_body += 1

    if hacko_body > old_body:
        vitez = "hacko"
        vitez_veta = "Celkově vítězí hacko."
    elif old_body > hacko_body:
        vitez = "old_hacko"
        vitez_veta = "Celkově vítězí old_hacko."
    else:
        vitez = "remíza"
        vitez_veta = "Výsledek je vyrovnaný, jasný vítěz neexistuje."

    # --- AUC interpretace ---
    if abs(diff_auc) < 0.001:
        auc_text = (
            f"AUC obou metod je prakticky stejné ({auc_h:.4f} vs {auc_o:.4f}). "
            "To je očekávané — ROC křivka je invariantní vůči posunu prahu, "
            "takže samotné AUC nám neřekne, která normalizace je lepší. "
            "Obě metody řadí testovací body do stejného pořadí."
        )
    elif diff_auc > 0:
        auc_text = (
            f"AUC je mírně lepší u hacko ({auc_h:.4f} vs {auc_o:.4f}, rozdíl {diff_auc:+.4f}). "
            "To znamená, že hacko řadí anomálie výše v žebříčku skóre o něco spolehlivěji. "
            "Rozdíl je ale malý — hlavní přínos hacko je vidět v hloubkách, ne v AUC."
        )
    else:
        auc_text = (
            f"AUC je mírně lepší u old_hacko ({auc_o:.4f} vs {auc_h:.4f}, rozdíl {diff_auc:+.4f}). "
            "I tak platí, že AUC samo o sobě není nejlepší metrika pro porovnání "
            "normalizačních funkcí — klíčové jsou hloubky."
        )

    # --- hloubky interpretace ---
    if diff_sep > 0.01:
        sep_text = (
            f"Hloubková separace (průměrná hloubka normálního bodu minus průměrná hloubka anomálie) "
            f"je větší u hacko ({sep_h:.3f} vs {sep_o:.3f}, rozdíl {diff_sep:+.3f}). "
            "To je klíčový výsledek: hacko produkuje hloubky, které lépe odpovídají teorii — "
            "normální body padají hlouběji do stromu a anomálie zůstávají blíže ke kořeni. "
            "Jinými slovy, h(n) = log₂(n) + 1.333 lépe odhaduje očekávanou délku cesty v BST "
            "než Preissova aproximace přes přirozený logaritmus."
        )
    elif diff_sep < -0.01:
        sep_text = (
            f"Hloubková separace je větší u old_hacko ({sep_o:.3f} vs {sep_h:.3f}, rozdíl {diff_sep:+.3f}). "
            "Na tomto datasetu Preissova aproximace přes přirozený logaritmus vede k větší "
            "vzdálenosti průměrných hloubek mezi normálními body a anomáliemi. "
            "Může to souviset se specifickým rozložením dat nebo dimenzionalitou prostoru."
        )
    else:
        sep_text = (
            f"Hloubková separace je u obou metod téměř stejná "
            f"({sep_h:.3f} vs {sep_o:.3f}). "
            "Na tomto datasetu nemá volba normalizační funkce praktický vliv "
            "na to, jak dobře strom rozlišuje normální body od anomálií v prostoru hloubek."
        )

    # --- Wilcoxon ---
    if p_value < 0.05:
        wilcoxon_text = (
            f"Wilcoxonův test (p = {p_str}) říká, že rozdíl ve skóre je statisticky významný — "
            "obě metody systematicky přiřazují testovacím bodům jiná skóre. "
            "Nejde tedy o náhodu. Konkrétně hacko dává nižší absolutní skóre (skóre = 2^(−hloubka/h(n))), "
            "protože h(n) v log₂ bázi je větší než c(n) v přirozené bázi pro stejné n."
        )
    else:
        wilcoxon_text = (
            f"Wilcoxonův test (p = {p_str}) neukazuje statisticky významný rozdíl ve skóre. "
            "Na tomto datasetu obě metody přiřazují bodům prakticky stejné hodnoty."
        )

    # --- sestaveni textu ---
    lines = []
    lines.append(f"Dataset: {dataset_name}")
    lines.append(f"Trénovací sada: {n_train} normálních vzorků (split TR)")
    lines.append(f"Testovací sada: {n_test} bodů, z toho {n_anomalies} anomálií ({anomaly_rate:.1%})")
    lines.append(f"Použitá metoda init_range: {method} (nejlepší AUC z grid search: {best_auc_params:.4f})")
    lines.append("")
    lines.append("=== AUC ===")
    lines.append(auc_text)
    lines.append("")
    lines.append("=== Hloubky ===")
    lines.append(sep_text)
    lines.append(
        f"  hacko:     normální={mean_depth_normal_h:.3f}, anomálie={mean_depth_anom_h:.3f}, separace={sep_h:.3f}"
    )
    lines.append(
        f"  old_hacko: normální={mean_depth_normal_o:.3f}, anomálie={mean_depth_anom_o:.3f}, separace={sep_o:.3f}"
    )
    lines.append("")
    lines.append("=== Statistický test ===")
    lines.append(wilcoxon_text)
    lines.append("")
    lines.append("=== Závěr ===")
    lines.append(vitez_veta)

    # Konkrétní doporučení
    if vitez == "hacko":
        lines.append(
            "Pro tento dataset doporučuji používat hacko (h(n) = log₂(n) + 1.333). "
            "Produkuje realističtější hloubky a lepší separaci tříd v prostoru skóre."
        )
    elif vitez == "old_hacko":
        lines.append(
            "Pro tento dataset doporučuji používat old_hacko (Preissova aproximace c(n)). "
            "Na tomto konkrétním datasetu funguje lépe."
        )
    else:
        lines.append(
            "Obě normalizační funkce jsou na tomto datasetu prakticky ekvivalentní. "
            "Volba mezi nimi nemá měřitelný vliv na výsledky."
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main per-dataset runner
# ---------------------------------------------------------------------------

def run_dataset(dataset_name: str) -> Optional[Dict]:
    print(f"  [{dataset_name}] loading params...")

    method, feature_params, best_auc_params = best_method_and_params(dataset_name)
    if method is None:
        print(f"  [{dataset_name}] SKIP — no params found")
        return None

    trva_path = os.path.join(DATA_TRVA, f"{dataset_name}_TRVA.csv")
    teva_path = os.path.join(DATA_TEVA, f"{dataset_name}_TEVA.csv")
    if not os.path.exists(trva_path) or not os.path.exists(teva_path):
        print(f"  [{dataset_name}] SKIP — data files missing")
        return None

    print(f"  [{dataset_name}] loading data (method={method}, best_auc_params={best_auc_params:.4f})...")
    train_data, test_data, test_labels = load_dataset(trva_path, teva_path)

    if not train_data:
        print(f"  [{dataset_name}] SKIP — no training data")
        return None
    if not test_data:
        print(f"  [{dataset_name}] SKIP — no test data")
        return None

    n_anomalies = sum(test_labels)
    print(f"  [{dataset_name}] train={len(train_data)}, test={len(test_data)}, anomalies={n_anomalies}")

    # Build init_range from precomputed params
    init_range = build_init_range(dataset_name, method, feature_params, train_data)

    # Effective batch size
    batch_size = min(BATCH_SIZE, len(train_data))

    print(f"  [{dataset_name}] training forest (seed={SEED})...")
    random.seed(SEED)
    forest = Forest.init(
        N_TREES,
        {"data": train_data, "ranges": init_range, "batch_size": batch_size},
        novelty.make_split(MAX_DEPTH),
        novelty.batch,
    )

    print(f"  [{dataset_name}] scoring with hacko...")
    scores_h = score_all(forest, test_data, batch_size, hacko_h)

    print(f"  [{dataset_name}] scoring with old_hacko...")
    scores_o = score_all(forest, test_data, batch_size, old_hacko_h)

    # Metrics
    fprs_h, tprs_h, auc_h = roc_curve(test_labels, scores_h)
    fprs_o, tprs_o, auc_o = roc_curve(test_labels, scores_o)
    prauc_h = pr_auc(test_labels, scores_h)
    prauc_o = pr_auc(test_labels, scores_o)
    f1opt_h, thr_h = f1_at_optimal_threshold(test_labels, scores_h)
    f1opt_o, thr_o = f1_at_optimal_threshold(test_labels, scores_o)
    cm_h = confusion_at_threshold(test_labels, scores_h)
    cm_o = confusion_at_threshold(test_labels, scores_o)
    met_h = metrics_from_confusion(cm_h)
    met_o = metrics_from_confusion(cm_o)
    w_stat, p_value = wilcoxon_signed_rank(scores_h, scores_o)

    # Depth stats — separate normals and anomalies in test set
    test_normal = [x for x, l in zip(test_data, test_labels) if l == 0]
    test_anom = [x for x, l in zip(test_data, test_labels) if l == 1]

    ds_normal_h = depth_stats(forest, test_normal, 0, hacko_h, batch_size)
    ds_anom_h = depth_stats(forest, test_anom, 1, hacko_h, batch_size)
    ds_normal_o = depth_stats(forest, test_normal, 0, old_hacko_h, batch_size)
    ds_anom_o = depth_stats(forest, test_anom, 1, old_hacko_h, batch_size)

    # Output directory
    out_dir = os.path.join(RESULTS_DIR, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"  [{dataset_name}] saving plots and report...")

    plot_roc(fprs_h, tprs_h, auc_h, fprs_o, tprs_o, auc_o,
             dataset_name, os.path.join(out_dir, "roc_curve.pdf"))

    plot_score_distributions(scores_h, scores_o, test_labels,
                             dataset_name, os.path.join(out_dir, "score_distributions.pdf"))

    plot_depth_comparison(
        ds_normal_h["depths"], ds_anom_h["depths"],
        ds_normal_o["depths"], ds_anom_o["depths"],
        dataset_name, os.path.join(out_dir, "depth_boxplots.pdf"))

    plot_depth_separation(
        ds_normal_h["depths"], ds_anom_h["depths"],
        ds_normal_o["depths"], ds_anom_o["depths"],
        dataset_name, os.path.join(out_dir, "depth_separation.pdf"))

    write_report(
        os.path.join(out_dir, "report.txt"),
        dataset_name, method, best_auc_params,
        len(train_data), len(test_data), n_anomalies,
        auc_h, auc_o, cm_h, cm_o, met_h, met_o,
        w_stat, p_value,
        ds_normal_h["mean"], ds_anom_h["mean"],
        ds_normal_o["mean"], ds_anom_o["mean"],
    )

    write_cesky(
        os.path.join(out_dir, "cesky.txt"),
        dataset_name, method, best_auc_params,
        len(train_data), len(test_data), n_anomalies,
        auc_h, auc_o, met_h, met_o,
        w_stat, p_value,
        ds_normal_h["mean"], ds_anom_h["mean"],
        ds_normal_o["mean"], ds_anom_o["mean"],
    )

    result = {
        "dataset": dataset_name,
        "method": method,
        "best_auc_params": best_auc_params,
        "auc_hacko": auc_h,
        "auc_old_hacko": auc_o,
        "auc_diff": auc_h - auc_o,
        "prauc_hacko": prauc_h,
        "prauc_old_hacko": prauc_o,
        "prauc_diff": prauc_h - prauc_o,
        "f1opt_hacko": f1opt_h,
        "f1opt_old_hacko": f1opt_o,
        "f1opt_diff": f1opt_h - f1opt_o,
        "f1_hacko": met_h["f1"],
        "f1_old_hacko": met_o["f1"],
        "depth_sep_hacko": ds_normal_h["mean"] - ds_anom_h["mean"],
        "depth_sep_old_hacko": ds_normal_o["mean"] - ds_anom_o["mean"],
        "wilcoxon_p": p_value,
        "n_train": len(train_data),
        "n_test": len(test_data),
        "n_anomalies": n_anomalies,
    }
    print(f"  [{dataset_name}] done — ROC-AUC c'={auc_h:.4f} c={auc_o:.4f} | "
          f"PR-AUC c'={prauc_h:.4f} c={prauc_o:.4f} | "
          f"F1-opt c'={f1opt_h:.4f} c={f1opt_o:.4f}")
    return result


# ---------------------------------------------------------------------------
# Summary across all datasets
# ---------------------------------------------------------------------------

def write_summary(results: List[Dict]) -> None:
    out_path = os.path.join(RESULTS_DIR, "summary.csv")
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSummary CSV saved: {out_path}")


def write_summary_report(results: List[Dict]) -> None:
    if not results:
        return

    auc_diffs = [r["auc_diff"] for r in results]
    sep_diffs = [r["depth_sep_hacko"] - r["depth_sep_old_hacko"] for r in results]
    sig = [r for r in results if r["wilcoxon_p"] < 0.05]
    hacko_wins_auc = sum(1 for d in auc_diffs if d > 0.001)
    old_wins_auc = sum(1 for d in auc_diffs if d < -0.001)
    ties_auc = len(results) - hacko_wins_auc - old_wins_auc
    hacko_wins_sep = sum(1 for d in sep_diffs if d > 0.01)
    old_wins_sep = sum(1 for d in sep_diffs if d < -0.01)

    lines = []
    lines.append("# Summary report: hacko vs old_hacko across all datasets")
    lines.append(f"  Total datasets evaluated: {len(results)}")
    lines.append("")
    lines.append("## AUC comparison (threshold-agnostic score ranking)")
    lines.append(f"  hacko wins     (diff > 0.001): {hacko_wins_auc}")
    lines.append(f"  old_hacko wins (diff < -0.001): {old_wins_auc}")
    lines.append(f"  ties           (|diff| <= 0.001): {ties_auc}")
    lines.append(f"  mean AUC diff (hacko - old_hacko): {statistics.mean(auc_diffs):+.6f}")
    lines.append(f"  median AUC diff:                   {statistics.median(auc_diffs):+.6f}")
    lines.append("")
    lines.append("  Caution: AUC measures score ranking, not absolute score calibration.")
    lines.append("  Similar AUC does not mean the scores are equivalent — it means the")
    lines.append("  ordering of test points by anomaly score is similar. The key insight")
    lines.append("  is in depth separation below.")
    lines.append("")
    lines.append("## Depth separation comparison")
    lines.append("  (separation = mean_depth_normal - mean_depth_anomaly)")
    lines.append("  Greater separation -> normalizer better reflects reality.")
    lines.append(f"  hacko better     (diff > 0.01): {hacko_wins_sep}")
    lines.append(f"  old_hacko better (diff < -0.01): {old_wins_sep}")
    lines.append(f"  mean depth sep hacko:     {statistics.mean(r['depth_sep_hacko'] for r in results):+.4f}")
    lines.append(f"  mean depth sep old_hacko: {statistics.mean(r['depth_sep_old_hacko'] for r in results):+.4f}")
    lines.append("")
    lines.append("## Wilcoxon signed-rank test (per-dataset, alpha=0.05)")
    lines.append(f"  Datasets with significant score difference: {len(sig)} / {len(results)}")
    if sig:
        lines.append("  Significant datasets:")
        for r in sorted(sig, key=lambda x: x["wilcoxon_p"]):
            lines.append(f"    {r['dataset']:30s}  p={r['wilcoxon_p']:.4f}  auc_diff={r['auc_diff']:+.4f}")
    lines.append("")
    lines.append("## Per-dataset AUC table")
    lines.append(f"  {'Dataset':30s} {'Method':10s} {'AUC hacko':>10s} {'AUC old_hacko':>13s} {'Diff':>8s} {'Sep H':>7s} {'Sep O':>7s} {'p':>8s}")
    lines.append("  " + "-" * 100)
    for r in sorted(results, key=lambda x: x["dataset"]):
        lines.append(
            f"  {r['dataset']:30s} {r['method']:10s} "
            f"{r['auc_hacko']:>10.4f} {r['auc_old_hacko']:>13.4f} "
            f"{r['auc_diff']:>+8.4f} "
            f"{r['depth_sep_hacko']:>7.3f} {r['depth_sep_old_hacko']:>7.3f} "
            f"{r['wilcoxon_p']:>8.2e}"
        )

    out_path = os.path.join(RESULTS_DIR, "summary_report.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Summary report saved: {out_path}")

    # Print to stdout as well
    print("\n" + "\n".join(lines[:30]))


def plot_summary(results: List[Dict]) -> None:
    """Overview plot: AUC diff and depth separation diff across all datasets."""
    if not results:
        return

    results_sorted = sorted(results, key=lambda r: r["auc_diff"])
    names = [r["dataset"].replace("_", " ") for r in results_sorted]
    auc_diffs = [r["auc_diff"] for r in results_sorted]
    sep_diffs = [r["depth_sep_hacko"] - r["depth_sep_old_hacko"] for r in results_sorted]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    colors_auc = ["steelblue" if d >= 0 else "tomato" for d in auc_diffs]
    axes[0].barh(names, auc_diffs, color=colors_auc, alpha=0.8)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_xlabel("AUC($c'(n)$) - AUC($c(n)$)")
    axes[0].tick_params(axis="y", labelsize=7)

    colors_sep = ["steelblue" if d >= 0 else "tomato" for d in sep_diffs]
    axes[1].barh(names, sep_diffs, color=colors_sep, alpha=0.8)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_xlabel("depth sep($c'(n)$) - depth sep($c(n)$)")
    axes[1].tick_params(axis="y", labelsize=7)

    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "summary_overview.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Summary overview plot saved: {out_path}")


def plot_detection_summary(results: List[Dict]) -> None:
    """Overview plot: PR-AUC diff and F1@optimal diff across all datasets."""
    if not results:
        return

    results_sorted = sorted(results, key=lambda r: float(r["prauc_diff"]))
    names = [r["dataset"].replace("_", " ") for r in results_sorted]
    prauc_diffs = [float(r["prauc_diff"]) for r in results_sorted]
    f1opt_diffs = [float(r["f1opt_diff"]) for r in results_sorted]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    colors_pr = ["steelblue" if d >= 0 else "tomato" for d in prauc_diffs]
    axes[0].barh(names, prauc_diffs, color=colors_pr, alpha=0.8)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_xlabel("PR-AUC($c'(n)$) - PR-AUC($c(n)$)")
    axes[0].tick_params(axis="y", labelsize=7)

    colors_f1 = ["steelblue" if d >= 0 else "tomato" for d in f1opt_diffs]
    axes[1].barh(names, f1opt_diffs, color=colors_f1, alpha=0.8)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_xlabel("F1-optimal($c'(n)$) - F1-optimal($c(n)$)")
    axes[1].tick_params(axis="y", labelsize=7)

    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "summary_detection.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Detection summary plot saved: {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Collect all dataset names from TRVA
    all_datasets = sorted(
        f.replace("_TRVA.csv", "")
        for f in os.listdir(DATA_TRVA)
        if f.endswith("_TRVA.csv")
    )
    datasets = [d for d in all_datasets if d not in SKIP_DATASETS]
    print(f"Running evaluation on {len(datasets)} datasets (skipping {SKIP_DATASETS})\n")

    results = []
    for i, ds in enumerate(datasets, 1):
        print(f"[{i}/{len(datasets)}] {ds}")
        result = run_dataset(ds)
        if result is not None:
            results.append(result)

    print(f"\nFinished. {len(results)}/{len(datasets)} datasets completed.")
    write_summary(results)
    write_summary_report(results)
    plot_summary(results)
    plot_detection_summary(results)


if __name__ == "__main__":
    main()
