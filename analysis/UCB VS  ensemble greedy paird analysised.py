
# -*- coding: utf-8 -*-
"""

-------
The reviewer specifically requested paired differences across repeats:

    Delta = Ensemble_UCB - Ensemble_greedy

Because the two strategies use exactly the same ensemble predictive model,
the only difference is the uncertainty term:

    Greedy acquisition = mu
    UCB acquisition    = mu + beta * sigma

Therefore this comparison isolates the contribution of the UCB uncertainty term.

Input
-----
benchmark_final_summary.csv

Expected columns:
    task
    strategy
    repeat
    selected_only_hit_rate_top10
    mean_score_newly_selected
    best_score
    hypervolume

Outputs
-------
1. ucb_vs_greedy_paired_differences.csv
2. ucb_vs_greedy_summary_by_task.csv
3. ucb_vs_greedy_overall_summary.csv
4. ucb_vs_greedy_wilcoxon_tests.csv
5. Fig_UCB_vs_greedy_paired_hit_rate.png
6. Fig_UCB_vs_greedy_delta_hit_rate.png
7. Fig_UCB_vs_greedy_all_metrics.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon


# ============================================================
# USER SETTINGS
# ============================================================

INPUT_FILE = "./ensemble_fpnn_catboost_reviewer_results/data/benchmark_final_summary.csv"

OUTPUT_DIR = Path("./ucb_vs_greedy_reviewer_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGY_UCB = "Ensemble_UCB"
STRATEGY_GREEDY = "Ensemble_greedy"

METRICS = [
    "selected_only_hit_rate_top10",
    "mean_score_newly_selected",
    "best_score",
    "hypervolume",
]

# Bootstrap settings
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 2026

# Plot settings
DPI = 600

TASK_ORDER = ["Blue", "Green", "Yellow", "Orange"]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def bootstrap_mean_ci(
    values,
    n_bootstrap=10000,
    confidence=0.95,
    seed=2026,
):
    """
    Bootstrap confidence interval for the mean paired difference.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        sample = rng.choice(values, size=len(values), replace=True)
        boot_means[i] = np.mean(sample)

    alpha = 1.0 - confidence

    lower = np.quantile(boot_means, alpha / 2)
    upper = np.quantile(boot_means, 1 - alpha / 2)

    return float(np.mean(values)), float(lower), float(upper)


def paired_wilcoxon(values):
    """
    Two-sided Wilcoxon signed-rank test against zero.

    Note:
    If all paired differences are zero, p = 1.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    if np.allclose(values, 0):
        return 1.0

    try:
        result = wilcoxon(
            values,
            alternative="two-sided",
            zero_method="wilcox",
        )
        return float(result.pvalue)

    except ValueError:
        return 1.0


def summarize_differences(values):
    """
    Summary statistics for paired UCB - Greedy differences.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "n_pairs": 0,
            "mean_difference": np.nan,
            "median_difference": np.nan,
            "std_difference": np.nan,
            "min_difference": np.nan,
            "max_difference": np.nan,
            "n_ucb_better": 0,
            "n_tie": 0,
            "n_ucb_worse": 0,
            "fraction_ucb_better": np.nan,
            "fraction_tie": np.nan,
            "fraction_ucb_worse": np.nan,
        }

    eps = 1e-12

    better = np.sum(values > eps)
    tie = np.sum(np.abs(values) <= eps)
    worse = np.sum(values < -eps)

    return {
        "n_pairs": len(values),
        "mean_difference": np.mean(values),
        "median_difference": np.median(values),
        "std_difference": (
            np.std(values, ddof=1)
            if len(values) > 1
            else np.nan
        ),
        "min_difference": np.min(values),
        "max_difference": np.max(values),
        "n_ucb_better": int(better),
        "n_tie": int(tie),
        "n_ucb_worse": int(worse),
        "fraction_ucb_better": better / len(values),
        "fraction_tie": tie / len(values),
        "fraction_ucb_worse": worse / len(values),
    }


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "task",
    "strategy",
    "repeat",
] + METRICS

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


# Keep only the two strategies requested by the reviewer
pair_df = df[
    df["strategy"].isin(
        [STRATEGY_UCB, STRATEGY_GREEDY]
    )
].copy()


# ============================================================
# BUILD STRICTLY PAIRED TABLE
# ============================================================

paired = pair_df.pivot_table(
    index=["task", "repeat"],
    columns="strategy",
    values=METRICS,
    aggfunc="first",
)

paired.columns = [
    f"{metric}__{strategy}"
    for metric, strategy in paired.columns
]

paired = paired.reset_index()


# Verify both strategies exist for every task-repeat pair
for metric in METRICS:

    ucb_col = f"{metric}__{STRATEGY_UCB}"
    greedy_col = f"{metric}__{STRATEGY_GREEDY}"

    if ucb_col not in paired.columns:
        raise ValueError(
            f"Missing UCB data for {metric}"
        )

    if greedy_col not in paired.columns:
        raise ValueError(
            f"Missing greedy data for {metric}"
        )

    paired[f"delta__{metric}"] = (
        paired[ucb_col]
        - paired[greedy_col]
    )


# Order tasks consistently
paired["task"] = pd.Categorical(
    paired["task"],
    categories=TASK_ORDER,
    ordered=True,
)

paired = paired.sort_values(
    ["task", "repeat"]
).reset_index(drop=True)


# ============================================================
# HUMAN-READABLE PERCENTAGE COLUMNS
# ============================================================

paired[
    "UCB_hit_rate_percent"
] = (
    paired[
        f"selected_only_hit_rate_top10__{STRATEGY_UCB}"
    ]
    * 100
)

paired[
    "Greedy_hit_rate_percent"
] = (
    paired[
        f"selected_only_hit_rate_top10__{STRATEGY_GREEDY}"
    ]
    * 100
)

paired[
    "Delta_hit_rate_percentage_points"
] = (
    paired[
        "delta__selected_only_hit_rate_top10"
    ]
    * 100
)


# ============================================================
# SAVE FULL PAIRED DIFFERENCE TABLE
# ============================================================

paired.to_csv(
    OUTPUT_DIR / "ucb_vs_greedy_paired_differences.csv",
    index=False,
)


# ============================================================
# PRINT THE EXACT TABLE THE REVIEWER ASKED FOR
# ============================================================

reviewer_table = paired[
    [
        "task",
        "repeat",
        "UCB_hit_rate_percent",
        "Greedy_hit_rate_percent",
        "Delta_hit_rate_percentage_points",
    ]
].copy()

reviewer_table.columns = [
    "Target",
    "Repeat",
    "UCB_hit_rate_percent",
    "Greedy_hit_rate_percent",
    "UCB_minus_Greedy_percentage_points",
]

print("\n")
print("=" * 80)
print("PAIRED TOP-10% HIT RATE DIFFERENCES")
print("UCB minus Ensemble Greedy")
print("=" * 80)

print(
    reviewer_table.to_string(
        index=False,
        float_format=lambda x: f"{x:.1f}",
    )
)

reviewer_table.to_csv(
    OUTPUT_DIR
    / "reviewer_requested_hit_rate_paired_differences.csv",
    index=False,
)


# ============================================================
# SUMMARY BY TASK
# ============================================================

summary_rows = []

for task in TASK_ORDER:
    task_data = paired[paired["task"] == task]
    if len(task_data) == 0:
        continue

    for metric in METRICS:

        delta_col = f"delta__{metric}"

        values = task_data[
            delta_col
        ].dropna().values

        stats = summarize_differences(values)

        mean_boot, ci_low, ci_high = (
            bootstrap_mean_ci(
                values,
                n_bootstrap=N_BOOTSTRAP,
                confidence=0.95,
                seed=BOOTSTRAP_SEED,
            )
        )

        p_value = paired_wilcoxon(values)

        row = {
            "task": task,
            "metric": metric,
            **stats,
            "bootstrap_mean_difference": mean_boot,
            "bootstrap_95CI_low": ci_low,
            "bootstrap_95CI_high": ci_high,
            "wilcoxon_p": p_value,
        }

        summary_rows.append(row)


summary_by_task = pd.DataFrame(
    summary_rows
)

summary_by_task.to_csv(
    OUTPUT_DIR
    / "ucb_vs_greedy_summary_by_task.csv",
    index=False,
)


# ============================================================
# OVERALL PAIRED SUMMARY
# ============================================================

overall_rows = []

for metric in METRICS:

    values = paired[
        f"delta__{metric}"
    ].dropna().values

    stats = summarize_differences(values)

    mean_boot, ci_low, ci_high = (
        bootstrap_mean_ci(
            values,
            n_bootstrap=N_BOOTSTRAP,
            confidence=0.95,
            seed=BOOTSTRAP_SEED,
        )
    )

    p_value = paired_wilcoxon(values)

    row = {
        "metric": metric,
        **stats,
        "bootstrap_mean_difference": mean_boot,
        "bootstrap_95CI_low": ci_low,
        "bootstrap_95CI_high": ci_high,
        "wilcoxon_p": p_value,
    }

    overall_rows.append(row)


overall_summary = pd.DataFrame(
    overall_rows
)

overall_summary.to_csv(
    OUTPUT_DIR
    / "ucb_vs_greedy_overall_summary.csv",
    index=False,
)


# ============================================================
# SPECIAL HIT-RATE SUMMARY
# ============================================================

ucb_hit = paired[
    f"selected_only_hit_rate_top10__{STRATEGY_UCB}"
]

greedy_hit = paired[
    f"selected_only_hit_rate_top10__{STRATEGY_GREEDY}"
]

hit_delta = (
    ucb_hit - greedy_hit
)

print("\n")
print("=" * 80)
print("OVERALL TOP-10% HIT RATE")
print("=" * 80)

print(
    f"Ensemble UCB mean      = "
    f"{100 * ucb_hit.mean():.2f}%"
)

print(
    f"Ensemble greedy mean   = "
    f"{100 * greedy_hit.mean():.2f}%"
)

print(
    f"Mean paired difference = "
    f"{100 * hit_delta.mean():.2f} percentage points"
)

print(
    f"Median paired difference = "
    f"{100 * hit_delta.median():.2f} percentage points"
)


better = np.sum(hit_delta > 1e-12)
tie = np.sum(np.abs(hit_delta) <= 1e-12)
worse = np.sum(hit_delta < -1e-12)

print(
    f"UCB better: {better}/{len(hit_delta)}"
)

print(
    f"Ties:       {tie}/{len(hit_delta)}"
)

print(
    f"UCB worse:  {worse}/{len(hit_delta)}"
)


mean_delta, ci_low, ci_high = (
    bootstrap_mean_ci(
        hit_delta.values,
        n_bootstrap=N_BOOTSTRAP,
        confidence=0.95,
        seed=BOOTSTRAP_SEED,
    )
)

print(
    "Bootstrap mean difference: "
    f"{100 * mean_delta:.2f} pp "
    f"[95% CI: "
    f"{100 * ci_low:.2f}, "
    f"{100 * ci_high:.2f}]"
)

print(
    "Wilcoxon paired p-value: "
    f"{paired_wilcoxon(hit_delta.values):.6f}"
)


# ============================================================
# FIGURE 1
# PAIRED UCB VS GREEDY HIT RATE
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.0, 5.2)
)

x_counter = 0
xticks = []
xticklabels = []

for task in TASK_ORDER:

    task_data = paired[
        paired["task"] == task
    ].copy()

    if len(task_data) == 0:
        continue

    for _, row in task_data.iterrows():

        y_greedy = (
            row[
                f"selected_only_hit_rate_top10__"
                f"{STRATEGY_GREEDY}"
            ]
            * 100
        )

        y_ucb = (
            row[
                f"selected_only_hit_rate_top10__"
                f"{STRATEGY_UCB}"
            ]
            * 100
        )

        ax.plot(
            [x_counter - 0.12, x_counter + 0.12],
            [y_greedy, y_ucb],
            marker="o",
            linewidth=1.3,
            markersize=4,
        )

        xticks.append(x_counter)

        xticklabels.append(
            f"{task}\nR{int(row['repeat'])}"
        )

        x_counter += 1


ax.axhline(
    0,
    linewidth=0.8,
)

ax.set_ylabel(
    "Top-10% hit rate (%)"
)

ax.set_xlabel(
    "Target color and paired repeat"
)

ax.set_xticks(
    xticks
)

ax.set_xticklabels(
    xticklabels,
    rotation=45,
    ha="right",
)

ax.set_title(
    "Paired comparison of Ensemble Greedy and Ensemble UCB"
)

ax.spines[
    "top"
].set_visible(False)

ax.spines[
    "right"
].set_visible(False)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "Fig_UCB_vs_greedy_paired_hit_rate.png",
    dpi=DPI,
    bbox_inches="tight",
)

plt.savefig(
    OUTPUT_DIR
    / "Fig_UCB_vs_greedy_paired_hit_rate.pdf",
    bbox_inches="tight",
)

plt.close()


# ============================================================
# FIGURE 2
# DIRECT DELTA PLOT
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.2, 4.8)
)

plot_data = paired.copy()

plot_data[
    "delta_pp"
] = (
    plot_data[
        "delta__selected_only_hit_rate_top10"
    ]
    * 100
)

x_positions = np.arange(
    len(plot_data)
)

ax.scatter(
    x_positions,
    plot_data["delta_pp"],
    s=45,
    zorder=3,
)

ax.axhline(
    0,
    linewidth=1.2,
    linestyle="--",
)

ax.set_xticks(
    x_positions
)

ax.set_xticklabels(
    [
        f"{row.task}-R{int(row.repeat)}"
        for row in plot_data.itertuples()
    ],
    rotation=45,
    ha="right",
)

ax.set_ylabel(
    "UCB − Ensemble greedy\n"
    "Top-10% hit rate (percentage points)"
)

ax.set_xlabel(
    "Paired retrospective repeat"
)

ax.set_title(
    "Paired contribution of the UCB uncertainty term"
)

ax.spines[
    "top"
].set_visible(False)

ax.spines[
    "right"
].set_visible(False)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "Fig_UCB_vs_greedy_delta_hit_rate.png",
    dpi=DPI,
    bbox_inches="tight",
)

plt.savefig(
    OUTPUT_DIR
    / "Fig_UCB_vs_greedy_delta_hit_rate.pdf",
    bbox_inches="tight",
)

plt.close()


# ============================================================
# FIGURE 3
# FOUR METRIC DIFFERENCE PANELS
# ============================================================

metric_labels = {
    "selected_only_hit_rate_top10":
        "Top-10% hit-rate difference",

    "mean_score_newly_selected":
        "Mean selected-score difference",

    "best_score":
        "Best-score difference",

    "hypervolume":
        "Hypervolume difference",
}

fig, axes = plt.subplots(
    2,
    2,
    figsize=(10, 8),
)

axes = axes.flatten()

for ax, metric in zip(
    axes,
    METRICS,
):

    values = paired[
        f"delta__{metric}"
    ].values

    x = np.arange(
        len(values)
    )

    ax.scatter(
        x,
        values,
        s=35,
        zorder=3,
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(
        metric_labels[metric]
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        [
            f"{row.task}\nR{int(row.repeat)}"
            for row in paired.itertuples()
        ],
        rotation=45,
        ha="right",
        fontsize=7,
    )

    ax.set_ylabel(
        "UCB − Greedy"
    )

    ax.spines[
        "top"
    ].set_visible(False)

    ax.spines[
        "right"
    ].set_visible(False)


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR
    / "Fig_UCB_vs_greedy_all_metrics.png",
    dpi=DPI,
    bbox_inches="tight",
)

plt.savefig(
    OUTPUT_DIR
    / "Fig_UCB_vs_greedy_all_metrics.pdf",
    bbox_inches="tight",
)

plt.close()


# ============================================================
# PRINT COMPACT SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("SUMMARY BY TASK")
print("=" * 80)

hit_task_summary = summary_by_task[
    summary_by_task["metric"]
    == "selected_only_hit_rate_top10"
].copy()

display_columns = [
    "task",
    "n_pairs",
    "mean_difference",
    "median_difference",
    "n_ucb_better",
    "n_tie",
    "n_ucb_worse",
    "bootstrap_95CI_low",
    "bootstrap_95CI_high",
    "wilcoxon_p",
]

print(
    hit_task_summary[
        display_columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print("\n")
print("=" * 80)
print("FILES SAVED TO")
print("=" * 80)

print(
    OUTPUT_DIR.resolve()
)

print("\nAnalysis complete.")
