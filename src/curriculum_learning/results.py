"""Aggregate finished runs in ``outputs/`` into per-method results.

Each run directory with a ``training_summary.json`` becomes one row. Methods
are summarised across seeds, and each curriculum variant is compared with the
baseline run of the same seed, model and epoch budget. Baseline training does
not depend on the difficulty settings (only its per-level evaluation does), so
one baseline per seed serves every variant: its per-level accuracy is
recomputed on the variant's own test levels from ``test_predictions.csv``.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from curriculum_learning.config import OUTPUT_DIR_BASE, resolve_project_path

logger = logging.getLogger(__name__)

# Settings that change what is trained or how levels are defined.
DIFFICULTY_COLUMNS = [
    "heuristic_fn",
    "higher_is_harder",
    "complexity_metric",
    "num_levels",
]
# Runs are only paired with a baseline sharing these settings and the seed.
PAIRING_COLUMNS = ["model_base_name", "num_train_epochs"]
SUMMARY_COLUMNS = [*PAIRING_COLUMNS, "group", *DIFFICULTY_COLUMNS]
BASELINE_GROUP = "baseline"
PREDICTIONS_FILE = "test_predictions.csv"


def load_runs(outputs_dir: Path) -> pd.DataFrame:
    rows = []
    for summary_path in sorted(outputs_dir.glob("*/training_summary.json")):
        run_dir = summary_path.parent
        config_path = run_dir / "training_config.json"
        if not config_path.exists():
            logger.warning("Skipping %s: no training_config.json", run_dir)
            continue
        with config_path.open() as config_file:
            config = json.load(config_file)
        with summary_path.open() as summary_file:
            summary = json.load(summary_file)

        row = {
            "run": run_dir.name,
            "run_dir": str(run_dir),
            "group": config["group"],
            "seed": config["seed"],
            **{column: config.get(column) for column in PAIRING_COLUMNS},
            **{column: config.get(column) for column in DIFFICULTY_COLUMNS},
            "best_epoch": summary.get("best_epoch"),
            "validation_accuracy": summary.get("best_metric"),
        }
        # "selected": best validation checkpoint; "final": last epoch, which
        # involves no checkpoint selection.
        for key, prefix in (("test_metrics", ""), ("final_test_metrics", "final_")):
            for name, value in summary.get(key, {}).items():
                metric = name.removeprefix(f"{prefix}test_")
                if metric in ("accuracy", "roc_auc") or metric.startswith(
                    "accuracy_level_"
                ):
                    row[f"{prefix}{metric}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def level_columns(columns, prefix: str = "") -> list[str]:
    return sorted(
        (column for column in columns if column.startswith(f"{prefix}accuracy_level_")),
        key=lambda column: int(column.rsplit("_", 1)[1]),
    )


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across seeds for each method."""
    metrics = [
        column
        for column in [
            "accuracy",
            "roc_auc",
            *level_columns(runs.columns),
            "final_accuracy",
            "final_roc_auc",
            *level_columns(runs.columns, "final_"),
            "validation_accuracy",
            "best_epoch",
        ]
        if column in runs.columns
    ]
    grouped = runs.groupby(SUMMARY_COLUMNS, dropna=False)
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "runs", grouped.size())
    summary.insert(1, "seeds", grouped["seed"].agg(lambda s: sorted(s.tolist())))
    return summary.reset_index()


# Test prediction column of each model, keyed by metric prefix.
PREDICTION_COLUMNS = {"": "prediction", "final_": "prediction_final"}


def load_predictions(run_dir: str) -> pd.DataFrame | None:
    path = Path(run_dir) / PREDICTIONS_FILE
    if not path.exists():
        return None
    return pd.read_csv(path).set_index("sentence_pair_id")


def per_level_accuracy(correct: pd.Series, levels: pd.Series) -> dict[str, float]:
    by_level = correct.groupby(levels).mean()
    return {f"accuracy_level_{level}": float(acc) for level, acc in by_level.items()}


def paired_differences(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (variant run, baseline run of the same seed and setup)."""
    rows = []
    for _, setup_runs in runs.groupby(PAIRING_COLUMNS, dropna=False):
        baselines = setup_runs[setup_runs["group"] == BASELINE_GROUP]
        variants = setup_runs[setup_runs["group"] != BASELINE_GROUP]
        for _, variant in variants.iterrows():
            matches = baselines[baselines["seed"] == variant["seed"]]
            if matches.empty:
                continue
            baseline = matches.iloc[0]
            row = {
                column: variant[column] for column in [*SUMMARY_COLUMNS, "seed", "run"]
            }
            row["baseline_run"] = baseline["run"]
            for metric in ("accuracy", "roc_auc", "final_accuracy", "final_roc_auc"):
                row[f"{metric}_diff"] = variant.get(metric, np.nan) - baseline.get(
                    metric, np.nan
                )

            # Per-level accuracy of both runs on the variant's own levels.
            variant_predictions = load_predictions(variant["run_dir"])
            baseline_predictions = load_predictions(baseline["run_dir"])
            if variant_predictions is None or baseline_predictions is None:
                rows.append(row)
                continue
            levels = variant_predictions["difficulty_level"]
            for prefix, column in PREDICTION_COLUMNS.items():
                if (
                    column not in variant_predictions
                    or column not in baseline_predictions
                ):
                    continue
                variant_correct = (
                    variant_predictions[column] == variant_predictions["label"]
                )
                baseline_correct = (
                    baseline_predictions[column] == baseline_predictions["label"]
                ).reindex(levels.index)
                variant_levels = per_level_accuracy(variant_correct, levels)
                baseline_levels = per_level_accuracy(baseline_correct, levels)
                for level, accuracy in variant_levels.items():
                    row[f"{prefix}{level}_diff"] = accuracy - baseline_levels[level]
            rows.append(row)
    return pd.DataFrame(rows)


def paired_statistics(difference: pd.Series, prefix: str) -> dict[str, float]:
    """Mean difference, wins/losses and paired tests (null: no difference)."""
    from scipy.stats import ttest_1samp, wilcoxon

    difference = difference.dropna()
    n = len(difference)
    return {
        f"{prefix}accuracy_diff_mean": difference.mean() if n else np.nan,
        f"{prefix}accuracy_diff_std": difference.std() if n > 1 else np.nan,
        f"{prefix}wins": int((difference > 0).sum()),
        f"{prefix}losses": int((difference < 0).sum()),
        f"{prefix}t_test_p": ttest_1samp(difference, 0).pvalue if n > 1 else np.nan,
        f"{prefix}wilcoxon_p": (
            wilcoxon(difference).pvalue if n > 1 and difference.any() else np.nan
        ),
    }


def compare_with_baseline(runs: pd.DataFrame) -> pd.DataFrame:
    """Paired comparison of each variant with the baseline across seeds.

    Reported for the validation-selected model and, prefixed ``final_``, for
    the last epoch's model, which does not depend on checkpoint selection.
    """
    pairs = paired_differences(runs)
    if pairs.empty:
        return pairs

    keys = list(SUMMARY_COLUMNS)
    diff_columns = [column.removesuffix("_diff") for column in pairs.columns]
    rows = []
    for key, group_pairs in pairs.groupby(keys, dropna=False):
        row = dict(zip(keys, key, strict=True))
        row["paired_seeds"] = len(group_pairs)
        for prefix in PREDICTION_COLUMNS:
            if f"{prefix}accuracy_diff" not in group_pairs:
                continue
            row.update(paired_statistics(group_pairs[f"{prefix}accuracy_diff"], prefix))
            row[f"{prefix}roc_auc_diff_mean"] = group_pairs[
                f"{prefix}roc_auc_diff"
            ].mean()
            for level in level_columns(diff_columns, prefix):
                row[f"{level}_diff_mean"] = group_pairs[f"{level}_diff"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def level_lengths(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean sentence length (words) per difficulty level, per method.

    Most complexity metrics correlate with length because examples are
    grouped by a length heuristic; this shows how much each curriculum is
    just a length ordering. Train levels are the curriculum itself.
    """
    rows = []
    for key, group_runs in runs.groupby(SUMMARY_COLUMNS, dropna=False):
        run_dir = Path(group_runs.iloc[0]["run_dir"])
        row = dict(zip(SUMMARY_COLUMNS, key, strict=True))
        for split, file_name in (
            ("train", "train_difficulty.csv"),
            ("test", PREDICTIONS_FILE),
        ):
            path = run_dir / file_name
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            if "word_count" not in frame:
                continue
            by_level = frame.groupby("difficulty_level")["word_count"].mean()
            row[f"{split}_words_by_level"] = " / ".join(
                f"{value:.1f}" for value in by_level
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--outputs",
        type=Path,
        default=resolve_project_path(OUTPUT_DIR_BASE),
        help="Directory containing the run folders (default: outputs/)",
    )
    parser.add_argument(
        "--model",
        help="Only include runs of this base model (e.g. neuralmind/bert-base-portuguese-cased)",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="Directory to write the tables above as CSV files",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    runs = load_runs(args.outputs)
    if args.model and not runs.empty:
        runs = runs[runs["model_base_name"] == args.model]
    if runs.empty:
        raise SystemExit(f"No finished runs found in {args.outputs}")

    summary = summarize(runs)
    pairs = paired_differences(runs)
    comparison = compare_with_baseline(runs)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(
            "Runs\n",
            runs.drop(columns="run_dir").to_string(index=False),
            "\n",
            sep="",
        )
        print("Mean/std across seeds\n", summary.to_string(index=False), "\n", sep="")
        lengths = level_lengths(runs)
        print(
            "Mean words per difficulty level (easiest first)\n",
            lengths.to_string(index=False),
            "\n",
            sep="",
        )
        if not comparison.empty:
            print(
                "Test accuracy vs baseline, paired by seed (final_*: last-epoch "
                "model, no checkpoint selection; level diffs use each variant's "
                "own test levels)\n",
                comparison.to_string(index=False),
                sep="",
            )

    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        runs.to_csv(args.save / "runs.csv", index=False)
        summary.to_csv(args.save / "summary.csv", index=False)
        pairs.to_csv(args.save / "pairs.csv", index=False)
        comparison.to_csv(args.save / "comparison.csv", index=False)
        lengths.to_csv(args.save / "level_lengths.csv", index=False)
        print(f"\nSaved CSV files to {args.save}")


if __name__ == "__main__":
    main()
