import json

import pandas as pd
import pytest

from curriculum_learning.analysis import get_best_checkpoint
from curriculum_learning.results import (
    compare_with_baseline,
    level_lengths,
    load_runs,
    summarize,
)
from curriculum_learning.train import check_resumable_config, remove_checkpoints


def write_run(
    outputs,
    name,
    group,
    seed,
    accuracy,
    model="model-a",
    num_levels=3,
    predictions=None,
):
    run_dir = outputs / name
    run_dir.mkdir()
    config = {
        "group": group,
        "seed": seed,
        "model_base_name": model,
        "num_train_epochs": 50,
        "heuristic_fn": "word_count",
        "higher_is_harder": True,
        "num_levels": num_levels,
        "complexity_metric": "metric",
    }
    if predictions is not None:
        pd.DataFrame(predictions).to_csv(run_dir / "test_predictions.csv", index=False)
    summary = {
        "best_epoch": 10.0,
        "best_metric": 0.9,
        "test_metrics": {"test_accuracy": accuracy, "test_accuracy_level_0": 0.5},
    }
    (run_dir / "training_config.json").write_text(json.dumps(config))
    (run_dir / "training_summary.json").write_text(json.dumps(summary))
    return run_dir


def test_results_pair_methods_by_seed_within_a_setup(tmp_path):
    for seed, (base, curriculum) in enumerate(
        [(0.80, 0.82), (0.81, 0.80), (0.79, 0.83)]
    ):
        write_run(tmp_path, f"b{seed}", "baseline", seed, base)
        write_run(tmp_path, f"c{seed}", "curriculum-word_count", seed, curriculum)
    # A different model is a different setup and must not be paired.
    write_run(tmp_path, "old", "curriculum-word_count", 0, 0.1, model="model-b")

    runs = load_runs(tmp_path)
    summary = summarize(runs)
    comparison = compare_with_baseline(runs)

    assert len(runs) == 7
    model_a = summary[summary["model_base_name"] == "model-a"]
    assert model_a.set_index("group")["runs"].to_dict() == {
        "baseline": 3,
        "curriculum-word_count": 3,
    }
    assert len(comparison) == 1
    row = comparison.iloc[0]
    assert row["paired_seeds"] == 3
    assert (row["wins"], row["losses"]) == (2, 1)
    assert row["accuracy_diff_mean"] == pytest.approx(0.05 / 3)


def test_resume_rejects_changed_settings(tmp_path):
    config_path = tmp_path / "training_config.json"
    config_path.write_text(json.dumps({"seed": 1, "resume": False}))

    check_resumable_config(config_path, {"seed": 1, "resume": True})
    with pytest.raises(ValueError, match="seed"):
        check_resumable_config(config_path, {"seed": 2, "resume": True})


def test_finished_run_loads_best_model_from_run_dir(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text("{}")
    # Absolute path from another machine/location must not matter.
    (run_dir / "training_summary.json").write_text(
        json.dumps({"best_model_path": "/elsewhere/run"})
    )

    assert get_best_checkpoint(run_dir) == run_dir


def test_interrupted_run_falls_back_to_best_checkpoint(tmp_path):
    run_dir = tmp_path / "run"
    checkpoint = run_dir / "checkpoint-10"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"best_model_checkpoint": "/elsewhere/run/checkpoint-10"})
    )

    assert get_best_checkpoint(run_dir) == checkpoint


def test_baseline_levels_are_recomputed_on_each_variant_levels(tmp_path):
    # Baseline evaluated with 1 level; the variant uses 2 levels (pairs 1-2 in
    # level 0, 3-4 in level 1). The baseline misses pair 1, the variant pair 4,
    # so the variant gains in level 0 and loses in level 1.
    labels = [1, 1, 0, 0]
    write_run(
        tmp_path,
        "b",
        "baseline",
        1,
        0.5,
        num_levels=1,
        predictions={
            "sentence_pair_id": [4, 3, 2, 1],
            "label": labels[::-1],
            "prediction": [0, 0, 1, 0],
            "difficulty_level": [0, 0, 0, 0],
        },
    )
    write_run(
        tmp_path,
        "c",
        "curriculum-word_count-metric-2levels",
        1,
        0.75,
        num_levels=2,
        predictions={
            "sentence_pair_id": [1, 2, 3, 4],
            "label": labels,
            "prediction": [1, 1, 0, 1],
            "difficulty_level": [0, 0, 1, 1],
        },
    )

    comparison = compare_with_baseline(load_runs(tmp_path))

    row = comparison.iloc[0]
    assert row["num_levels"] == 2
    assert row["accuracy_diff_mean"] == pytest.approx(0.25)
    assert row["accuracy_level_0_diff_mean"] == pytest.approx(0.5)
    assert row["accuracy_level_1_diff_mean"] == pytest.approx(-0.5)


def test_finished_run_removes_only_checkpoint_dirs(tmp_path):
    for name in ("checkpoint-813", "checkpoint-1626"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "optimizer.pt").write_text("x")
    (tmp_path / "checkpoint-notes").mkdir()
    (tmp_path / "model.safetensors").write_text("x")

    remove_checkpoints(tmp_path)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "checkpoint-notes",
        "model.safetensors",
    ]


def test_final_model_comparison_does_not_depend_on_selection(tmp_path):
    for name, group, selected, final in (
        ("b", "baseline", 0.80, 0.78),
        ("c", "curriculum-word_count-metric-3levels", 0.82, 0.77),
    ):
        run_dir = write_run(tmp_path, name, group, 1, selected)
        summary_path = run_dir / "training_summary.json"
        summary = json.loads(summary_path.read_text())
        summary["final_test_metrics"] = {"final_test_accuracy": final}
        summary_path.write_text(json.dumps(summary))

    row = compare_with_baseline(load_runs(tmp_path)).iloc[0]

    # Better when selected on validation, worse at the last epoch.
    assert row["accuracy_diff_mean"] == pytest.approx(0.02)
    assert row["final_accuracy_diff_mean"] == pytest.approx(-0.01)
    assert (row["final_wins"], row["final_losses"]) == (0, 1)


def test_wandb_project_is_read_after_import(monkeypatch):
    from curriculum_learning.config import wandb_project_name

    monkeypatch.setenv("WANDB_PROJECT_NAME", "set-after-import")

    assert wandb_project_name() == "set-after-import"


def test_level_lengths_report_train_and_test_lengths(tmp_path):
    run_dir = write_run(
        tmp_path,
        "c",
        "curriculum-word_count-metric-3levels",
        1,
        0.8,
        predictions={
            "sentence_pair_id": [1, 2],
            "label": [0, 1],
            "prediction": [0, 1],
            "difficulty_level": [0, 1],
            "word_count": [10, 20],
        },
    )
    pd.DataFrame({"difficulty_level": [0, 0, 1], "word_count": [4, 6, 30]}).to_csv(
        run_dir / "train_difficulty.csv", index=False
    )

    row = level_lengths(load_runs(tmp_path)).iloc[0]

    assert row["train_words_by_level"] == "5.0 / 30.0"
    assert row["test_words_by_level"] == "10.0 / 20.0"
