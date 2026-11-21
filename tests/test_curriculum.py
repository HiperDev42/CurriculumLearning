import numpy as np
import pandas as pd
import pytest

from curriculum_learning.config import training_group
from curriculum_learning.curriculum import CurriculumSampler, assign_difficulty_levels
from curriculum_learning.train import compute_metrics


def test_levels_are_balanced_and_ordered():
    difficulty = pd.Series([5.0, 1.0, 3.0, 2.0, 4.0, 6.0])

    levels = assign_difficulty_levels(difficulty, num_levels=3)

    assert levels.tolist() == [2, 0, 1, 0, 1, 2]


def test_levels_break_ties_by_original_order():
    levels = assign_difficulty_levels(pd.Series([1.0] * 4), num_levels=2)

    assert levels.tolist() == [0, 0, 1, 1]


def test_lower_is_harder_reverses_levels():
    difficulty = pd.Series([1.0, 2.0, 3.0])

    levels = assign_difficulty_levels(difficulty, 3, higher_is_harder=False)

    assert levels.tolist() == [2, 1, 0]


@pytest.mark.parametrize("num_levels", [0, 4])
def test_invalid_level_count_is_rejected(num_levels):
    with pytest.raises(ValueError):
        assign_difficulty_levels(pd.Series([1.0, 2.0, 3.0]), num_levels)


def test_epochs_are_split_with_remainder_on_harder_stages():
    sampler = CurriculumSampler(pd.Series(range(9)), num_levels=3, num_epochs=50)

    stages = [sampler.current_stage(epoch) for epoch in range(50)]

    assert [stages.count(stage) for stage in range(3)] == [16, 17, 17]
    assert stages == sorted(stages)


def test_sampler_requires_one_epoch_per_level():
    with pytest.raises(ValueError):
        CurriculumSampler(pd.Series(range(9)), num_levels=3, num_epochs=2)


def test_sampler_draws_only_visible_levels_with_constant_length():
    difficulty = pd.Series(np.arange(30, dtype=float))
    sampler = CurriculumSampler(difficulty, num_levels=3, num_epochs=3, seed=0)
    levels = sampler.difficulty_levels

    for epoch, max_level in enumerate([0, 1, 2]):
        sampler.set_epoch(epoch)
        indices = list(sampler)

        assert len(indices) == len(sampler) == 30
        assert levels[indices].max() <= max_level
        assert levels[indices].min() == 0

    # The last stage sees every example exactly once per epoch.
    assert sorted(indices) == list(range(30))


def test_sampler_is_reproducible_per_epoch():
    sampler = CurriculumSampler(pd.Series(range(12)), 3, 6, seed=7)
    sampler.set_epoch(1)
    first = list(sampler)
    sampler.set_epoch(1)

    assert list(sampler) == first


def test_compute_metrics_reports_accuracy_per_level():
    logits = np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 2.0], [2.0, 0.0]])
    labels = np.array([0, 1, 0, 0])
    levels = np.array([0, 0, 1, 1])

    metrics = compute_metrics((logits, labels), levels, num_levels=2)

    assert metrics["accuracy"] == 0.75
    assert metrics["accuracy_level_0"] == 1.0
    assert metrics["accuracy_level_1"] == 0.5
    assert 0.0 <= metrics["roc_auc"] <= 1.0


@pytest.mark.parametrize(
    ("curriculum", "heuristic", "higher_is_harder", "expected"),
    [
        (False, "word_count", True, "baseline"),
        (False, "random", False, "baseline"),
        (True, "word_count", True, "curriculum-word_count-m-3levels"),
        (True, "word_count", False, "anti-curriculum-word_count-m-3levels"),
        (True, "random", True, "curriculum-random-m-3levels"),
        (True, "random", False, "curriculum-random-m-3levels"),
    ],
)
def test_training_group_names_the_method(
    curriculum, heuristic, higher_is_harder, expected
):
    group = training_group(curriculum, heuristic, higher_is_harder, "m", 3)
    assert group == expected


def test_training_group_separates_metric_and_level_variants():
    groups = {
        training_group(True, "word_count", True, metric, levels)
        for metric in ("m1", "m2")
        for levels in (3, 5)
    }

    assert len(groups) == 4
    assert training_group(False, "word_count", True, "m1", 5) == "baseline"


def test_stage_change_is_logged_once(caplog):
    sampler = CurriculumSampler(pd.Series(range(6)), num_levels=2, num_epochs=2)

    with caplog.at_level("INFO", logger="curriculum_learning.curriculum"):
        for epoch in (0, 0, 1, 1):
            sampler.set_epoch(epoch)

    assert len(caplog.records) == 2
