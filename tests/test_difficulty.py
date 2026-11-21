import random

import pandas as pd
import pytest

from curriculum_learning.data import calculate_difficulty, heuristic_functions

METRIC = "syntactic_deletion_gzip"


@pytest.fixture
def pairs():
    words = [
        "o",
        "menino",
        "come",
        "a",
        "maçã",
        "verde",
        "enquanto",
        "a",
        "menina",
        "lê",
        "um",
        "livro",
    ]
    return pd.DataFrame(
        {
            "premise": [" ".join(words[: 3 + i % 9]) for i in range(600)],
            "hypothesis": [" ".join(words[i % 5 :]) for i in range(600)],
        }
    )


def score(pairs, **kwargs):
    return calculate_difficulty(
        pairs, heuristic_functions["word_count"], METRIC, **kwargs
    )


def test_scores_do_not_depend_on_global_rng_state(pairs):
    random.seed(1)
    first = score(pairs)
    random.seed(2)
    random.random()

    pd.testing.assert_series_equal(score(pairs), first)


def test_scoring_leaves_global_rng_untouched(pairs):
    random.seed(3)
    expected = random.random()
    random.seed(3)

    score(pairs)

    assert random.random() == expected


def test_difficulty_seed_changes_scores(pairs):
    assert not score(pairs, difficulty_seed=0).equals(score(pairs, difficulty_seed=1))


def test_cache_key_includes_difficulty_settings(pairs, tmp_path):
    options = {"heuristic_name": "word_count", "dataset_fingerprint": "f"}
    score(pairs, cache_dir=tmp_path, **options)
    score(pairs, cache_dir=tmp_path, difficulty_seed=1, **options)
    score(pairs, cache_dir=tmp_path, metric_repeats=2, **options)

    assert len(list(tmp_path.glob("*.npy"))) == 3


def test_metric_repeats_must_be_positive(pairs):
    with pytest.raises(ValueError):
        score(pairs, metric_repeats=0)
