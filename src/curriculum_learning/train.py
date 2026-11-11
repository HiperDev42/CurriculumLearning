import json
import logging
import platform
import sys
from dataclasses import asdict, dataclass
from functools import cache, partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from curriculum_learning.config import WANDB_PROJECT_NAME, training_group
from curriculum_learning.curriculum import (
    CurriculumTrainer,
    assign_difficulty_levels,
)
from curriculum_learning.data import (
    calculate_difficulty,
    heuristic_functions,
    load_base_dataset,
    tokenize_dataset,
)

if TYPE_CHECKING:
    from transformers import Trainer

logger = logging.getLogger(__name__)


@cache
def load_metric(name: str) -> Any:
    import evaluate

    return evaluate.load(name)


@dataclass
class TrainingConfig:
    name: str
    group: str
    output_dir: Path
    model_base_name: str

    model_revision: str | None = None
    dataset_revision: str | None = None
    full_determinism: bool = True
    learning_rate: float = 2e-5
    train_batch_size: int = 8
    eval_batch_size: int = 8
    num_train_epochs: int = 3
    seed: int = 42

    curriculum_learning: bool = False
    heuristic_fn: str = "word_count"
    complexity_metric: str = "pragmatic_deletion_bzip2"
    higher_is_harder: bool = True
    num_levels: int = 3
    save_total_limit: int = 2
    report_wandb: bool = True


def run_training(
    config: TrainingConfig,
    report_wandb: bool | None = None,
) -> "Trainer":
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        PreTrainedTokenizerBase,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    import wandb

    if report_wandb is None:
        report_wandb = config.report_wandb

    config.group = training_group(config.curriculum_learning)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Training output will be saved to %s", config.output_dir)
    config_values = asdict(config)
    config_values["output_dir"] = str(config.output_dir)
    with (config.output_dir / "training_config.json").open("w") as config_file:
        json.dump(config_values, config_file, indent=2)

    set_seed(config.seed, deterministic=config.full_determinism)
    logger.info("Loading model")
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_base_name,
        revision=config.model_revision,
        num_labels=2,
    )
    base_dataset = load_base_dataset(config.dataset_revision)
    heuristic_fn = heuristic_functions[config.heuristic_fn]

    def difficulty_levels_for(split: str) -> np.ndarray:
        split_dataset = base_dataset[split]
        difficulty = calculate_difficulty(
            cast(pd.DataFrame, split_dataset.to_pandas()),
            heuristic_fn=heuristic_fn,
            metric_name=config.complexity_metric,
            heuristic_name=config.heuristic_fn,
            dataset_fingerprint=split_dataset._fingerprint,
            cache_dir=config.output_dir.parent / ".cache" / "difficulty",
            seed=config.seed,
        )
        return assign_difficulty_levels(
            difficulty,
            num_levels=config.num_levels,
            higher_is_harder=config.higher_is_harder,
        )

    validation_levels = difficulty_levels_for("validation")
    test_levels = difficulty_levels_for("test")

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_base_name,
        revision=config.model_revision,
    )
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            f"Expected a PreTrainedTokenizerBase, got {type(tokenizer).__name__}"
        )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    base_train_dataset = base_dataset["train"]
    train_dataset = tokenize_dataset(base_train_dataset, tokenizer)
    validation_dataset = tokenize_dataset(base_dataset["validation"], tokenizer)
    test_dataset = tokenize_dataset(base_dataset["test"], tokenizer)

    if report_wandb:
        wandb.init(
            project=WANDB_PROJECT_NAME,
            name=config.name,
            group=config.group,
            config=config_values,
            resume="never",
        )

    training_args = TrainingArguments(
        output_dir=str(config.output_dir),
        logging_strategy="steps",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=config.save_total_limit,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.num_train_epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=config.seed,
        data_seed=config.seed,
        full_determinism=config.full_determinism,
        report_to=["wandb"] if report_wandb else [],
        run_name=f"{config.group}/{config.name}",
    )
    logger.info("Training device: %s", training_args.device)
    if training_args.device.type != "cuda":
        logger.warning(
            "Training is using %s instead of a CUDA GPU.", training_args.device
        )

    trainer: Trainer

    if config.curriculum_learning:
        logger.info(
            "Calculating difficulty levels for curriculum learning using heuristic function '%s' and complexity metric '%s'",
            config.heuristic_fn,
            config.complexity_metric,
        )

        heuristic_fn = heuristic_functions[config.heuristic_fn]
        difficulty = calculate_difficulty(
            cast(pd.DataFrame, base_train_dataset.to_pandas()),
            heuristic_fn=heuristic_fn,
            metric_name=config.complexity_metric,
            heuristic_name=config.heuristic_fn,
            dataset_fingerprint=base_train_dataset._fingerprint,
            cache_dir=config.output_dir.parent / ".cache" / "difficulty",
            seed=config.seed,
        )

        logger.info("Using curriculum learning for training")
        trainer = CurriculumTrainer(
            difficulty=difficulty,
            num_levels=config.num_levels,
            curriculum_seed=config.seed,
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            higher_is_harder=config.higher_is_harder,
            eval_dataset=validation_dataset,
            data_collator=data_collator,
            compute_metrics=partial(
                compute_metrics,
                difficulty_levels=validation_levels,
                num_levels=config.num_levels,
            ),
        )
    else:
        logger.info("Using standard training")
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            data_collator=data_collator,
            compute_metrics=partial(
                compute_metrics,
                difficulty_levels=validation_levels,
                num_levels=config.num_levels,
            ),
        )

    try:
        trainer.train()
        trainer.save_model(str(config.output_dir))
        tokenizer.save_pretrained(config.output_dir)
        validation_compute_metrics = trainer.compute_metrics
        trainer.compute_metrics = partial(
            compute_metrics,
            difficulty_levels=test_levels,
            num_levels=config.num_levels,
        )
        try:
            test_metrics = trainer.evaluate(test_dataset, metric_key_prefix="test")
        finally:
            trainer.compute_metrics = validation_compute_metrics
        summary = {
            "best_model_path": str(config.output_dir.resolve()),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_metric": trainer.state.best_metric,
            "metric_for_best_model": training_args.metric_for_best_model,
            "seed": config.seed,
            "model_revision": config.model_revision,
            "resolved_model_revision": getattr(model.config, "_commit_hash", None),
            "dataset_revision": config.dataset_revision,
            "dataset_fingerprints": {
                split: dataset._fingerprint for split, dataset in base_dataset.items()
            },
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": {
                    package: version(package)
                    for package in (
                        "datasets",
                        "lang-complexity",
                        "numpy",
                        "torch",
                        "transformers",
                    )
                },
            },
            "test_metrics": test_metrics,
        }
        with (config.output_dir / "training_summary.json").open("w") as summary_file:
            json.dump(summary, summary_file, indent=2)
        return trainer
    finally:
        if report_wandb:
            wandb.finish()


def compute_metrics(
    eval_pred,
    difficulty_levels: np.ndarray | None = None,
    num_levels: int = 0,
):
    logits, labels = eval_pred
    logger.debug("Computing evaluation metrics for %d predictions", len(labels))
    predictions = np.argmax(logits, axis=-1)

    shifted_logits = logits - np.max(logits, axis=-1, keepdims=True)
    probabilities = np.exp(shifted_logits)
    probabilities /= np.sum(probabilities, axis=-1, keepdims=True)

    accuracy_result = load_metric("accuracy").compute(
        predictions=predictions,
        references=labels,
    )
    auc_result = load_metric("roc_auc").compute(
        prediction_scores=probabilities[:, 1],
        references=labels,
    )

    if accuracy_result is None or auc_result is None:
        raise RuntimeError("Metrics were not computed on this process")

    metrics = {
        "accuracy": accuracy_result["accuracy"],
        "roc_auc": auc_result["roc_auc"],
    }
    if difficulty_levels is not None:
        if len(difficulty_levels) != len(labels):
            raise ValueError(
                "Difficulty levels and evaluation predictions have different "
                f"lengths ({len(difficulty_levels)} != {len(labels)})"
            )
        for level in range(num_levels):
            level_mask = difficulty_levels == level
            if not np.any(level_mask):
                raise ValueError(
                    f"Evaluation difficulty level {level} contains no examples"
                )
            metrics[f"accuracy_level_{level}"] = float(
                np.mean(predictions[level_mask] == labels[level_mask])
            )

    logger.debug("Computed evaluation metrics: %s", metrics)
    return metrics
