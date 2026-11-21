import json
import logging
import platform
import shutil
import sys
from dataclasses import asdict, dataclass, replace
from functools import cache, partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from curriculum_learning.config import wandb_project_name
from curriculum_learning.curriculum import (
    CurriculumTrainer,
    assign_difficulty_levels,
)
from curriculum_learning.data import (
    calculate_difficulty,
    heuristic_functions,
    load_base_dataset,
    pair_word_count,
    tokenize_dataset,
)

if TYPE_CHECKING:
    from transformers import Trainer, TrainingArguments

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
    num_train_epochs: int = 15
    seed: int = 42

    curriculum_learning: bool = False
    heuristic_fn: str = "word_count"
    complexity_metric: str = "pragmatic_deletion_bzip2"
    difficulty_seed: int = 0
    metric_repeats: int = 100
    higher_is_harder: bool = True
    num_levels: int = 3
    save_total_limit: int = 2
    report_wandb: bool = True
    resume: bool = False
    keep_checkpoints: bool = False


# Fields that may differ when resuming: everything else must match the
# interrupted run so the resumed run is the same experiment.
RESUME_MUTABLE_FIELDS = {"resume", "report_wandb", "keep_checkpoints"}


def check_resumable_config(config_path: Path, config_values: dict[str, Any]) -> None:
    if not config_path.exists():
        raise FileNotFoundError(f"Cannot resume: {config_path} does not exist")
    with config_path.open() as config_file:
        saved_values = json.load(config_file)
    differences = {
        key: (saved_values.get(key), value)
        for key, value in config_values.items()
        if key not in RESUME_MUTABLE_FIELDS and saved_values.get(key) != value
    }
    if differences:
        details = ", ".join(
            f"{key}: saved={saved!r} now={now!r}"
            for key, (saved, now) in differences.items()
        )
        raise ValueError(f"Cannot resume with a different configuration ({details})")


def run_training(
    config: TrainingConfig,
    report_wandb: bool | None = None,
) -> "Trainer":
    import wandb
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        PreTrainedTokenizerBase,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    if report_wandb is None:
        report_wandb = config.report_wandb

    config.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Training output will be saved to %s", config.output_dir)
    config_values = asdict(config)
    config_values["output_dir"] = str(config.output_dir)
    config_path = config.output_dir / "training_config.json"
    last_checkpoint = get_last_checkpoint(str(config.output_dir))
    if config.resume:
        if last_checkpoint is None:
            raise FileNotFoundError(
                f"Cannot resume: no checkpoint found in {config.output_dir}"
            )
        check_resumable_config(config_path, config_values)
        logger.info("Resuming training from %s", last_checkpoint)
    elif last_checkpoint is not None:
        raise FileExistsError(
            f"{config.output_dir} already has checkpoints; pass resume=true to "
            "continue that run or choose another name/output_dir"
        )
    with config_path.open("w") as config_file:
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

    def difficulty_for(dataset) -> pd.Series:
        return calculate_difficulty(
            cast(pd.DataFrame, dataset.to_pandas()),
            heuristic_fn=heuristic_fn,
            metric_name=config.complexity_metric,
            heuristic_name=config.heuristic_fn,
            dataset_fingerprint=dataset._fingerprint,
            cache_dir=config.output_dir.parent / ".cache" / "difficulty",
            seed=config.seed,
            difficulty_seed=config.difficulty_seed,
            metric_repeats=config.metric_repeats,
        )

    def difficulty_levels_for(split: str) -> np.ndarray:
        split_dataset = base_dataset[split]
        difficulty = difficulty_for(split_dataset)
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
        # Keep the W&B run id next to the model so a resumed run continues the
        # same W&B run instead of creating a second one.
        run_id_path = config.output_dir / "wandb_run_id.txt"
        run_id = (
            run_id_path.read_text().strip()
            if config.resume and run_id_path.exists()
            else None
        )
        run = wandb.init(
            project=wandb_project_name(),
            name=config.name,
            group=config.group,
            config=config_values,
            id=run_id,
            resume="allow" if run_id else "never",
        )
        run_id_path.write_text(run.id)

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

        train_frame = cast(pd.DataFrame, base_train_dataset.to_pandas())
        difficulty = difficulty_for(base_train_dataset)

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
        # The curriculum actually trained on, to check e.g. length confounding.
        pd.DataFrame(
            {
                "sentence_pair_id": train_frame["sentence_pair_id"],
                "difficulty": difficulty.to_numpy(),
                "difficulty_level": trainer.curriculum_sampler.difficulty_levels,
                "word_count": pair_word_count(train_frame).to_numpy(),
            }
        ).to_csv(config.output_dir / "train_difficulty.csv", index=False)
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
        trainer.train(resume_from_checkpoint=last_checkpoint if config.resume else None)
        # `load_best_model_at_end` has restored the best checkpoint's weights:
        # the run directory itself holds the best model from here on, so it
        # can be loaded after this process exits even if checkpoints rotate.
        trainer.save_model(str(config.output_dir))
        tokenizer.save_pretrained(config.output_dir)
        trainer.save_state()
        validation_compute_metrics = trainer.compute_metrics
        trainer.compute_metrics = partial(
            compute_metrics,
            difficulty_levels=test_levels,
            num_levels=config.num_levels,
        )
        try:
            # `predict` keeps the per-example outputs that `evaluate` discards;
            # logging its metrics keeps the W&B/Trainer history unchanged.
            test_output = trainer.predict(test_dataset, metric_key_prefix="test")
        finally:
            trainer.compute_metrics = validation_compute_metrics
        test_metrics = dict(test_output.metrics or {})
        trainer.log(test_metrics)

        # Selection-free reference: the last epoch's model on the test set.
        # Choosing the best of many epochs on a small validation set is noisy;
        # a conclusion that also holds for the final model does not depend on
        # that choice.
        # The latest checkpoint is always kept by the rotation.
        final_checkpoint = config.output_dir / f"checkpoint-{trainer.state.global_step}"
        if trainer.state.best_global_step == trainer.state.global_step:
            final_logits = test_output.predictions
            final_test_metrics = {
                key.replace("test_", "final_test_", 1): value
                for key, value in test_metrics.items()
                if key.startswith("test_")
            }
        else:
            if not final_checkpoint.is_dir():
                raise FileNotFoundError(
                    f"Final checkpoint not found: {final_checkpoint}"
                )
            final_logits, final_test_metrics = evaluate_checkpoint(
                final_checkpoint,
                training_args,
                data_collator,
                test_dataset,
                test_levels,
                config.num_levels,
                metric_key_prefix="final_test",
            )
        trainer.log(final_test_metrics)

        save_test_predictions(
            config.output_dir / "test_predictions.csv",
            base_dataset["test"]["sentence_pair_id"],
            test_output.predictions,
            test_output.label_ids,
            test_levels,
            final_logits=final_logits,
            word_counts=pair_word_count(
                cast(pd.DataFrame, base_dataset["test"].to_pandas())
            ).to_numpy(),
        )
        best_validation_metrics = next(
            (
                entry
                for entry in trainer.state.log_history
                if entry.get("step") == trainer.state.best_global_step
                and f"eval_{training_args.metric_for_best_model}" in entry
            ),
            None,
        )
        train_metrics = next(
            (
                entry
                for entry in reversed(trainer.state.log_history)
                if "train_runtime" in entry
            ),
            None,
        )
        summary = {
            "name": config.name,
            "group": config.group,
            "best_model_path": str(config.output_dir.resolve()),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_global_step": trainer.state.best_global_step,
            "best_epoch": (
                best_validation_metrics.get("epoch")
                if best_validation_metrics
                else None
            ),
            "best_metric": trainer.state.best_metric,
            "metric_for_best_model": training_args.metric_for_best_model,
            "best_validation_metrics": best_validation_metrics,
            "train_metrics": train_metrics,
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
            "final_checkpoint": str(final_checkpoint),
            "final_test_metrics": final_test_metrics,
        }
        with (config.output_dir / "training_summary.json").open("w") as summary_file:
            json.dump(summary, summary_file, indent=2)
        if not config.keep_checkpoints:
            remove_checkpoints(config.output_dir)
        return trainer
    finally:
        if report_wandb:
            wandb.finish()


def evaluate_checkpoint(
    checkpoint: Path,
    training_args: "TrainingArguments",
    data_collator,
    dataset,
    difficulty_levels: np.ndarray,
    num_levels: int,
    metric_key_prefix: str,
) -> tuple[np.ndarray, dict[str, float]]:
    """Predict ``dataset`` with a saved checkpoint, outside the training run."""
    from transformers import AutoModelForSequenceClassification, Trainer

    logger.info("Evaluating %s", checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    # Prediction only: no evaluation/saving schedule, no reporting (the
    # caller logs the metrics to the training run).
    prediction_args = replace(
        training_args,
        eval_strategy="no",
        save_strategy="no",
        load_best_model_at_end=False,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=prediction_args,
        data_collator=data_collator,
        compute_metrics=partial(
            compute_metrics,
            difficulty_levels=difficulty_levels,
            num_levels=num_levels,
        ),
    )
    output = trainer.predict(dataset, metric_key_prefix=metric_key_prefix)
    return np.asarray(output.predictions), dict(output.metrics or {})


def remove_checkpoints(output_dir: Path) -> None:
    """Delete a finished run's Trainer checkpoints.

    They are only needed to resume an interrupted run (each one also holds the
    optimizer state, ~1.3 GB for a BERT base model). Once the run finished, the
    best model, tokenizer and trainer state are saved in ``output_dir``.
    """
    for checkpoint in sorted(output_dir.glob("checkpoint-*")):
        if (
            checkpoint.is_dir()
            and checkpoint.name.removeprefix("checkpoint-").isdigit()
        ):
            shutil.rmtree(checkpoint)
            logger.info("Removed checkpoint %s", checkpoint)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted_logits = logits - np.max(logits, axis=-1, keepdims=True)
    probabilities = np.exp(shifted_logits)
    return probabilities / np.sum(probabilities, axis=-1, keepdims=True)


def save_test_predictions(
    path: Path,
    sentence_pair_ids,
    logits,
    labels,
    difficulty_levels: np.ndarray,
    final_logits=None,
    word_counts=None,
) -> None:
    """Save per-example test outputs so results can be re-analysed later.

    ``prediction`` comes from the best (validation-selected) model and
    ``prediction_final`` from the last epoch's model.
    """
    logits = np.asarray(logits)
    predictions = pd.DataFrame(
        {
            "sentence_pair_id": sentence_pair_ids,
            "label": np.asarray(labels),
            "prediction": np.argmax(logits, axis=-1),
            "probability_entailment": softmax(logits)[:, 1],
            "difficulty_level": difficulty_levels,
        }
    )
    if final_logits is not None:
        final_logits = np.asarray(final_logits)
        predictions["prediction_final"] = np.argmax(final_logits, axis=-1)
        predictions["probability_entailment_final"] = softmax(final_logits)[:, 1]
    if word_counts is not None:
        predictions["word_count"] = word_counts
    predictions.to_csv(path, index=False)
    logger.info("Saved test predictions to %s", path)


def compute_metrics(
    eval_pred,
    difficulty_levels: np.ndarray | None = None,
    num_levels: int = 0,
):
    logits, labels = eval_pred
    logger.debug("Computing evaluation metrics for %d predictions", len(labels))
    predictions = np.argmax(logits, axis=-1)
    probabilities = softmax(logits)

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
