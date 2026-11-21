import os
from pathlib import Path

WANDB_ORG_NAME = os.getenv("WANDB_ORG_NAME", "fekelemen-usp-org")
DEFAULT_WANDB_PROJECT_NAME = "curriculum-learning"


def wandb_project_name() -> str:
    """W&B project, read when used so a value from ``.env`` takes effect.

    The CLI loads ``.env`` after this module is imported, so the environment
    must not be read at import time.
    """
    return os.getenv("WANDB_PROJECT_NAME", DEFAULT_WANDB_PROJECT_NAME)


OUTPUT_DIR_BASE: Path = Path("outputs/")
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def training_group(
    curriculum_learning: bool,
    heuristic_fn: str = "word_count",
    higher_is_harder: bool = True,
    complexity_metric: str = "pragmatic_deletion_bzip2",
    num_levels: int = 3,
) -> str:
    """Name the training method, used as the W&B group and run-name prefix.

    Runs that differ only by seed share a group, so W&B aggregates them:
    ``baseline`` or ``[anti-]curriculum-<heuristic>-<metric>-<n>levels``.
    Baseline training ignores the difficulty settings (they only define its
    evaluation levels), so every baseline shares one group. Reversing a random
    order is still a random order, so ``random`` is never ``anti-``.
    """
    if not curriculum_learning:
        return "baseline"
    prefix = (
        "anti-curriculum"
        if not higher_is_harder and heuristic_fn != "random"
        else "curriculum"
    )
    return f"{prefix}-{heuristic_fn}-{complexity_metric}-{num_levels}levels"


def resolve_project_path(path: str | Path) -> Path:
    """Resolve a relative path against the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
