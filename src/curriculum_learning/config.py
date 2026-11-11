import os
from pathlib import Path

WANDB_ORG_NAME = os.getenv("WANDB_ORG_NAME", "fekelemen-usp-org")
WANDB_PROJECT_NAME = os.getenv("WANDB_PROJECT_NAME", "curriculum-learning")
OUTPUT_DIR_BASE: Path = Path("outputs/")
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def training_group(curriculum_learning: bool) -> str:
    return "curriculum" if curriculum_learning else "baseline"


def resolve_project_path(path: str | Path) -> Path:
    """Resolve a relative path against the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
