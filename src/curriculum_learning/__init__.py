from typing import Any, cast

import hydra
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from curriculum_learning.config import (
    PROJECT_ROOT,
    resolve_project_path,
    training_group,
)

# Hydra resolves `hydra.run.dir` before `main` runs, so values that it depends
# on (`group`, `output_dir`) must come from resolvers, not from code in `main`.
OmegaConf.register_new_resolver("training_group", training_group, replace=True)
OmegaConf.register_new_resolver(
    "project_path", lambda path: str(resolve_project_path(path)), replace=True
)


@hydra.main(
    version_base="1.3",
    config_path="pkg://curriculum_learning.conf",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    from curriculum_learning.train import TrainingConfig, run_training

    values = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    values["output_dir"] = resolve_project_path(values["output_dir"])
    training_config = TrainingConfig(**values)

    run_training(training_config)

    # With --multirun, jobs share this process: release the previous model's
    # GPU memory before the next job loads its own.
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
