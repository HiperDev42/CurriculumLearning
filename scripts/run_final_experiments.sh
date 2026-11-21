#!/usr/bin/env bash
# Run every method of the final comparison with the same seeds and budget.
# Each method is one Hydra sweep; runs land in outputs/<group>-seed<seed>-*.
# Usage: scripts/run_final_experiments.sh [extra Hydra overrides...]
#   SEEDS=1,2,3            seeds to run (default 1,2,3,4,5)
#   INCLUDE_BASELINE=0     skip the baseline, e.g. when only the difficulty
#                          settings change (num_levels, complexity_metric):
#                          baseline training ignores them, and
#                          curriculum-results reuses the existing baselines.
# Overrides apply to every method, e.g. num_levels=5 or
# complexity_metric=syntactic_deletion_bzip2; a comma list (num_levels=3,5)
# sweeps those values too.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-1,2,3,4,5}"

methods=()
if [[ "${INCLUDE_BASELINE:-1}" == 1 ]]; then
  methods+=("curriculum_learning=false")
fi
methods+=(
  "curriculum_learning=true heuristic_fn=word_count"
  "curriculum_learning=true heuristic_fn=random"
  "curriculum_learning=true heuristic_fn=word_count higher_is_harder=false"
)

for method in "${methods[@]}"; do
  echo "=== ${method} (seeds ${SEEDS}) ==="
  # shellcheck disable=SC2086
  uv run curriculum-learning --multirun seed="${SEEDS}" ${method} "$@"
done

uv run curriculum-results --model neuralmind/bert-base-portuguese-cased
