#!/usr/bin/env bash
# Final comparison of complexity metrics for curriculum learning.
#
# All methods use the same seeds, epochs and number of levels; examples are
# grouped by word_count and each group is ranked by the complexity metric.
#   baseline                      no curriculum
#   curriculum, one per metric    METRICS (default: the four bzip2 metrics)
#   control: random groups        heuristic_fn=random, isolates training in
#                                 stages from the ordering itself
#   control: length only          morphology_replacement_none, an ordering by
#                                 sentence length (no compression)
# Each method is one Hydra sweep; runs land in outputs/<group>-seed<seed>-*.
#
# Usage: scripts/run_final_experiments.sh [extra Hydra overrides...]
#   SEEDS=1,2,3            seeds to run (default 1,2,3,4,5)
#   METRICS=a,b            complexity metrics to compare
#   INCLUDE_BASELINE=0     skip the baseline (e.g. when only adding metrics:
#                          curriculum-results reuses existing baselines)
#   INCLUDE_CONTROLS=0     skip the two control curricula
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-1,2,3,4,5}"
METRICS="${METRICS:-morphology_deletion_bzip2,syntactic_deletion_bzip2,pragmatic_deletion_bzip2,morphology_replacement_bzip2}"

methods=()
if [[ "${INCLUDE_BASELINE:-1}" == 1 ]]; then
  methods+=("curriculum_learning=false")
fi
methods+=("curriculum_learning=true heuristic_fn=word_count complexity_metric=${METRICS}")
if [[ "${INCLUDE_CONTROLS:-1}" == 1 ]]; then
  methods+=(
    "curriculum_learning=true heuristic_fn=random"
    "curriculum_learning=true heuristic_fn=word_count complexity_metric=morphology_replacement_none"
  )
fi

for method in "${methods[@]}"; do
  echo "=== ${method} (seeds ${SEEDS}) ==="
  # shellcheck disable=SC2086
  uv run curriculum-learning --multirun seed="${SEEDS}" ${method} "$@"
done

uv run curriculum-results --model neuralmind/bert-base-portuguese-cased
