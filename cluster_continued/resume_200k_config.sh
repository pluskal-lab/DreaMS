# Extend the two primary arms using the original 50k settings and fixed benchmarks.
: "${DREAMS_RUN_ROOT:?Export DREAMS_RUN_ROOT to the absolute cluster project directory}"
export DREAMS_RUN_ROOT
SCRATCH_50K_RUN=$DREAMS_RUN_ROOT/experiment_scratch50k
source "$SCRATCH_50K_RUN/provenance/config.sh"
OUT=$DREAMS_RUN_ROOT/experiment_scratch200k
REUSE_PREPARED_FROM=$SCRATCH_50K_RUN
RESUME_INPUT_DIR=$OUT/resume_inputs
RESUME_START_STEP=50000
MAX_STEPS=200000
EMBED_PAIRS_DIR=$SCRATCH_50K_RUN/followup_50k
EMBED_RESULTS_DIR=$OUT
EVAL_EXPECTED_STEP=$MAX_STEPS
