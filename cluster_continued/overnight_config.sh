# Dedicated warm-start experiment under the configured cluster project directory.
: "${DREAMS_RUN_ROOT:?Export DREAMS_RUN_ROOT to the absolute cluster project directory}"
export DREAMS_RUN_ROOT
REPO=$DREAMS_RUN_ROOT/DreaMS
DATASET=$DREAMS_RUN_ROOT/inputs/GeMS_A10.hdf5
INITIAL_CKPT=$DREAMS_RUN_ROOT/inputs/ssl_model.ckpt
OUT=$DREAMS_RUN_ROOT/experiment
CONDA_ENV=$DREAMS_RUN_ROOT/conda-env
CONDA_MODULE=miniforge/25.3.0
GPUS=1
BATCH_SIZE=16
MAX_STEPS=1000
CHECKPOINT_EVERY=100
LR=0.00001
WARMUP_STEPS=100
SEED=3402
WORKERS=0
EVAL_BATCHES=100
