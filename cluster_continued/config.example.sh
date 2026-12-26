# Copy to an absolute path and edit. Use paths visible to compute nodes.
REPO=/absolute/path/to/DreaMS
DATASET=/absolute/path/to/GeMS_A10.hdf5
INITIAL_CKPT=/absolute/path/to/ssl_model.ckpt
OUT=/absolute/path/to/experiment
CONDA_ENV=dreams
CONDA_MODULE=      # optional Tufts module name, e.g. the installed miniforge module
# Must match the sbatch --gpus and --ntasks options.
GPUS=1
BATCH_SIZE=16       # per GPU; reduce if GPU memory is insufficient
MAX_STEPS=1000      # same for all 3 conditions; pick after benchmarking
CHECKPOINT_EVERY=100
LR=0.00001          # starting choice for continuation; same for all conditions
WARMUP_STEPS=100
SEED=3402
WORKERS=0
EVAL_BATCHES=100    # fixed first validation batches; 0 evaluates all
