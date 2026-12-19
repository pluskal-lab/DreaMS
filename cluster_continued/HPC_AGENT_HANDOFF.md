# HPC agent handoff

This guide is for an agent helping a user run a separate project on a university or research HPC cluster. Adapt it to the cluster's documentation, the user's instructions, and the project's own files. Commands below are templates; replace placeholders before using them.

## Working agreement

- Establish whether the agent has authorized direct access or whether the user operates the cluster manually. If access is manual, provide copyable commands and interpret the output the user shares. Do not assume a command was run or a job succeeded.
- Confirm the account, host, project and scratch paths, permitted datasets, and intended output location before commands that depend on them. Never request passwords or authentication codes in chat.
- Prepare scripts locally for review before asking the user to transfer or submit them. Get explicit user agreement before submitting, cancelling, or modifying jobs, unless the user has already authorized that action. Respect any tighter project-specific constraints.
- Keep new runs in clearly named output directories. Avoid overwriting or deleting existing inputs, outputs, checkpoints, or temporary files without explicit authorization. Inspect a failed job and confirm its state before cleanup.
- Report job IDs, output paths, resource requests, execution state, and any limits on the results. Distinguish tested behavior from unverified assumptions.

## Login and shell context

On the user's local computer:

```bash
ssh USERNAME@LOGIN_HOST
```

A prompt on the cluster means commands execute there; `$HOME` then refers to the cluster home directory, not the local computer. Run `pwd` and `hostname` when the location is unclear. `exit` returns to the local shell. Do not place substantial computations on the login node; use the scheduler or an approved interactive allocation according to cluster policy.

For an interactive allocation, check the site documentation for the appropriate `salloc` or `srun` command, partition, limits, and whether GPU access is supported. Do not guess site-specific resource flags.

## Moving files

Run `scp` or `rsync` on the local computer unless the cluster's documentation specifies otherwise. Quote paths containing spaces. Replace each placeholder with the real location.

Copy a local file to the cluster:

```bash
scp "LOCAL_FILE" USERNAME@LOGIN_HOST:REMOTE_PATH
```

Copy a cluster file to the local computer:

```bash
scp USERNAME@LOGIN_HOST:REMOTE_FILE "LOCAL_DESTINATION"
```

For large files or resumable directory transfers, consider `rsync` if available and permitted:

```bash
rsync -avP "LOCAL_PATH" USERNAME@LOGIN_HOST:REMOTE_DESTINATION
```

Check the transfer completed, compare file sizes or checksums when needed, and confirm the destination before running jobs. Large files may require a dedicated transfer node or a site-specific data-transfer service. Avoid copying secrets or restricted datasets into unapproved locations.

## Environment and dependencies

1. Read the project's setup instructions and cluster documentation. Record the working directory, module versions, environment location, and relevant input and output paths.
2. Use the site's module system if applicable (for example, `module avail` and `module load MODULE_NAME`). Activate the project environment using its documented command. Shell environment variables and activations generally need to be restored after reconnecting; do not assume they persist across sessions.
3. Check available disk space and quotas before downloading dependencies or producing large outputs. Confirm relevant package versions and GPU availability inside an appropriate allocation when needed. A login-node GPU check may not represent a compute node.
4. Avoid changing shared environments or installing packages without understanding the project's requirements. Preserve version information for reproducibility.

## Slurm workflow

First check that the cluster uses Slurm and consult its documentation for partitions, account or allocation flags, memory units, wall-time limits, and GPU syntax. Estimate resources from the actual workload or prior jobs; label initial estimates as unverified.

Example template, to adapt and review before submission:

```bash
#!/bin/bash
#SBATCH --job-name=PROJECT_JOB
#SBATCH --partition=PARTITION
#SBATCH --cpus-per-task=CPU_COUNT
#SBATCH --mem=MEMORY
#SBATCH --time=HH:MM:SS
#SBATCH --output=logs/PROJECT_JOB-%j.out
#SBATCH --error=logs/PROJECT_JOB-%j.err

set -euo pipefail
cd /path/to/project
# Load required modules and activate the environment here.
# Run the project's command here.
```

Create the log directory before submission if it does not exist. Add site-required account and GPU options only after checking the cluster's documentation. Ensure inputs exist and outputs will not overwrite prior results. Submit only when authorized:

```bash
sbatch job.slurm
```

Record the returned job ID. Common inspection commands (availability and fields vary by site):

```bash
squeue -u USERNAME
squeue -j JOB_ID
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
scontrol show job JOB_ID
```

Inspect the output and error logs with `tail`, for example:

```bash
tail -n 50 logs/PROJECT_JOB-JOB_ID.out
```

A job can be pending, running, completed, failed, cancelled, timed out, or out of memory. Confirm the scheduler's final state and exit code, inspect logs, and verify expected outputs; a produced file alone does not prove success. Resource accounting can lag and memory values may differ by job step. Record exceptions, partial output, and cleanup failures separately.

For sequential jobs, Slurm can use `--dependency=afterok:JOB_ID` where supported, but confirm the relevant job state and the site's dependency behavior first. For arrays, check each task's status rather than relying only on the parent. Do not cancel or resubmit work without authorization and a clear understanding of the impact.

## Results and handoff

- Validate outputs against expected dimensions, counts, schema, and basic numerical checks appropriate to the task. Keep scientific interpretation separate from software checks.
- Copy back only the artifacts needed for review, along with logs, configuration, and provenance where useful. Confirm destination and completeness.
- Give the next agent a concise record of commands or scripts used, input and output locations, job IDs and states, resource usage when known, checks performed, unresolved failures, and the next authorized action. Flag site-specific assumptions and any work the user must perform manually.
