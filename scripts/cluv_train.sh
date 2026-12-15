#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# pi0.5 training through cluv, on whichever cluster and allocation starts it first:
#   cluv submit first scripts/cluv_train.sh [sbatch flags] -- CONFIG EXP_NAME [train.py flags]
# Each cluster holds the data in $SCRATCH/rena-data (the LeRobot dataset in lerobot_home, openpi's cache with pi05_base
# and the tokenizer in openpi_cache) and the checkpoints in $SCRATCH/openpi-checkpoints. The job shards the model over
# all the GPUs it got, resumes its own checkpoints, so `cluv submit --chunking` can split it into short jobs, and writes
# the config's norm stats first, from whichever dataset the config names.
set -euo pipefail
config=$1 exp=$2
shift 2
# Run the commit cluv submitted (GIT_COMMIT), from its own worktree: the shared clone follows whichever branch the
# latest launch checked out, which a later chunk or requeue of this job would otherwise run.
if [ -n "${GIT_COMMIT:-}" ]; then
    clone=$PWD
    pinned=$SCRATCH/repos/openpi-commits/$GIT_COMMIT
    mkdir -p "${pinned%/*}"
    flock "$clone/.git/cluv-pin.lock" bash -c \
        '[ -d "$2" ] || git -C "$1" worktree add -q --detach "$2" "$3"' _ "$clone" "$pinned" "$GIT_COMMIT"
    cd "$pinned"
    export UV_PROJECT_ENVIRONMENT=$clone/.venv
    echo "running $GIT_COMMIT from $pinned"
fi
# Python maps the venv's libraries (about 6 GB) page by page, which a busy Lustre serves at tens of KB/s: up to an hour
# of imports a job. Each job unpacks a tarball of the venv to node-local disk instead, one sequential read. The tarball
# is named by the installed files' hashes, so a sync that changes the venv builds a new one.
venv=${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}
key=$(cat "$venv"/lib/python3*/site-packages/*.dist-info/RECORD | md5sum | cut -c1-12)
tarball=$SCRATCH/venv-cache/openpi-$key.tar
mkdir -p "${tarball%/*}"
flock "${tarball%/*}/.lock" bash -c \
    '[ -f "$2" ] || { tar -cf "$2.part" -C "$1" . && rm -f "${2%/*}"/openpi-*.tar && mv "$2.part" "$2"; }' _ "$venv" "$tarball"
mkdir -p "$SLURM_TMPDIR/venv"
tar -xf "$tarball" -C "$SLURM_TMPDIR/venv"
export UV_PROJECT_ENVIRONMENT=$SLURM_TMPDIR/venv
data=$SCRATCH/rena-data
ckpt=$SCRATCH/openpi-checkpoints
export HF_LEROBOT_HOME=$data/lerobot_home OPENPI_DATA_HOME=$data/openpi_cache HF_HOME=$data/hf_cache
# this checkout's openpi ahead of the venv's editable install, which points at the clone, and the prompt sampler and
# task grammar the rena configs train with, pinned in deps/ (scripts/bump_rena_dep.sh)
export PYTHONPATH=$PWD/src:$PWD/packages/openpi-client/src:$PWD/third_party/autolabel-prompts/src:$PWD/third_party/rena-task-grammar/src
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 PYTHONUNBUFFERED=1
module load ffmpeg 2>/dev/null || true # the video decoder's libraries, on the DRAC clusters
py=(uv run --no-sync python)

# Some Fir nodes have GPUs that CUDA cannot open (2026-11-23): stop within a minute, so the next chunk resumes elsewhere.
"${py[@]}" -c "import jax; jax.devices('gpu')" || { echo "CUDA cannot open the GPUs on $(hostname -s)"; exit 1; }
"${py[@]}" scripts/compute_rena_norm_stats.py --config-name "$config"
resume=()
if ls "$ckpt/$config/$exp" 2>/dev/null | grep -qE '^[0-9]+$'; then
    resume=(--resume)
elif [ -d "$ckpt/$config/$exp" ]; then
    resume=(--overwrite) # a run requeued before its first checkpoint left only its folder
fi
gpus=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec "${py[@]}" scripts/train.py "$config" --exp-name="$exp" --fsdp-devices="$gpus" --checkpoint-base-dir="$ckpt" \
    "${resume[@]}" "$@"
