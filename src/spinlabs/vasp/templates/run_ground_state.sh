#!/bin/sh
#SBATCH -A naiss2025-3-15
#SBATCH -J defect_ground_state
#SBATCH -N 2
#SBATCH --ntasks-per-node=128
#SBATCH -t 2:30:00
#SBATCH -p main

# A defect's unperturbed ground-state ZFS run, in this folder. In <defect>/ZFS_AO or ZFS_UO: one
# self-consistent ZFS run of the INCAR. In <defect>/ZFS_full (the full spin decontamination): the SCF
# that writes the WAVECAR, then the ALGO=None ZFS of every spin sublevel in its ms_*/ subfolder from
# ../WAVECAR. One job, no array; submit it on its own. A rerun skips what is done.
#
# This file holds only what belongs to one tree: the SLURM header and the config below.
# The loop itself (scripts/cluster/perturbation_runner.sh), the structure scripts and the
# spinlabs package come from the repo in SPINLABS_REPO. Submit with
#     sh run_ground_state.sh [sbatch options]
# not plain sbatch: on the login node that runs spinlabs.vasp.submit from SPINLABS_REPO, which
# snapshots the repo at its current commit into .spinlabs-code/<commit>/ here, previews the job
# with that code ("unable to start simulations: <reason>" and nothing submitted if it refuses)
# and submits this file with it, so every task of the submission runs that one version even if
# the repo is pulled while the job runs. Changes to submitting live in that module, not here.
# spinlabs init zfs (and create_perturbation_tree.py --full-decont for ZFS_full) places this file next
# to the run's input and fills the config (or set it by hand / export the variables before submitting).

# ---- config (override via environment, e.g. BINARY=/path/vasp_std sh run_ground_state.sh) ----
DEFECT=${DEFECT:-<defect>}
binary=${BINARY:-<vasp_binary>}
SPINLABS_REPO=${SPINLABS_REPO:-<path_to_spinlabs_repo>}
# ------------------------------------------------------------------------------------------

ORDER=ground_state
RUNNER=scripts/cluster/perturbation_runner.sh

if [ -z "${SLURM_JOB_ID:-}" ]; then
  # ---- submit (login node): spinlabs.vasp.submit, from SPINLABS_REPO, does it all: snapshot the repo at its
  # current commit, preview the job with that code (the setup check), then sbatch this file ----
  case $SPINLABS_REPO in *'<'*) echo "unable to start simulations: SPINLABS_REPO still has its placeholder: '$SPINLABS_REPO'" >&2; exit 1 ;; esac
  PYTHONPATH="$SPINLABS_REPO/src${PYTHONPATH:+:$PYTHONPATH}" python -c "import spinlabs.vasp.submit" >/dev/null 2>&1 || {
    echo "unable to start simulations: python cannot import spinlabs.vasp.submit from $SPINLABS_REPO/src (activate the conda env first)" >&2
    exit 1
  }
  PYTHONPATH="$SPINLABS_REPO/src${PYTHONPATH:+:$PYTHONPATH}" exec python -m spinlabs.vasp.submit --repo "$SPINLABS_REPO" "$0" "$@"
fi

# ---- job (started by SLURM): run the loop from the snapshot this submission made ----
if [ -z "${SPINLABS_CODE:-}" ] || [ ! -f "$SPINLABS_CODE/$RUNNER" ]; then
  echo "FATAL (task ${SLURM_ARRAY_TASK_ID:-?}): no code snapshot for this job -- submit with: sh $0 (not sbatch $0)" >&2
  exit 1
fi
ml PDC/26.03
ml miniconda3
source activate /cfs/klemming/projects/supr/adaq/obollner/conda-dirs/envs/sim-env || {
  echo "FATAL: failed to activate conda env -- aborting before any VASP run" >&2
  exit 1
}
PYTHONPATH="$SPINLABS_CODE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH DEFECT binary SPINLABS_CODE
exec sh "$SPINLABS_CODE/$RUNNER" "$ORDER"
