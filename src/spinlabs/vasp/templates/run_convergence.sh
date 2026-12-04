#!/bin/sh
#SBATCH -A naiss2025-3-15
#SBATCH -J defect_conv
#SBATCH -N 2
#SBATCH --ntasks-per-node=128
#SBATCH -t 1:00:00
#SBATCH -p main
#SBATCH -a 0-4

# Step-size convergence runs: perturb POSCAR along a few phonon modes, each at several steps
# (both signs), into runs/<mode>_pert_<step>/. Packaged with `spinlabs package --conv`.
#
# This file holds only what belongs to one tree: the SLURM header and the config below.
# The loop itself (scripts/cluster/perturbation_runner.sh), the structure scripts and the
# spinlabs package come from the repo in SPINLABS_REPO. Submit with
#     sh run_convergence.sh [sbatch options]
# not plain sbatch: on the login node that runs spinlabs.vasp.submit from SPINLABS_REPO, which
# snapshots the repo at its current commit into .spinlabs-code/<commit>/ here, previews the job
# with that code ("unable to start simulations: <reason>" and nothing submitted if it refuses)
# and submits this file with it, so every task of the submission runs that one version even if
# the repo is pulled while the job runs. Changes to submitting live in that module, not here.
# create_perturbation_tree.py (or add_convergence_tree.py for an existing defect folder) places
# this file in a defect's convergence_test_<all|occup>/ folder and fills the config.

# ---- config (override via environment, e.g. DEFECT=NV_512 sh run_convergence.sh) ----
DEFECT=${DEFECT:-<defect>}
binary=${BINARY:-<vasp_binary>}
PHONON_PATH=${PHONON_PATH:-<path_to_phonon_data.npz>}
MODES=${MODES:-<modes>}  # 1-based mode numbers, e.g. "13 62 231 378"
PERTS=${PERTS:-<perts>}  # step sizes, each run at -p and +p, e.g. "0.025 0.05"; 2*step gives the forward second order
# normalized: every mode moved by the Cartesian length |step| (Angstrom); mass_weighted: by Q*e/sqrt(m)
# with Q = step (Angstrom*sqrt(amu)); unweighted: Q*e (the first NV_64 trees)
DISPLACEMENT=${DISPLACEMENT:-<displacement>}
# 1: keep each finished run's WAVECAR (e.g. HSE with vasp_gam, to restart later runs from it); 0: remove it with
# CHGCAR and CHG once the run has its ZFS block (the default; full-decont trees always keep theirs)
KEEP_WAVECAR=${KEEP_WAVECAR:-0}
SPINLABS_REPO=${SPINLABS_REPO:-<path_to_spinlabs_repo>}
# ------------------------------------------------------------------------------------------

ORDER=convergence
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
export PYTHONPATH DEFECT binary PHONON_PATH MODES PERTS DISPLACEMENT KEEP_WAVECAR SPINLABS_CODE
exec sh "$SPINLABS_CODE/$RUNNER" "$ORDER"
