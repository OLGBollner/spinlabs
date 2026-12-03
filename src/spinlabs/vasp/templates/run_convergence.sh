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
# not plain sbatch: that snapshots SPINLABS_REPO at its current commit into
# .spinlabs-code/<commit>/ here, runs the tree's setup check with it (spinlabs.vasp.verify:
# "unable to start simulations: <reason>" and nothing submitted if it fails) and submits this
# file with it, so every task of the submission runs that one version even if the repo is
# pulled while the job runs.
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
  # ---- submit (login node): snapshot the repo at its current commit, then sbatch this file ----
  case $SPINLABS_REPO in *'<'*) echo "FATAL: SPINLABS_REPO still has placeholder: '$SPINLABS_REPO'" >&2; exit 1 ;; esac
  command -v sbatch >/dev/null 2>&1 || { echo "FATAL: sbatch not found -- submit from a login node" >&2; exit 1; }
  commit=$(git -C "$SPINLABS_REPO" rev-parse --short=12 HEAD) \
    || { echo "FATAL: SPINLABS_REPO is not a git checkout: $SPINLABS_REPO" >&2; exit 1; }
  [ -z "$(git -C "$SPINLABS_REPO" status --porcelain --untracked-files=no -- src scripts/cluster)" ] \
    || echo "WARNING: $SPINLABS_REPO has uncommitted changes in src/ or scripts/cluster/; the job runs commit $commit without them" >&2
  code="$(pwd)/.spinlabs-code/$commit"
  if [ ! -f "$code/$RUNNER" ]; then
    mkdir -p "$code.tmp.$$"
    git -C "$SPINLABS_REPO" archive "$commit" src scripts/cluster | tar -x -C "$code.tmp.$$" \
      || { rm -rf "$code.tmp.$$"; echo "FATAL: could not snapshot $SPINLABS_REPO at $commit" >&2; exit 1; }
    mv "$code.tmp.$$" "$code" 2>/dev/null || rm -rf "$code.tmp.$$"  # another submission made it meanwhile
  fi
  [ -f "$code/$RUNNER" ] || { echo "FATAL: commit $commit of $SPINLABS_REPO has no $RUNNER -- update the checkout (git pull)" >&2; exit 1; }
  # the setup check (spinlabs.vasp.verify.submit_check) with the snapshotted code: nothing is submitted unless it passes
  PYTHONPATH="$code/src${PYTHONPATH:+:$PYTHONPATH}" python -c "import spinlabs.vasp.verify" >/dev/null 2>&1 || {
    echo "unable to start simulations: python cannot import spinlabs.vasp.verify from $code/src for the setup check (activate the conda env first)" >&2
    exit 1
  }
  PYTHONPATH="$code/src${PYTHONPATH:+:$PYTHONPATH}" python -m spinlabs.vasp.verify --submit-check "$(basename "$0")" || exit 1
  echo "Submitting $ORDER with spinlabs commit $commit (snapshot $code)"
  exec sbatch --export=ALL,SPINLABS_CODE="$code" "$@" "$0"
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
