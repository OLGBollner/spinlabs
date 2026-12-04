# Cluster run scripts

## A new defect

```bash
spinlabs init tree NV_64 <inputs>     # NV_64/relax/ (POSCAR, INCAR, KPOINTS, POTCAR; add the job script),
                                      # NV_64/data/ (<inputs>/data/ + phonopy/phonon files), ZFS_AO/, ZFS_UO/
# ... run the relaxation in NV_64/relax ...
spinlabs init zfs NV_64/relax --method all        # ZFS_AO: the ZFS run with the EIGENVAL occupations
spinlabs init zfs NV_64/relax --method unpaired   # ZFS_UO: only the unpaired orbitals occupied
spinlabs init zfs NV_64/relax --method decont     # ZFS_full: SCF + one ALGO=None run per spin sublevel
spinlabs init convergence NV_64 --pert 0.025      # pick convergence modes, show them, ask, then build
                                                  # convergence_test_AO/ and convergence_test_UO/
spinlabs init pert NV_64 --pert 0.025             # the perturbation trees first_order/ and second_order/
                                                  # (pert_0.025/AO, UO; --method decont: full_decont)
```

`spinlabs init convergence` symmetrizes the phonons (as for the trees), then picks `-n` (default 6)
varied modes: the most localized (largest IPR), the lowest- and highest-frequency, the mode of each
irrep nearest the defect (P_2bond), the most bulk-like (smallest IPR) and the most defect-centred,
filling the rest by the widest gap in (frequency, log IPR, P_2bond). It prints each with its mode
number, frequency, irrep, IPR, P_2bond, <r> and why it was picked, then asks
`create convergence runs of modes? [Y/n]:` (`-y` skips the question; `--modes` runs given modes
instead). `--method` takes all, unpaired and/or decont (default all unpaired); the step defaults to
that of the defect's trees and the displacement to theirs (normalized without trees).

Each ground-state folder gets `run_ground_state.sh` (submit with `sh run_ground_state.sh`): ZFS_AO and
ZFS_UO are one self-consistent ZFS run (ALGO from the relaxation, NSW = 0, IBRION = -1, ISYM = 0,
LDMATRIX), ZFS_full the SCF, WAVECAR alignment and sublevel runs. The methods are AO (all orbitals),
UO (unpaired orbitals, spin-corrected) and full_decont; `--method` takes all/AO, unpaired/UO, decont.

### HSE06

HSE06 runs live beside the PBE ones, in folders named by the method's label and `_HSE`:

| method | ground state | trees (`<order>/pert_<p>/`) | convergence |
|---|---|---|---|
| AO | `ZFS_AO_HSE` | `AO_HSE` | `convergence_test_AO_HSE` |
| UO | `ZFS_UO_HSE` | `UO_HSE` | `convergence_test_UO_HSE` |
| full decont | `ZFS_FD_HSE` | `FD_HSE` | `convergence_test_FD_HSE` |

```bash
spinlabs init zfs NV_64/relax --method all --hse          # ZFS_AO_HSE (likewise unpaired, decont)
spinlabs init pert NV_64 --pert 0.05 --hse                # first_order/pert_0.05/AO_HSE, UO_HSE, ...
spinlabs init convergence NV_64 --pert 0.05 --hse         # convergence_test_AO_HSE, convergence_test_UO_HSE
```

`spinlabs init zfs ... --hse` writes the hybrid-functional tags into the ground-state INCAR (any
`--method`): LHFCALC = .TRUE., HFSCREEN = 0.2, AEXX = 0.25, AGGAX = 0.75, AGGAC = 1.00, LASPH = .TRUE.,
ALGO = All, PREC = Accurate, PRECFOCK = Fast and NCORE = 1 (a tag the INCAR has is changed in place).
NBANDS is fitted after them: with NCORE = 1 every MPI rank is a band group, so NBANDS goes up to a
multiple of the job's ranks and the occupations list the extra bands as empty. `init pert --hse` and
`init convergence --hse` build the HSE06 trees from those folders (and stop if a source INCAR is not a
hybrid one); the full-decont HSE06 trees take their input from `ZFS_FD_HSE` itself (made by
`init zfs --method decont --hse`), so no ZFS_full is built for them. Everything else is as for PBE: the
trees copy the ground state's INCAR, and the runs start from its CHGCAR. Their job scripts get
`KEEP_WAVECAR=${KEEP_WAVECAR:-1}`: each finished run keeps its WAVECAR. The run checks compare an
HSE06 run with its HSE06 ground state. Run with a Gamma-only build, e.g. `--vasp-binary .../vasp_gam`;
it gives correct D tensors with NCORE = 1 (the setup check warns about a gamma-only build only for
NCORE > 1, issue 33).

`spinlabs package` finds the HSE06 trees and convergence folders by their `_HSE` names and packages them
apart from the PBE ones: into `<defect>_<cell>/pert_<p>/<label>_HSE/` (files `..._raw_zfs_data_AO_HSE_12d.npz`),
d0 and settings from `ZFS_<label>_HSE`, the functional recorded in the file and in the registry (HSE06).
A folder whose INCAR contradicts its name (hybrid in a PBE folder, or the reverse) is not packaged.
`--functional pbe|hse` packages one of the two; registry lookups (`find_packaged`, `find_convergence`) return
PBE packages unless asked for HSE06.

## Perturbation runs

ZFS perturbation runs on SLURM. Each tree folder (e.g. `first_order/pert_0.025/AO/`,
with `input/` next to it) holds a job script made from the templates in
`src/spinlabs/vasp/templates/` (`run_perturbation_first_order.sh` / `_second_order.sh`, and
`run_convergence.sh` for the step-size convergence folders). The job script holds only the
tree's `#SBATCH` header and config (`DEFECT`, `BINARY`, `PHONON_PATH`, `PERT`, `DISPLACEMENT`,
`PAIR_MODE`, `SPINLABS_REPO`; convergence: `MODES` and `PERTS`, step sizes each run at -p and +p, instead of `PERT`).
Submit it with

```bash
sh run_perturbation_first_order.sh [sbatch options]
```

which runs `python -m spinlabs.vasp.submit` from `SPINLABS_REPO/src` on the login node (so the
conda env with spinlabs must be active there). That module snapshots `SPINLABS_REPO` at its current
commit into `.spinlabs-code/<commit>/`, previews the job with the snapshot's code (for a tree: the
setup check of `verify_perturbation_setup.py`) and only then submits the script; every task then
runs `perturbation_runner.sh` and the helper scripts below from that snapshot. A refusal prints
`unable to start simulations: <reason>` and submits nothing; warnings (and notes, e.g. a repeated
INCAR tag) are printed and need a `y` to submit. The job script only makes that one call, so a
change to submitting or to the preview is a change in `src/spinlabs/vasp/submit.py` and reaches
every tree whose script makes it, with no script update.

`DISPLACEMENT` is how the step `PERT` moves the atoms along mode k (u = e/sqrt(m)):

- `normalized` (new trees): step * u/|u|, the same Cartesian length `PERT` (Angstrom) for every
  mode; the analysis uses each mode's normal coordinate step * n_k, n_k = 1/|u_k|.
- `mass_weighted`: Q*e/sqrt(m) with Q = `PERT` (Angstrom*sqrt(amu)); trees made before
  `DISPLACEMENT` (their scripts say `MASS_WEIGHTED=1` or nothing).
- `unweighted`: Q*e, the first NV_64 trees (`MASS_WEIGHTED=0`).

- `perturbation_runner.sh`: the loop. First order perturbs along single modes
  (`create_phonon_struct.py`, run dirs `runs/<mode>`), second order along mode pairs
  (`create_combined_phonon_struct.py`, `runs/<i>_<j>`; `PAIR_MODE=diag` the pairs (i, i),
  `PAIR_MODE=all` every pair i <= j, nearest in frequency first from `get_n_modes.py --pairs`, as
  only pairs within about the broadening of each other feed the two-phonon rate and a tree stopped
  part-way should hold those), convergence each of `MODES` at -p and
  +p for each size p in `PERTS` (`runs/<mode>_pert_<step>`; a sign, a repeat or 0 in `PERTS`
  is dropped, so older signed lists run the same steps). A run dir is finished when it has
  `.done`, written by the task that finished it once its OUTCAR has the spin-spin ZFS block
  (that task alone reads the OUTCAR, and checks it with `check_run.py`); finished dirs are
  skipped, so restarts resume where they stopped. Run dirs from before `.done` (no `.done`, no
  `.attempted`) have their OUTCAR checked once and get `.done` if complete. Each array task
  first runs its own share (run index mod array size), then takes the other tasks' runs that
  are still free, so no task idles while others have work left; a run directory's `.lock`
  keeps two tasks out of it, and its `.attempted` (the array job id) stops the other tasks of
  the same submission from retrying a run that failed. A task stops, starting nothing more, when
  squeue says its job no longer runs (past its time limit the batch shell is not always signalled,
  while every srun is refused) or has less time left than the longest run the task has done so
  far (`RUN_SECONDS` in the submitting shell sets a first estimate, e.g.
  `RUN_SECONDS=150 sh run_perturbation_first_order.sh`). An unfinished run restarts from its own
  CHGCAR when VASP left a complete one (`python -m spinlabs.vasp.restart CHGCAR INCAR`: every
  block whole, with the magnetization density a spin-polarized INCAR implies), else from
  the input's; a restart from its own density that crashes drops it for the next attempt.
- `create_perturbation_tree.py` (or `spinlabs init pert`, the same with `--method` and `--hse`): build
  ready-to-go trees (`first_order`/`second_order` x `AO`/`UO` x steps) from `<defect>/ZFS_AO` and `<defect>/ZFS_UO`,
  plus the convergence folders `convergence_test_AO/` and `convergence_test_UO/`. Defects set up
  before the rename keep their `ZFS_hyp`/`ZFS_occup`, `all_bands/`/`defect_band_approx/` and
  `convergence_test_all/occup` folders: those are found and used where they are.
  `--pert` (the step) is required; `--displacement` defaults to `normalized`;
  `--central` builds first-order trees at +p and -p and no second-order tree, for central
  differences (package them with `spinlabs package --central`);
  `--conv-modes` picks the convergence modes (or `--no-convergence`), `--conv-perts` their
  step sizes (default p/2, p, 2p and 4p for each step p, 4p being the 2Q helper of 2p; each run at
  both signs). The generated script gets
  `#SBATCH -J <defect>_<order>_<basis>` and a time limit / array size from the reference
  OUTCAR's wall time x tasks / `--array-jobs`; `--max-hours` caps the per-job limit.
- `create_perturbation_tree.py --full-decont`: trees for the full spin decontamination
  (Biktagirov) instead, one basis `full_decont/` from `ZFS_AO` (and `convergence_test_decont/`).
  Its `input/INCAR` is the SCF of the ms=S state with `LWAVE = .TRUE.` and `LDMATRIX = .FALSE.`;
  `input/sublevels/<name>/` is one ALGO=None ZFS run per spin sublevel: `ms_<S>` (the
  ZFS_AO occupations) and, for each of the 2S unpaired bands k (occupied up, empty down),
  `ms_<S-1>_<k>`: k's electron moved to the down channel, NUPDOWN = 2S-2 (NV: `ms_1`,
  `ms_0_127`, `ms_0_128`). The runner sees `input/sublevels/` and does, per run directory:
  1. perturb the structure, 2. the SCF (`.scf_done` once converged, from the OSZICAR),
  2b. the unpaired down-spin orbitals (the NV e pair, degenerate or split by the displacement;
  the bands occupied up and empty down in the SCF's EIGENVAL) rotated onto the up-spin ones in
  its WAVECAR (`python -m spinlabs.vasp.wavecar align .`, `.wavecar_aligned`; each channel picks
  its own basis or order of the pair, and a spin flip must land in the orbital it left;
  a vasp_gam WAVECAR, real orbitals on half the plane-wave sphere, is aligned with its own real
  overlaps and a real rotation; a run whose channels cannot be matched, or whose WAVECAR is
  neither vasp_std nor vasp_gam, gets a CHECK file and no sublevel runs),
  3. a subfolder per sublevel with the run's POSCAR/KPOINTS/POTCAR, `WAVECAR -> ../WAVECAR` and
  its INCAR, written just before from the run's SCF INCAR (`python -m spinlabs.vasp.sublevels`):
  a setting changed in `input/INCAR` reaches every sublevel, with the sublevel's own settings
  (ALGO=None, ISTART=1, its NUPDOWN and occupations, LDMATRIX, LWAVE off) set over it; a sublevel
  the SCF occupations no longer give is not run (CHECK), 4. VASP there; a sublevel gets
  `.done` with its ZFS block, the run directory once all have it. WAVECAR is kept; CHGCAR/CHG
  go. A restart reuses a finished SCF and runs only the sublevels left. The unperturbed ground
  state goes through the same steps once per defect in `<defect>/ZFS_full/` (next to `ZFS_AO/`),
  filled at creation: the SCF input (INCAR, POSCAR, KPOINTS, POTCAR, CHGCAR from ZFS_AO), one
  `ms_*/` folder per sublevel (its INCAR rewritten from `ZFS_full/INCAR` before it runs: edit the
  SCF INCAR, the sublevels follow) and `run_ground_state.sh`. Submit it on its own from there with
  `sh run_ground_state.sh` (one job, the runner's `ground_state` mode); the trees' jobs do not
  run it. A rerun skips a finished SCF and sublevels. Unlike the runs, it keeps its CHGCAR.
  `spinlabs package` (method `decont`, picked by default when the trees exist) writes one npz
  per spin sublevel into one folder, `data/<defect>_<cell>/pert_<p>/full_decont/<date>/`, each
  with a `spin_sublevel` key and its ground state from `ZFS_full/<sublevel>`; only runs with a
  ZFS tensor in every sublevel go in. `spinlabs package --conv` does the same for
  `convergence_test_decont/` (`data/<defect>_<cell>/full_decont/<date>/`). Each set is one dataset
  of method `decont` (calc_method `full_decont`): `--query`/`--latest` and `spinlabs list` find its
  folder, and loading it (`RawZFSData.load`, `load_convergence`) combines the sublevels into the
  decontaminated D (`RawZFSData.decontaminated`), so `spinlabs run` and `plot` take
  `--method decont` like `all`/`unpaired`. The per-sublevel files stay, with
  `spinlabs.decont.load_sublevel_set` / `load_conv_sublevel_set` and
  `spinlabs.registry.find_sublevel_sets` for the raw sublevels.
- `spinlabs update <defect> --set EDIFF=1E-7 ISYM=0 [--dry-run] [--yes] [--skip-done]`: set INCAR
  tags in every INCAR under a folder (ZFS_*, the trees' input/ and input/sublevels/*/, ZFS_full and
  its ms_*/, runs/*), leaving out .spinlabs-code/ snapshots and data/. A tag is replaced where set
  (inline comments kept) and appended where missing; a summary per tag (old -> new) comes first.
  Only tags that must agree across all runs are allowed (accuracy, symmetry, parallelization);
  occupation/spin, run-control and system-size tags are refused with the reason. Finished runs
  (.done) are flagged, since their results keep the old value; --skip-done leaves them out.
- `add_convergence_tree.py`: add the convergence folders to an existing defect folder
  (`--modes`, and `--steps` or `--pert`); the displacement and VASP binary default to the
  ones its trees use. `spinlabs init convergence` does the same and picks the modes for you.
- `update_tree_scripts.sh`: put the current templates into existing trees and convergence
  folders, keeping each script's `#SBATCH` lines, config and displacement (an older
  convergence script becomes `run_convergence.sh`), and copy in the current
  `verify_perturbation_setup.py`.
- `verify_perturbation_setup.py` (in each tree, from the templates): checks the INCAR and job
  script, then prints `x/N runs done` (a run is done when its folder has `.done`), why each other
  run did not finish (from the tree's `slurm-*.out` logs: time limit or another SLURM cancel,
  VASP exit code, unconverged SCF, failed structure or displacement check, not started; see
  `spinlabs.vasp.slurm_logs`; `spinlabs package` lists the same per tree) and offers to
  set the script's `-t` for the runs left: ceil(left / array tasks) x the median wall time of
  the finished runs x 1.2, keeping the array size (smaller only when fewer runs are left than
  tasks). The logic is `spinlabs.vasp.verify.main`, so a tree's copy stays current.
- `get_n_modes.py`: the modes a tree runs (`spinlabs.vasp.modes`).

The scripts are tested in their own suite, `pytest scripts/tests` (plain `pytest` runs
only the spinlabs package tests).
