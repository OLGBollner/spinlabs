"""CLI commands ``spinlabs init tree``, ``init zfs``, ``init pert`` and ``init convergence``: set up a new defect
(spinlabs.vasp.init), its perturbation trees and its step-size convergence runs (spinlabs.vasp.mode_selection,
spinlabs.vasp.trees). ``--hse`` builds the HSE06 folders, named <...>_HSE (spinlabs.methods.HSE_SUFFIX)."""

import argparse

from spinlabs.cli import add_verbosity_args
from spinlabs.methods import CLI_CHOICES, METHODS, RELAX_DIR, folder_names, normalize_calc_method
from spinlabs.utils import resolve_path
from spinlabs.vasp.mode_selection import DEFAULT_N_MODES
from spinlabs.vasp.structures import add_displacement_args, displacement_from_args


_AO, _UO, _FD = METHODS["AO"], METHODS["UO"], METHODS["full_decont"]  # folder names in the help texts


def build_init_parser(subparsers) -> None:
    tree = subparsers.add_parser(
        "tree",
        help=f"Create a defect folder: {RELAX_DIR}/ from the inputs, data/ (phonon files), {_AO.ground_state}/ and "
        f"{_UO.ground_state}/",
    )
    tree.add_argument("defect", help="defect folder name, e.g. NV_64 (defect name and cell size)")
    tree.add_argument(
        "inputs", type=resolve_path,
        help="folder with POSCAR (or structure.vasp), INCAR, KPOINTS and POTCAR, searched recursively; its data/ "
        "and phonopy/phonon files go to data/",
    )
    tree.add_argument("-o", "--output", type=resolve_path, default=resolve_path("."), help="where to create <defect>/ (default: .)")
    tree.add_argument("--force", action="store_true", help="replace an existing <defect>/")
    add_verbosity_args(tree)
    tree.set_defaults(func=_run_tree)

    zfs = subparsers.add_parser(
        "zfs",
        help=f"Fill a ground-state ZFS folder ({folder_names('ground_state')}) from a finished relaxation",
    )
    zfs.add_argument("relax", type=resolve_path, help="the finished relaxation (CONTCAR, CHGCAR, EIGENVAL, INCAR, ...)")
    zfs.add_argument(
        "--method", choices=CLI_CHOICES, default="all",
        help=f"all/AO: {_AO.ground_state} with the full occupations; unpaired/UO: {_UO.ground_state} with only the "
        f"unpaired orbitals occupied; decont: {_FD.ground_state}, the full spin decontamination (SCF + one ALGO=None "
        "run per spin "
        "sublevel). Default: all",
    )
    zfs.add_argument("--vasp-binary", type=resolve_path, default=None, help="VASP binary for run_ground_state.sh")
    zfs.add_argument("--max-hours", type=float, default=None, help="cap on the job's time limit in hours")
    zfs.add_argument("--force", action="store_true", help="refill a folder that was already filled")
    zfs.add_argument(
        "--set", nargs="+", default=None, metavar="TAG=VALUE",
        help="INCAR tags for the ground-state run, e.g. --set NCORE=8 NSIM=4; set before NBANDS is fitted to the "
        "job's band groups, so DOCCUP/DOCCDO and the spin sublevels' FERWE/FERDO follow. The tags spinlabs update "
        "allows (accuracy, convergence, parallelization); they win over --hse's. The trees copy them",
    )
    zfs.add_argument(
        "--hse", action="store_true",
        help=f"HSE06: fill {_AO.hse_ground_state}, {_UO.hse_ground_state} or {_FD.hse_ground_state} instead (beside "
        "the PBE folder) with the "
        "hybrid-functional tags in the INCAR (LHFCALC, HFSCREEN = 0.2, AEXX, AGGAX, AGGAC, LASPH, ALGO = All, "
        "PREC = Accurate, PRECFOCK = Fast, NCORE = 1); the HSE06 trees (init pert/convergence --hse) copy them "
        "and keep each run's WAVECAR. Run with a Gamma-only binary, e.g. --vasp-binary .../vasp_gam",
    )
    add_verbosity_args(zfs)
    zfs.set_defaults(func=_run_zfs)

    pert = subparsers.add_parser(
        "pert",
        help="Create the perturbation trees <order>/pert_<p>/<method>/ (first and second order, or central "
        "differences) from the defect's ground-state ZFS folders, ready to submit",
    )
    pert.add_argument("defect", type=resolve_path,
                      help=f"defect folder (holds {_AO.ground_state}/, {_UO.ground_state}/ and data/)")
    pert.add_argument(
        "--pert", type=float, nargs="+", required=True,
        help="perturbation step(s); with the default normalized displacement a Cartesian length in Angstrom that "
        "every mode is moved by (e.g. 0.05)",
    )
    pert.add_argument(
        "--method", choices=CLI_CHOICES, nargs="+", default=None,
        help=f"all/AO: trees {_AO.basis} from {_AO.ground_state}; unpaired/UO: {_UO.basis} from {_UO.ground_state}; "
        f"decont: the full spin decontamination (basis {_FD.basis} from {_AO.ground_state}, plus {_FD.ground_state}). "
        "Default: all unpaired",
    )
    add_displacement_args(pert, default="normalized")
    pert.add_argument(
        "--central", action="store_true",
        help="central differences: first_order trees at +p and -p for each --pert p and no second_order tree "
        "(package them with 'spinlabs package --central')",
    )
    pert.add_argument(
        "--pair-mode", choices=("diag", "all"), default="diag",
        help="second-order pairs: diag = only (i, i), all = every pair i <= j (default: diag)",
    )
    pert.add_argument(
        "--conv-modes", type=int, nargs="+", default=None,
        help="also create the step-size convergence folders for these 1-based modes (spinlabs init convergence "
        "picks the modes for you)",
    )
    pert.add_argument(
        "--conv-perts", type=float, nargs="+", default=None,
        help="convergence step sizes, each at -s and +s (default: p/2, p, 2p and 4p for each --pert p)",
    )
    pert.add_argument("--conv-array-jobs", type=int, default=5,
                      help="SLURM array jobs per convergence folder (default: 5)")
    pert.add_argument("--phonon", type=resolve_path, default=None,
                      help="phonon data file (default: <defect>/data/phonon_data.npz); the runs use a symmetrized "
                      "copy in <defect>/data, or the file itself when it is already symmetry-reduced "
                      "(phonon_data_sym<n>[_aligned].npz next to its full spectrum)")
    pert.add_argument("--vasp-binary", type=resolve_path, default=None, help="VASP binary for the job scripts")
    pert.add_argument("--array-jobs", type=int, default=10, help="SLURM array jobs per tree (default: 10)")
    pert.add_argument("--max-hours", type=float, default=None,
                      help="cap on the per-job time limit in hours; the array job count is raised until it fits")
    pert.add_argument(
        "--hse", action="store_true",
        help=f"HSE06 trees: from {_AO.hse_ground_state} / {_UO.hse_ground_state} / {_FD.hse_ground_state} (spinlabs "
        f"init zfs --hse) into the bases {_AO.hse_basis}, {_UO.hse_basis}, {_FD.hse_basis} (convergence folders "
        f"{_AO.hse_convergence}, {_UO.hse_convergence}, {_FD.hse_convergence})",
    )
    pert.add_argument("--force", action="store_true",
                      help="rebuild existing trees (asks you to type APPROVE, unless -y)")
    pert.add_argument("-y", "--yes", action="store_true", help="with --force: rebuild without asking")
    add_verbosity_args(pert)
    pert.set_defaults(func=_run_pert, _parser=pert)

    conv = subparsers.add_parser(
        "convergence",
        help="Pick a varied set of phonon modes (IPR, irrep, frequency, nearness to the defect), show them and, "
        f"once confirmed, create the step-size convergence folders ({folder_names('convergence')})",
    )
    conv.add_argument("defect", type=resolve_path,
                      help=f"defect folder (holds {_AO.ground_state}/, {_UO.ground_state}/ and data/)")
    conv.add_argument(
        "--method", choices=CLI_CHOICES, nargs="+", default=None,
        help=f"all/AO: {_AO.convergence} from {_AO.ground_state}; unpaired/UO: {_UO.convergence} from "
        f"{_UO.ground_state}; decont: {_FD.convergence}, the full spin decontamination (plus {_FD.ground_state}). "
        "Default: all unpaired",
    )
    pick = conv.add_mutually_exclusive_group()
    pick.add_argument("-n", "--n-modes", type=int, default=DEFAULT_N_MODES,
                      help=f"how many modes to pick (default: {DEFAULT_N_MODES})")
    pick.add_argument("--modes", type=int, nargs="+", default=None,
                      help="run these 1-based modes instead of picking (their properties are still shown)")
    steps = conv.add_mutually_exclusive_group()
    steps.add_argument("--pert", type=float, nargs="+", default=None,
                       help="tree step(s) p: runs +-p/2, +-p, +-2p and +-4p (4p is the 2Q helper of 2p). "
                       "Default: the steps of the defect's perturbation trees")
    steps.add_argument("--steps", type=float, nargs="+", default=None,
                       help="step sizes, each run at -s and +s, e.g. 0.025 0.05")
    add_displacement_args(conv, default=None)
    conv.add_argument("--phonon", type=resolve_path, default=None,
                      help="phonon data file (default: <defect>/data/phonon_data.npz); symmetrized into "
                      "data/phonon_data_sym<n>.npz first, as for the trees, unless it is already "
                      "symmetry-reduced (then used as it is)")
    conv.add_argument("--vasp-binary", type=resolve_path, default=None,
                      help="VASP binary (default: the one the defect's trees name)")
    conv.add_argument("--array-jobs", type=int, default=5, help="SLURM array jobs per convergence folder (default: 5)")
    conv.add_argument("--max-hours", type=float, default=None, help="cap on the per-job time limit in hours")
    conv.add_argument(
        "--hse", action="store_true",
        help=f"HSE06: from {_AO.hse_ground_state} / {_UO.hse_ground_state} / {_FD.hse_ground_state} (spinlabs init "
        f"zfs --hse) into {_AO.hse_convergence} / {_UO.hse_convergence} / {_FD.hse_convergence}",
    )
    conv.add_argument("--force", action="store_true", help="rebuild existing convergence folders")
    conv.add_argument("-y", "--yes", action="store_true", help="create the runs without asking")
    add_verbosity_args(conv)
    conv.set_defaults(func=_run_convergence, _parser=conv)


def _run_tree(args: argparse.Namespace) -> None:
    from spinlabs.vasp.init import init_tree

    try:
        out = init_tree(args.defect, args.inputs, parent=args.output, force=args.force)
    except (FileNotFoundError, FileExistsError) as error:
        raise SystemExit(f"error: {error}")
    relax = out / RELAX_DIR  # where init_tree put the relaxation inputs
    print(f"created {out}; relax in {relax}, then: spinlabs init zfs {relax} --method all|unpaired|decont")


def _run_zfs(args: argparse.Namespace) -> None:
    from spinlabs.vasp.init import init_zfs

    if not args.relax.is_dir():
        raise SystemExit(f"error: not a folder: {args.relax}")
    from spinlabs.vasp.incar_update import parse_settings

    try:
        settings = parse_settings(args.set) if args.set else None
    except ValueError as error:
        raise SystemExit(f"error: --set: {error}")
    failures = init_zfs(args.relax, args.method, vasp_binary=args.vasp_binary, max_hours=args.max_hours,
                        force=args.force, hse=args.hse, settings=settings)
    if failures:
        raise SystemExit("error: " + "; ".join(failures))


def _run_pert(args: argparse.Namespace) -> None:
    from spinlabs.vasp import default_phonon
    from spinlabs.vasp.trees import build_perturbation_tree

    out = args.defect
    if not out.is_dir():
        raise SystemExit(f"error: not a folder: {out}")
    displacement = displacement_from_args(args, args._parser)
    keys = list(dict.fromkeys(normalize_calc_method(m) for m in (args.method or ["all", "unpaired"])))
    tree_methods = [k for k in keys if k != "full_decont"]
    if args.force and not args.yes:
        try:
            answer = input("Overwrite existing perturbation folders? Type APPROVE to continue: ")
        except EOFError:
            answer = ""
        if answer.strip() != "APPROVE":
            raise SystemExit("aborted: overwrite not confirmed (pass -y to skip the question)")
    phonon = args.phonon or default_phonon(out)
    common = dict(displacement=displacement, conv_modes=args.conv_modes, conv_perts=args.conv_perts,
                  pair_mode=args.pair_mode, array_jobs=args.array_jobs, conv_array_jobs=args.conv_array_jobs,
                  max_hours=args.max_hours, vasp_binary=args.vasp_binary, force=args.force, central=args.central,
                  hse=args.hse)
    try:
        failures: list[str] = []
        if tree_methods:
            failures += build_perturbation_tree(out, args.pert, phonon, methods=tree_methods, **common)
        if "full_decont" in keys:
            failures += build_perturbation_tree(out, args.pert, phonon, decont=True, **common)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"error: {error}")
    if failures:
        raise SystemExit(f"error: {len(failures)} problem(s), inspect before launching: " + "; ".join(failures))
    print("trees ready; submit from each tree folder with its run_perturbation_*.sh")


def confirm(question: str) -> bool:
    """Ask a [Y/n] question on the terminal: Enter or y/yes is yes. No answer (no terminal) is no."""
    try:
        answer = input(question)
    except EOFError:
        print("\nno answer (no terminal); pass -y/--yes to go ahead without asking")
        return False
    return answer.strip().lower() in ("", "y", "yes")


def _run_convergence(args: argparse.Namespace) -> None:
    from spinlabs.vasp import default_phonon
    from spinlabs.vasp.mode_selection import (
        format_selection,
        given_modes,
        mode_properties,
        select_convergence_modes,
        spectrum_summary,
    )
    from spinlabs.vasp.trees import (
        build_convergence_tree,
        convergence_steps,
        defect_displacement,
        defect_steps,
        defect_vasp_binary,
        resolve_sym_phonon,
        step_sizes,
    )
    from spinlabs.symmetry import SymmetryDetectionError

    out = args.defect
    if not out.is_dir():
        raise SystemExit(f"error: not a folder: {out}")
    keys = list(dict.fromkeys(normalize_calc_method(m) for m in (args.method or ["all", "unpaired"])))
    tree_methods = [k for k in keys if k != "full_decont"]
    try:
        if args.displacement or args.no_mass_weighted:
            displacement = displacement_from_args(args, args._parser)
        else:
            displacement = defect_displacement(out) or "normalized"
        if args.steps:
            steps = step_sizes(args.steps)
        else:
            pert = args.pert or defect_steps(out)
            if not pert:
                raise SystemExit(f"error: {out.name} has no perturbation trees to take the step from; pass --pert or --steps")
            steps = convergence_steps(pert)
        phonon = resolve_sym_phonon(out, args.phonon or default_phonon(out))
        modes = mode_properties(phonon)
        selection = given_modes(modes, args.modes) if args.modes else select_convergence_modes(modes, args.n_modes)
    except (FileNotFoundError, ValueError, SymmetryDetectionError) as error:
        raise SystemExit(f"error: {error}")

    numbers = [s.mode.number for s in selection]
    folders = [METHODS[k].hse_convergence if args.hse else METHODS[k].convergence for k in keys]
    print(f"{out.name}: {phonon.name}: {spectrum_summary(modes)}")
    print(format_selection(selection))
    print(f"modes:        {' '.join(str(k) for k in numbers)}")
    print(f"steps:        {' '.join(f'{s:g}' for s in steps)} (each at -s and +s), {displacement} displacement")
    print(f"folders:      {', '.join(folders)}: {len(numbers) * 2 * len(steps)} runs each")
    question = "create convergence runs of modes? [Y/n]: "
    if args.force:
        question = "create convergence runs of modes (existing folders are rebuilt)? [Y/n]: "
    if not args.yes and not confirm(question):
        print("no runs created")
        return

    vasp_binary = args.vasp_binary or defect_vasp_binary(out, hse=args.hse)
    common = dict(displacement=displacement, array_jobs=args.array_jobs, max_hours=args.max_hours,
                  vasp_binary=vasp_binary, force=args.force, hse=args.hse)
    try:
        failures: list[str] = []
        if tree_methods:
            failures += build_convergence_tree(out, phonon, numbers, steps, methods=tree_methods, **common)
        if "full_decont" in keys:
            failures += build_convergence_tree(out, phonon, numbers, steps, decont=True, **common)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"error: {error}")
    if failures:
        raise SystemExit("error: " + "; ".join(failures))
    print("submit from each convergence folder with: sh run_convergence.sh")
