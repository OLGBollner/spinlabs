"""CLI subcommand for the end-to-end analysis pipeline."""

import argparse
from itertools import product
from pathlib import Path

from spinlabs.methods import CLI_CHOICES, folder_names, method_from_path
from spinlabs.cli import add_functional_query_arg, add_verbosity_args, query_functional
from spinlabs.cli.coupling import build_coupling_parser
from spinlabs.cli.production import (
    add_coupling_args,
    add_init_state_arg,
    add_rate_args,
    coupling_options,
    rate_options,
)
from spinlabs.cli.sigma_scan import build_sigma_scan_parser
from spinlabs.models import normalize_calc_method
from spinlabs.pipeline import DEFAULT_SIGMA_MEV, PRODUCTION_T_END, PRODUCTION_T_STEP, run_full_pipeline
from spinlabs.registry import ensure_db, parse_orders

from spinlabs.logging_utils import get_logger, section
from spinlabs.utils import relative_to_cwd, resolve_path

LOGGER = get_logger(__name__)


def build_run_parser(parser: argparse.ArgumentParser) -> None:
    """Configure ``parser`` as the ``run`` subcommand."""

    inputs = parser.add_argument_group("input mode (exactly one)")
    inputs.add_argument("--sim-folder", type=resolve_path, nargs="+", metavar="DIR", help="Path to VASP simulation folder(s)")
    inputs.add_argument("--raw-zfs-file", type=resolve_path, nargs="+", metavar="FILE", help="Path to raw ZFS .npz dataset file(s)")
    inputs.add_argument("--raw-zfs-file-1d", type=resolve_path, metavar="FILE", help="Raw ZFS 1st-order .npz (combined 1d+2d mode)")
    inputs.add_argument("--raw-zfs-file-2d", type=resolve_path, metavar="FILE", help="Raw ZFS 2nd-order .npz (combined 1d+2d mode)")
    inputs.add_argument("--coupling-file", type=resolve_path, metavar="FILE", help="Path to pre-computed spin-phonon coupling .npz")
    inputs.add_argument(
        "--query",
        action="store_true",
        help="Run the newest packaged dataset of every configuration in the registry matching the filters "
        "(--defect/--cell-size/--method/--order/--pert-scale). Analyzed data is run again into a new "
        "run folder; plot/table with --latest to use the newest. "
        "All other run options (temperatures, --init-state, --plot, ...) apply to each dataset",
    )

    add_functional_query_arg(inputs)

    opt = parser.add_argument_group("options")
    opt.add_argument("-ph", "--phonon-file", type=resolve_path, metavar="FILE", help="phonopy.yaml or phonon_data.npz")
    opt.add_argument("--two-phonon", type=resolve_path, metavar="FILE", help="Two-phonon Raman .npz file (optional)")
    opt.add_argument(
        "--method",
        nargs="+",
        choices=CLI_CHOICES,
        help="Calculation method: all/AO (all orbitals), unpaired/UO (unpaired orbitals), decont (the full spin "
        f"decontamination, a set of per-sublevel packages); ground-state folders {folder_names('ground_state')}. "
        "Inferred from the input name when omitted. With --query, several may be given",
    )
    opt.add_argument(
        "--order",
        nargs="+",
        type=int,
        choices=[1, 2, 12],
        help="Perturbation order(s) to analyze, e.g. --order 1 2 (or 1 / 2; 12 is the legacy alias for 1 2)",
    )
    opt.add_argument(
        "--pert-scale",
        nargs="+",
        type=float,
        help="Override perturbation scale (e.g. 0.025). With --query, several may be given (e.g. 0.1 0.025)",
    )
    opt.add_argument(
        "--defect",
        nargs="+",
        help="Override defect name (e.g. NV, ClV). With --query, several may be given (e.g. NV DiV ClV)",
    )
    opt.add_argument(
        "--cell-size",
        nargs="+",
        type=int,
        help="Override supercell size (e.g. 64, 128). With --query, several may be given (e.g. 128 512)",
    )
    opt.add_argument("--t-start", type=float, default=0.0, help="Start temperature in K (default: 0.0)")
    opt.add_argument(
        "--t-end", type=float, default=PRODUCTION_T_END, help=f"End temperature in K (default: {PRODUCTION_T_END:g})"
    )
    opt.add_argument(
        "--t-step", type=float, default=PRODUCTION_T_STEP, help=f"Temperature step in K (default: {PRODUCTION_T_STEP:g})"
    )
    opt.add_argument(
        "--temperatures", type=float, nargs="+", metavar="T", help="Explicit temperature grid in K (overrides --t-*)"
    )
    add_init_state_arg(
        opt, "Initial spin state(s) to solve the relaxation dynamics for; all share one run directory"
    )
    opt.add_argument(
        "-o", "--output-root", type=resolve_path, default="runs", help="Root folder for output run directories (default: runs)"
    )
    opt.add_argument(
        "--run-name",
        help="Custom run folder name; an increment index is appended if it exists. "
        "With --query it is rejected when the query matches more than one dataset",
    )
    opt.add_argument("--plot", action="store_true", help="Generate plots inside <run_dir>/figures/")
    opt.add_argument(
        "--sigma",
        type=float,
        default=DEFAULT_SIGMA_MEV,
        metavar="MEV",
        help=f"Gaussian broadening of the spectral functions in meV, standing in for the continuous phonon "
        f"bands of a macroscopic crystal (default: {DEFAULT_SIGMA_MEV:g}; see run sigma-scan)",
    )
    opt.add_argument(
        "--b-field",
        type=float,
        default=0.0,
        metavar="MT",
        help="Axial magnetic field along the defect axis in mT (default: 0). It shifts the spin levels by "
        "g mu_B B m_s, which splits +1 and -1 and opens a +1 <-> -1 direct rate; an estimate only: the "
        "couplings are the zero-field ones and level mixing (transverse fields, anticrossings) is not included",
    )
    # The coupling and rate defaults (sigma above too) are the production settings (spinlabs.pipeline
    # PRODUCTION_*); each has a flag to turn it off. The coupling and sigma-scan stages share them.
    add_rate_args(opt, raman_note="The rates files hold every process either way")
    add_coupling_args(opt)
    add_verbosity_args(opt)

    parser.set_defaults(func=_run)

    # Optional stage subcommands; plain `spinlabs run ...` is the full pipeline.
    stages = parser.add_subparsers(dest="stage", metavar="STAGE", title="stages (optional)")
    build_coupling_parser(
        stages.add_parser(
            "coupling",
            help="Only compute the spin-phonon couplings (ZFSManager) and print a summary; nothing is saved",
        )
    )
    build_sigma_scan_parser(
        stages.add_parser(
            "sigma-scan",
            help="T1 against the spectral broadening sigma for one dataset; nothing is saved",
        )
    )


class _MethodMap(dict):
    """--method value (any name of a method, spinlabs.methods) -> (calc_method, ground-state folder).

    The ground-state folder is None: the parser takes the method's folder that exists (ZFS_AO / ZFS_UO /
    ZFS_full, or a legacy name: spinlabs.methods.ground_state_dir)."""

    def __missing__(self, name):
        return (normalize_calc_method(name), None)


_METHOD_MAP = _MethodMap()


def _infer_method_from_file(path: Path) -> str:
    """The method (AO, UO, full_decont) of a packaged file name or set folder (falls back to AO)."""
    path = Path(path)
    if path.is_dir():  # a set of per-sublevel packages
        return "full_decont"
    return method_from_path(path.name) or method_from_path(relative_to_cwd(path)) or "AO"


def _infer_method(args: argparse.Namespace) -> str:
    """The method (AO, UO, full_decont), inferred from input file/folder names when --method is omitted."""
    if args.method:
        return normalize_calc_method(args.method[0])
    names = " ".join(
        relative_to_cwd(p)  # the typed part: the absolute path's parents could name a method by accident
        for p in (
            *(args.sim_folder or []),
            *(args.raw_zfs_file or []),
            args.raw_zfs_file_1d,
            args.raw_zfs_file_2d,
            args.coupling_file,
        )
        if p
    ).lower()
    found = {method_from_path(name) for name in names.split()} - {None}
    if len(found) != 1:
        raise SystemExit(
            "could not infer --method from input names; pass --method all, unpaired or decont"
            if not found
            else f"input names match {' and '.join(sorted(found))}; pass --method explicitly"
        )
    return found.pop()


def _validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Enforce exactly one primary input mode."""
    modes = [
        ("--sim-folder", args.sim_folder),
        ("--raw-zfs-file", args.raw_zfs_file),
        (
            "--raw-zfs-file-1d/2d",
            [args.raw_zfs_file_1d, args.raw_zfs_file_2d] if (args.raw_zfs_file_1d or args.raw_zfs_file_2d) else None,
        ),
        ("--coupling-file", args.coupling_file),
        ("--query", args.query),
    ]
    given = [name for name, val in modes if val]
    if not given:
        parser.error("one of --sim-folder, --raw-zfs-file, --raw-zfs-file-1d/2d, --coupling-file is required")
    if len(given) > 1:
        parser.error(f"input modes are mutually exclusive, got: {', '.join(given)}")
    if (args.raw_zfs_file_1d is None) != (args.raw_zfs_file_2d is None):
        parser.error("--raw-zfs-file-1d and --raw-zfs-file-2d must be given together")
    if not args.query:
        for flag, values in _filter_flags(args):
            if values and len(values) > 1:
                parser.error(f"multiple {flag} values are only supported with --query")


def _filter_flags(args: argparse.Namespace) -> list[tuple[str, list | None]]:
    """The multi-valued registry filter flags, as (flag, values) pairs."""
    return [
        ("--defect", args.defect),
        ("--cell-size", args.cell_size),
        ("--method", args.method),
        ("--pert-scale", args.pert_scale),
    ]


def _first(values: list | None):
    return values[0] if values else None


def _rate_options(args: argparse.Namespace) -> dict:
    """Coupling and rate settings of a run (defaults: the production settings)."""
    return dict(**coupling_options(args), sigma=args.sigma, b_field_mt=args.b_field, **rate_options(args))


def _run(args: argparse.Namespace) -> None:
    _validate(argparse.ArgumentParser(prog="spinlabs run"), args)
    if args.query:
        _run_query(args)
        return
    run_full_pipeline(
        sim_folder=args.sim_folder[0] if args.sim_folder and len(args.sim_folder) == 1 else args.sim_folder,
        raw_zfs_file=args.raw_zfs_file[0] if args.raw_zfs_file and len(args.raw_zfs_file) == 1 else args.raw_zfs_file,
        raw_zfs_file_1d=args.raw_zfs_file_1d,
        raw_zfs_file_2d=args.raw_zfs_file_2d,
        coupling_file=args.coupling_file,
        phonon_file=args.phonon_file,
        two_phonon_file=args.two_phonon,
        calc_method=_METHOD_MAP[_infer_method(args)][0],
        zfs_folder=_METHOD_MAP[_infer_method(args)][1],
        order=parse_orders(args.order) if args.order else None,
        pert_scale=_first(args.pert_scale),
        defect=_first(args.defect),
        cell_size=_first(args.cell_size),
        t_start=args.t_start,
        t_end=args.t_end,
        t_step=args.t_step,
        temperatures=args.temperatures,
        init_state=args.init_state,
        output_root=args.output_root,
        run_name=args.run_name,
        save_plots=args.plot,
        show_plots=False,
        **_rate_options(args),
    )


def _run_query(args: argparse.Namespace) -> None:
    """
    Resolve packaged data from the registry and run each dataset.

    Each configuration runs on its newest package, even when it was analyzed
    before: every run gets a new timestamped folder, and ``--latest`` picks
    the newest when plotting or tabulating.

    Every option accepted by ``run`` is forwarded to the pipeline exactly as in the
    non-query path, so ``--query`` never silently computes something other than what
    was asked for. ``--defect``/``--cell-size``/``--method``/``--order``/``--pert-scale``
    do double duty: they filter the registry *and* are passed through to the run.
    ``--phonon-file`` is optional here -- when omitted the pipeline resolves the phonon
    from the registry; when given it takes precedence, as it does for any other input mode.
    """
    from spinlabs.registry import find_packaged, unregistered_packages, unregistered_warning

    conn = ensure_db()
    warning = unregistered_warning(unregistered_packages(conn))
    if warning:
        LOGGER.warning(warning)
    # Multi-valued filters query every combination; each dataset is run with
    # the filter values that matched it.
    files: list[tuple[Path, str | None, int | None, float | None]] = []
    seen: set[Path] = set()
    for defect, cell_size, method, pert_scale in product(
        *[values or [None] for _, values in _filter_flags(args)]
    ):
        matched = find_packaged(
            conn,
            defect=defect,
            cell_size=cell_size,
            calc_method=normalize_calc_method(method),
            pert_scale=pert_scale,
            pert_order=parse_orders(args.order) if args.order else None,
            latest=True,
            functional=query_functional(args),
        )
        for path in matched:
            if path not in seen:
                seen.add(path)
                files.append((path, defect, cell_size, pert_scale))
    if not files:
        LOGGER.warning("no packaged data matches the query")
        return
    # With multiple matched datasets, disambiguate the run-name so each
    # dataset lands in its own <run_name>_<stem> directory instead of
    # silently sharing/creating duplicate <run_name>_1, _2, ... folders.
    failed: list[tuple[Path, Exception]] = []
    for n, (path, defect, cell_size, pert_scale) in enumerate(files, start=1):
        section(LOGGER, f"Dataset {n}/{len(files)}: {path}", major=True)
        method = _infer_method_from_file(Path(path))
        if args.run_name and len(files) > 1:
            run_name = f"{args.run_name}_{Path(path).stem}"
        else:
            run_name = args.run_name
        try:
            _run_one_query_dataset(args, path, method, pert_scale, defect, cell_size, run_name)
        except Exception as error:  # one bad dataset must not stop the rest of the query
            LOGGER.error(f"dataset {n}/{len(files)} failed: {path}: {error}")
            failed.append((Path(path), error))
    section(LOGGER, "Query summary", major=True)
    LOGGER.info(f"analyzed {len(files) - len(failed)} of {len(files)} dataset(s)")
    if failed:
        raise SystemExit(
            f"{len(failed)} dataset(s) failed:\n" + "\n".join(f"  {path}: {error}" for path, error in failed)
        )


def _run_one_query_dataset(
    args: argparse.Namespace,
    path: Path,
    method: str,
    pert_scale: float | None,
    defect: str | None,
    cell_size: int | None,
    run_name: str | None,
) -> None:
    """Run the pipeline on one packaged dataset with the query's options."""
    run_full_pipeline(
        raw_zfs_file=str(path),
        phonon_file=args.phonon_file,
        two_phonon_file=args.two_phonon,
        calc_method=_METHOD_MAP[method][0],
        zfs_folder=_METHOD_MAP[method][1],
        order=parse_orders(args.order) if args.order else None,
        pert_scale=pert_scale,
        defect=defect,
        cell_size=cell_size,
        t_start=args.t_start,
        t_end=args.t_end,
        t_step=args.t_step,
        temperatures=args.temperatures,
        init_state=args.init_state,
        output_root=args.output_root if args.output_root else "runs",
        run_name=run_name,
        save_plots=args.plot,
        show_plots=False,
        **_rate_options(args),
    )
