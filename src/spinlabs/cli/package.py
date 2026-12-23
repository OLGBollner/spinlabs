"""CLI command for packaging raw ZFS simulation data into .npz files.

The raw folders are scanned first and the available data is printed; the
user then confirms before anything is written (skip with --yes, or stop after
the listing with --scan).
"""

import argparse
import json
import re
import shutil

import numpy as np
from datetime import date
from pathlib import Path
from typing import NamedTuple

from spinlabs.cli import add_verbosity_args
from spinlabs.logging_utils import attach_db_logging, section
from spinlabs.models import (
    ALIGNED_PHONON_NAME,
    PACKAGED_PHONON_NAME,
    RawZFSData,
    normalize_calc_method,
    reduced_reason,
)
from spinlabs.vasp.trees import full_spectrum_of, tree_displacement, tree_phonon
from spinlabs.registry import SUBLEVEL_KINDS, ensure_db, register_file
from spinlabs.pack_convergence import ConvergenceScan, save_convergence, scan_convergence
from spinlabs.decont import high_spin
from spinlabs.parsers import decont_sublevels, parse_decont_dataset, parse_zfs_simulation_dataset, split_defect_folder_name
from spinlabs.methods import (
    CLI_CHOICES,
    HSE_SUFFIX,
    folder_names,
    FUNCTIONAL_HSE,
    FUNCTIONAL_PBE,
    METHODS,
    basis_dir,
    ground_state_dir,
    is_hse_folder,
    method_from_path,
    method_of_folder,
)
from spinlabs.vasp.hse import is_hse
from spinlabs.vasp.settings import (
    compare_settings,
    outcar_settings,
    read_incar,
    start_differences,
    summary_line,
    tree_settings,
)
from spinlabs.vasp.slurm_logs import summarize
from spinlabs.vasp.trees import default_phonon
from spinlabs.vasp.verify import unfinished_runs

from spinlabs.logging_utils import get_logger
from spinlabs.utils import resolve_path

LOGGER = get_logger(__name__)


def build_package_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--defect-folder",
        type=resolve_path,
        nargs="+",
        metavar="FOLDER",
        help="Root folder(s) for one defect each, e.g. ../NV_512 ../ClV_128. With --conv: exactly one defect folder; "
        f"its convergence folders ({folder_names('convergence')}) hold the runs/.",
    )
    parser.add_argument(
        "--register-only",
        type=resolve_path,
        metavar="DATA_PATH",
        default=None,
        help="Don't package anything: scan DATA_PATH for packaged .npz files and add them to the registry.",
    )
    parser.add_argument(
        "--conv",
        action="store_true",
        help="Package convergence runs (runs/<mode>_pert_<p>/OUTCAR) into one npz instead of raw simulation folders. "
        f"A full-decontamination folder ({folder_names('convergence', ('full_decont',))}) gives one npz per spin sublevel "
        "(runs/<mode>_pert_<p>/<sublevel>/OUTCAR), in one folder.",
    )
    parser.add_argument(
        "--ground-state",
        type=resolve_path,
        nargs="?",
        const=_GS_AUTO,
        default=None,
        metavar="OUTCAR",
        help=(
            "With --conv: ground-state OUTCAR; its ZFS tensor is stored as 'd0' (the Q=0 point) in the npz. "
            "Flag without a path: auto-discover the OUTCAR of the method's ground-state folder in <defect-folder>: "
            f"{folder_names('ground_state', ('AO', 'UO'), legacy=True)}. "
            "Ignored for a full-decontamination folder: each sublevel's d0 is always <defect-folder>/<ground state>/"
            f"<sublevel>/OUTCAR, ground state {folder_names('ground_state', ('full_decont',))}."
        ),
    )
    parser.add_argument(
        "--orders",
        type=str,
        default="first,second",
        help="Comma-separated orders to package: first, second (default: both).",
    )
    parser.add_argument(
        "--pert",
        type=float,
        nargs="+",
        default=None,
        help="Perturbation scale(s) to package. Default: every pert_* folder found.",
    )
    parser.add_argument(
        "--differences",
        choices=DIFFERENCES,
        default="auto",
        help="Finite-difference scheme, per defect folder, method and step. central: each first_order/pert_<p> "
        "with its first_order/pert_-<p> runs (stored as first_order_minus), for (D(Q) - D(-Q))/2Q and "
        "(D(Q) + D(-Q) - 2 D0)/Q^2; second-order trees are not packaged with them (central and forward "
        "differences cannot be mixed). forward: first_order/pert_<p> and second_order/pert_<p>. auto (default): "
        "central for a step whose -Q tree (first_order/pert_-<p>/<method>) exists, forward for the others.",
    )
    parser.add_argument(
        "--central", dest="differences", action="store_const", const="central",
        help="Same as --differences central.",
    )
    parser.add_argument(
        "--method",
        type=str,
        nargs="+",
        choices=CLI_CHOICES,
        default=None,
        metavar="METHOD",
        help="ZFS calculation method(s) to package (with --conv: the convergence folders of these methods): "
        "all/AO, unpaired/UO and/or decont (full spin decontamination: one "
        "file per spin sublevel in one folder, each with its ground state from <defect-folder>/<ground state>/<sublevel>, "
        f"ground state {folder_names('ground_state', ('full_decont',))}; "
        "only runs with a ZFS tensor in every sublevel). Default: every method the defect has trees for.",
    )
    parser.add_argument(
        "--functional",
        choices=("pbe", "hse"),
        default=None,
        help="Package only the PBE or only the HSE06 data. HSE06 trees, ground states and convergence folders are "
        f"the <...>{HSE_SUFFIX} folders ({folder_names('basis')}; {folder_names('ground_state')}; "
        f"{folder_names('convergence')}; spinlabs init --hse); their "
        f"packages go to {' / '.join(m.hse_basis for m in METHODS.values())} (by method) and are registered as HSE06. "
        "Default: every one found.",
    )
    parser.add_argument(
        "--no-mass-weighted",
        action="store_true",
        help="For trees whose job scripts name no displacement (DISPLACEMENT or MASS_WEIGHTED): their "
        "structures were displaced by Q*e instead of Q*e/sqrt(m) (runs made before mass weighting was added). "
        "Stored as displacement=unweighted; the analysis then corrects the amplitudes.",
    )
    parser.add_argument(
        "--output-root",
        type=resolve_path,
        default="data",
        help="Root folder for packaged data (default: ./data).",
    )

    parser.add_argument(
        "--scan",
        action="store_true",
        help="Only scan: parse the simulation folders and print the available data, without asking to save.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Save the scanned data without asking for confirmation (for non-interactive use).",
    )

    add_verbosity_args(parser)

    parser.set_defaults(func=_run)


_ORDER_DIRS = {"first": "first_order", "second": "second_order"}
DIFFERENCES = ("auto", "central", "forward")


def _differences(args: argparse.Namespace) -> str:
    """The --differences mode (auto, central, forward); a bare ``central`` attribute (True) means central."""
    mode = getattr(args, "differences", None)
    if mode is None:
        mode = "central" if getattr(args, "central", False) else "auto"
    if mode not in DIFFERENCES:
        raise SystemExit(f"unknown --differences {mode!r} (expected {', '.join(DIFFERENCES)})")
    return mode
def _methods_for(defect_folder: Path, requested: list[str] | None, functional: str | None = None) -> list[tuple[str, bool]]:
    """(method, hse) pairs to package: the requested methods, else every one the defect has a tree for (its
    basis folder under the new or a legacy name, or its HSE06 basis METHODS[...].hse_basis). ``functional`` (pbe, hse)
    keeps one of the two. A requested method without any tree, and a defect without trees, still give
    (AO, UO) entries of the wanted functional, so the scan says what is missing."""
    hse_values = {None: (False, True), "pbe": (False,), "hse": (True,)}[functional]
    keys = [normalize_calc_method(m) for m in requested] if requested else list(METHODS)
    pairs = []
    for key in keys:
        m = METHODS[key]
        found = [hse for hse in hse_values if any(
            defect_folder.glob(f"*_order/pert_*/{name}")
            for name in ((m.hse_basis,) if hse else (m.basis, *m.legacy_basis))
        )]
        if found:
            pairs += [(key, hse) for hse in found]
        elif requested:
            pairs.append((key, hse_values[0]))
    return pairs or [(key, hse_values[0]) for key in ("AO", "UO")]
_ORDER_NUM = {"first": 1, "second": 2}
_GS_AUTO = Path("__auto__")  # --ground-state given without a path: auto-discover


def _run(args: argparse.Namespace) -> None:
    attach_db_logging(ensure_db())
    if getattr(args, "register_only", None) is not None:
        _register_only(args.register_only)
        return

    if not args.defect_folder:
        raise SystemExit("--defect-folder is required (unless --register-only is given)")
    defect_folders = [f.resolve() for f in args.defect_folder]
    for f in defect_folders:
        if not f.is_dir():
            raise SystemExit(f"Defect folder not found: {f}")

    if getattr(args, "conv", False):
        if len(defect_folders) > 1:
            raise SystemExit("--conv takes exactly one --defect-folder; got " + str(len(defect_folders)))
        _run_conv(args, defect_folders[0])
        return

    scanned: list[_Scanned] = []
    phonons: dict[tuple[str, int], Path] = {}
    for defect_folder in defect_folders:
        found = _scan_raw(args, defect_folder,
                          _methods_for(defect_folder, args.method, getattr(args, "functional", None)))
        scanned.extend(found)
        # data displaced along aligned modes is analysed with the aligned spectrum its job scripts name
        aligned_only = bool(found) and all(s.phonon is not None and s.aligned for s in found)
        phonon = _find_phonon_npz(defect_folder, needed=not aligned_only)
        if found and phonon is not None:
            phonons[(found[0].defect, found[0].cell_size)] = phonon
    try:
        aligned_phonons = _job_script_phonons([(s.defect, s.cell_size, s.phonon, s.aligned) for s in scanned], phonons)
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    section(LOGGER, "Summary")
    _print_scan_summary(scanned, phonons)
    _print_mass_weighting(scanned, cli_unweighted=getattr(args, "no_mass_weighted", False))
    if args.scan or not scanned:
        return
    if not getattr(args, "yes", False) and not _confirm("Save the perturbation data to file? (Y/n): "):
        LOGGER.info("nothing saved")
        return
    try:
        _check_packaged_aligned(aligned_phonons, args.output_root)
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    section(LOGGER, "Save perturbation data")
    _save_raw(scanned, args.output_root, cli_unweighted=getattr(args, "no_mass_weighted", False))
    _save_phonons(phonons, args.output_root)
    _save_phonons(aligned_phonons, args.output_root, name=ALIGNED_PHONON_NAME)


def _same_spectrum(a: Path, b: Path) -> bool:
    """Whether two phonon files hold the same modes (frequencies and eigenvectors)."""
    from spinlabs.parsers import parse_phonon_data

    if Path(a).resolve() == Path(b).resolve():
        return True
    sa, sb = parse_phonon_data(a), parse_phonon_data(b)
    return (
        sa.n_modes == sb.n_modes
        and np.allclose(sa.frequencies_mev, sb.frequencies_mev)
        and np.allclose(np.asarray(sa.eigenvectors), np.asarray(sb.eigenvectors), atol=1e-8)
    )


def _job_script_phonons(datasets, phonons: dict) -> dict[tuple[str, int], Path]:
    """The defects' aligned full spectra, from the datasets' job scripts; updates ``phonons`` (unaligned) too.

    ``datasets`` are (defect, cell, phonon, aligned) per dataset: the full spectrum its trees or convergence
    runs displaced along and its alignment (_Scanned, _ConvScanned). The analysis picks the packaged
    phonon_data.npz or phonon_data_aligned.npz of the defect by that tag, so one of each per defect must
    hold for all its datasets. Raises ValueError on a conflict.
    """
    named: dict[bool, dict[tuple[str, int], Path]] = {True: {}, False: {}}
    for defect, cell, phonon, aligned in datasets:
        if phonon is None:
            continue
        key, group = (defect, cell), named[bool(aligned)]
        if key in group and not _same_spectrum(group[key], phonon):
            kind = "aligned" if aligned else "unaligned"
            raise ValueError(
                f"{defect}_{cell}: datasets displaced along different {kind} spectra "
                f"({group[key]} and {phonon}); package them separately"
            )
        group[key] = phonon
    for key, path in named[False].items():  # the job scripts' spectrum wins over the one found by name
        if key in phonons and not _same_spectrum(phonons[key], path):
            LOGGER.warning(
                f"{key[0]}_{key[1]}: the job scripts displace along {path}, not {phonons[key]}; "
                f"packaging {path} as the defect's spectrum"
            )
        phonons[key] = path
    return named[True]


def _check_packaged_aligned(aligned: dict[tuple[str, int], Path], output_root: Path) -> None:
    """Refuse to replace a packaged aligned spectrum by a different one: earlier aligned data needs it."""
    for (defect, cell_size), src in aligned.items():
        dest = output_root / f"{defect}_{cell_size}" / ALIGNED_PHONON_NAME
        if dest.is_file() and not _same_spectrum(dest, src):
            raise ValueError(
                f"{dest} holds other aligned modes than {src}; data packaged before was displaced along it. "
                "Keep the earlier spectrum (rebuild the trees from it) or package into another --output-root"
            )


class _Scanned(NamedTuple):
    """One parsed perturbation scale, ready to be saved."""

    defect: str
    cell_size: int
    calc_method: str
    pert_scale: float
    raw: RawZFSData
    # Displacement convention of the trees' job scripts (DISPLACEMENTS), None when they do not say
    displacement: str | None = None
    # Full spin decontamination: {sublevel: data}, one file each; raw is the high-spin (ms = S) one
    sublevels: dict[str, RawZFSData] | None = None
    # Full phonon spectrum of the file the trees' job scripts displace along (PHONON_PATH); None when the
    # scripts name none (older trees: the defect's phonon file is used)
    phonon: Path | None = None
    # Whether that spectrum is mirror-aligned; saved as the packaged files' aligned tag (None: not known)
    aligned: bool | None = None
    # Functional of the trees (spinlabs.methods.normalize_functional): HSE06 for the METHODS[...].hse_basis trees
    functional: str = FUNCTIONAL_PBE

    @property
    def is_hse(self) -> bool:
        return self.functional == FUNCTIONAL_HSE

    @property
    def label(self) -> str:
        """The method as the summaries show it: AO, UO, full_decont, with HSE06 for the HSE06 trees."""
        return f"{self.calc_method} {FUNCTIONAL_HSE}" if self.is_hse else self.calc_method


def _functional_problem(folders: list[Path], hse: bool) -> str | None:
    """A ground-state or tree folder whose INCAR (or input/INCAR) disagrees with its folder name's functional:
    a hybrid INCAR (LHFCALC) in a PBE folder, or a non-hybrid one in an HSE06 (<...>_HSE) folder."""
    for folder in folders:
        incar = folder / "INCAR" if (folder / "INCAR").is_file() else folder / "input" / "INCAR"
        if incar.is_file() and is_hse(incar.read_text()) != hse:
            found = "an HSE06 (LHFCALC)" if not hse else "a PBE (no LHFCALC)"
            expected = "an HSE06" if hse else "a PBE"
            return f"{incar} is {found} INCAR in {expected} folder"
    return None


_DISPLACEMENT_TEXT = {
    "normalized": "step * u/|u| (normalized: same Cartesian step per mode)",
    "mass_weighted": "Q*e/sqrt(m) (mass-weighted)",
    "unweighted": "Q*e (not mass-weighted)",
}


def _displacement_of(scanned: _Scanned, cli_unweighted: bool) -> str:
    """The convention a dataset is saved with: its trees' setting, else the --no-mass-weighted flag
    (trees whose scripts say nothing predate both settings and were mass-weighted)."""
    if scanned.displacement is not None:
        return scanned.displacement
    return "unweighted" if cli_unweighted else "mass_weighted"


def _print_mass_weighting(scanned: list[_Scanned], cli_unweighted: bool) -> None:
    """Which displacement convention each dataset is saved with, and any conflict with the flag."""
    if not scanned:
        return
    print("Displacements:")
    for s in scanned:
        name = f"{s.defect}_{s.cell_size} {s.label} pert {s.pert_scale:g}"
        convention = _displacement_of(s, cli_unweighted)
        source = "trees' job scripts" if s.displacement is not None else (
            "--no-mass-weighted" if cli_unweighted else "default")
        print(f"  {name}: {_DISPLACEMENT_TEXT[convention]}  [{source}]")
        if s.displacement not in (None, "unweighted") and cli_unweighted:
            print(f"    !! --no-mass-weighted ignored: the trees' job scripts say {s.displacement}")


def _confirm(prompt: str) -> bool:
    """Ask a yes/no question; Enter means yes, EOF (no terminal) means no."""
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        print()
        return False
    return answer in ("", "y", "yes")


def _scan_raw(args: argparse.Namespace, defect_folder: Path, methods: list[tuple[str, bool]]) -> list[_Scanned]:
    """Parse every requested order/(method, hse)/pert under one defect folder (_methods_for)."""
    orders = [o.strip().lower() for o in args.orders.split(",") if o.strip()]
    unknown = [o for o in orders if o not in _ORDER_DIRS]
    if unknown:
        raise SystemExit(f"Unknown order(s): {', '.join(unknown)} (expected 'first' and/or 'second')")
    mode = _differences(args)
    if mode == "central":
        if "first" not in orders:
            raise SystemExit("--central packages first-order runs at +p and -p; --orders must include first")
        if "second" in orders:
            LOGGER.info("--central: second-order trees are not packaged (central and forward differences cannot mix)")
        orders = ["first"]

    defect, cell_size = split_defect_folder_name(defect_folder.name)
    if cell_size is None:
        raise SystemExit(f"Cell size not found in defect folder name: {defect_folder.name} (expected e.g. NV_512)")

    section(LOGGER, f"Scan {defect_folder.name}: {defect_folder}")

    def _collect(order: str) -> dict[float, Path]:
        """Map pert_scale -> pert folder for one order, filtered to the requested scales."""
        order_root = defect_folder / _ORDER_DIRS[order]
        if not order_root.is_dir():
            LOGGER.warning(f"{defect_folder.name}: no {order} order folder ({order_root}); {order} order skipped")
            return {}
        perts = {}
        found = {float(d.name.split("_")[1]): d for d in sorted(order_root.glob("pert_*"))}
        for pert_scale, pert_dir in found.items():
            if args.pert is not None and pert_scale not in args.pert:
                continue
            # the -p partner of a +p dataset, not one of its own (auto: when the +p folder is there)
            if pert_scale < 0 and (mode == "central" or (mode == "auto" and order == "first" and any(
                    np.isclose(-pert_scale, p) for p in found))):
                continue
            perts[pert_scale] = pert_dir
        return perts

    def _minus_folder(pert_scale: float) -> Path | None:
        """The first_order/pert_-<p> folder holding the -Q runs of step pert_scale."""
        for pert_dir in sorted((defect_folder / _ORDER_DIRS["first"]).glob("pert_-*")):
            if np.isclose(float(pert_dir.name.split("_")[1]), -pert_scale):
                return pert_dir
        return None

    found: list[_Scanned] = []
    for method, hse in methods:
        calc_method = normalize_calc_method(method)
        label = f"{calc_method} {FUNCTIONAL_HSE}" if hse else calc_method
        functional = FUNCTIONAL_HSE if hse else FUNCTIONAL_PBE
        # a dataset is the pert folders that hold its tree of this functional (basis_dir with hse)
        datasets = {o: {p: d for p, d in _collect(o).items() if basis_dir(d, calc_method, hse=hse).is_dir()}
                    for o in orders}
        for o in orders:
            scales = " ".join(f"{p:g}" for p in datasets[o])
            LOGGER.info(f"{label} {o} order: {len(datasets[o])} perturbation scale(s) {scales}".rstrip())
        pert_scales = sorted(set().union(*datasets.values()))
        if args.pert is not None:
            missing = [p for p in args.pert if p not in pert_scales]
            for p in missing:
                LOGGER.warning(f"{defect_folder.name}: --pert {p:g} not found in any order folder; skipped")
        if not pert_scales:
            LOGGER.warning(f"{defect_folder.name} {label}: no perturbation data found; skipped")
            continue
        def is_central(pert_scale: float, calc_method=calc_method, hse=hse, datasets=datasets) -> bool:
            """Whether step pert_scale is packaged as central differences (--differences; auto: its -Q tree)."""
            if mode != "auto":
                return mode == "central"
            minus = _minus_folder(pert_scale) if pert_scale > 0 else None
            return (pert_scale in datasets.get("first", {}) and minus is not None
                    and basis_dir(minus, calc_method, hse=hse).is_dir())

        if mode == "auto":
            for p in pert_scales:
                scheme = ("central (with its -Q tree)" if is_central(p) else "forward")
                skipped = " (its second-order tree is not packaged)" if is_central(p) and p in datasets.get(
                    "second", {}) else ""
                LOGGER.info(f"{label} pert {p:g}: {scheme} differences{skipped}")
        if calc_method == "full_decont":
            found.extend(_scan_decont(defect_folder, datasets, orders, pert_scales, is_central, _minus_folder,
                                      hse=hse))
            continue
        ground = _ground_state_settings(defect_folder, calc_method, hse=hse)
        for pert_scale in pert_scales:
            raw = None
            trees = {}
            weighting: set[bool] = set()
            phonons: set[Path] = set()
            bases = [ground_state_dir(defect_folder, calc_method, hse=hse)]
            central = is_central(pert_scale)
            for o in orders:
                if pert_scale not in datasets[o] or (central and o == "second"):
                    continue
                data = parse_zfs_simulation_dataset(
                    sim_folder=datasets[o][pert_scale], order=_ORDER_NUM[o], calc_method=method, verbose=True,
                    hse=hse,
                )
                raw = data if raw is None else raw.combine(data)
                bases.append(basis_dir(datasets[o][pert_scale], calc_method, hse=hse))
                _note_tree(bases[-1], _ORDER_DIRS[o], trees, weighting, phonons)
            if central and raw is not None:
                minus_dir = _minus_folder(pert_scale)
                if minus_dir is None:
                    LOGGER.warning(
                        f"{defect_folder.name} {label} pert {pert_scale:g}: --central but no pert_-{pert_scale:g} "
                        f"folder with the -Q runs in {defect_folder / _ORDER_DIRS['first']}; skipped"
                    )
                    continue
                minus = parse_zfs_simulation_dataset(sim_folder=minus_dir, order=1, calc_method=method, verbose=True,
                                                     hse=hse)
                raw = raw.with_minus(minus)
                bases.append(basis_dir(minus_dir, calc_method, hse=hse))
                _note_tree(bases[-1], "first_order_minus", trees, weighting, phonons)
            if raw is None or not (raw.first_order or raw.second_order):
                LOGGER.warning(f"{defect_folder.name} {label} pert {pert_scale:g}: no ZFS data parsed; skipped")
                continue
            raw.vasp_settings = _vasp_settings(ground, trees)
            if len(weighting) > 1:
                LOGGER.warning(
                    f"{defect_folder.name} {label} pert {pert_scale:g}: first and second order trees use "
                    f"different displacements ({', '.join(sorted(weighting))}); they are not consistent"
                )
            convention = weighting.pop() if len(weighting) == 1 else None
            phonon, problem = _dataset_phonon(phonons)
            problem = problem or _functional_problem(bases, hse)
            if problem:
                LOGGER.error(f"{defect_folder.name} {label} pert {pert_scale:g}: {problem}; skipped")
                continue
            found.append(_Scanned(defect, cell_size, calc_method, pert_scale, raw, convention,
                                  phonon=phonon, aligned=_aligned_of(phonon), functional=functional))
    return found


def _aligned_of(phonon: Path | None) -> bool | None:
    """The spectrum's aligned flag (False for one that does not say), None without a spectrum."""
    if phonon is None:
        return None
    from spinlabs.parsers import parse_phonon_data

    return bool(parse_phonon_data(phonon).aligned)


def _dataset_phonon(named: set[Path]) -> tuple[Path | None, str | None]:
    """(full spectrum, None) of the phonon file the dataset's trees name; (None, reason) when it cannot be paired.

    (None, None) when no job script names one (older trees: the defect's phonon file is used). Every tree
    of a dataset must name the same file, and its full spectrum must match it (vasp.trees.full_spectrum_of).
    """
    if not named:
        return None, None
    if len(named) > 1:
        return None, "the trees' job scripts name different phonon files (" + ", ".join(sorted(map(str, named))) + ")"
    try:
        return full_spectrum_of(next(iter(named))), None
    except ValueError as error:
        return None, f"cannot pair the data with its phonon spectrum: {error}"


def _note_tree(basis: Path, key: str, trees: dict, weighting: set, phonons: set | None = None) -> None:
    """Record a tree's VASP settings, unfinished runs, displacement convention and phonon file."""
    if not basis.is_dir():
        return
    if phonons is not None:
        named = tree_phonon(basis)
        if named is not None:
            phonons.add(named)
    trees[key] = tree_settings(basis)
    unfinished = unfinished_runs(basis)
    if unfinished is not None:
        trees[key]["unfinished"] = unfinished
    convention = tree_displacement(basis)
    if convention is not None:
        weighting.add(convention)


def _scan_decont(
    defect_folder: Path, datasets: dict[str, dict[float, Path]], orders: list[str], pert_scales: list[float],
    is_central, minus_folder, hse: bool = False,
) -> list[_Scanned]:
    """The full-decontamination sets of one defect: per pert scale one RawZFSData per spin sublevel
    (``hse``: the HSE06 trees FD_HSE with their ground state ZFS_FD_HSE). ``is_central(pert_scale)``: whether
    the step is packaged as central differences (with its -Q tree, without the second order)."""
    defect, cell_size = split_defect_folder_name(defect_folder.name)
    ground = _ground_state_settings(defect_folder, "full_decont", hse=hse)
    functional = FUNCTIONAL_HSE if hse else FUNCTIONAL_PBE
    found = []
    for pert_scale in pert_scales:
        sets: dict[str, RawZFSData] | None = None
        trees: dict = {}
        weighting: set = set()
        phonons: set[Path] = set()
        name = f"{defect_folder.name} full_decont{' ' + FUNCTIONAL_HSE if hse else ''} pert {pert_scale:g}"
        bases = [ground_state_dir(defect_folder, "full_decont", hse=hse)]

        def merge(sets, parsed):
            if sets is None:
                return parsed
            if set(sets) != set(parsed):
                raise ValueError(f"the trees have different spin sublevels: {sorted(sets)} vs {sorted(parsed)}")
            return {lv: sets[lv].combine(parsed[lv]) for lv in sets}

        central = is_central(pert_scale)
        try:
            for o in orders:
                folder = datasets[o].get(pert_scale)
                if folder is None or not basis_dir(folder, "full_decont", hse=hse).is_dir() or (
                        central and o == "second"):
                    continue
                sets = merge(sets, parse_decont_dataset(folder, order=_ORDER_NUM[o], verbose=True, hse=hse))
                bases.append(basis_dir(folder, "full_decont", hse=hse))
                _note_tree(bases[-1], _ORDER_DIRS[o], trees, weighting, phonons)
            if central and sets is not None:
                minus_dir = minus_folder(pert_scale)
                if minus_dir is None:
                    LOGGER.warning(f"{name}: --central but no pert_-{pert_scale:g} folder with the -Q runs in "
                                   f"{defect_folder / _ORDER_DIRS['first']}; skipped")
                    continue
                if not basis_dir(minus_dir, "full_decont", hse=hse).is_dir():
                    LOGGER.warning(f"{name}: --central but no -Q tree {basis_dir(minus_dir, 'full_decont', hse=hse)}; "
                                   "skipped")
                    continue
                minus = parse_decont_dataset(minus_dir, order=1, verbose=True, hse=hse)
                if set(minus) != set(sets):
                    raise ValueError(f"the -Q tree has spin sublevels {sorted(minus)}, the +Q tree {sorted(sets)}")
                sets = {lv: sets[lv].with_minus(minus[lv]) for lv in sets}
                bases.append(basis_dir(minus_dir, "full_decont", hse=hse))
                _note_tree(bases[-1], "first_order_minus", trees, weighting, phonons)
        except ValueError as error:
            LOGGER.warning(f"{name}: {error}; skipped")
            continue
        if not sets or not any(r.first_order or r.second_order for r in sets.values()):
            LOGGER.warning(f"{name}: no complete runs (every spin sublevel with a ZFS tensor); skipped")
            continue
        settings = _vasp_settings(ground, trees)
        for raw in sets.values():
            raw.vasp_settings = settings
        if len(weighting) > 1:
            LOGGER.warning(f"{name}: the trees use different displacements ({', '.join(sorted(weighting))})")
        convention = weighting.pop() if len(weighting) == 1 else None
        phonon, problem = _dataset_phonon(phonons)
        problem = problem or _functional_problem(bases, hse)
        if problem:
            LOGGER.error(f"{name}: {problem}; skipped")
            continue
        found.append(
            _Scanned(defect, cell_size, "full_decont", pert_scale, sets[high_spin(sets)], convention, sets, phonon,
                     _aligned_of(phonon), functional)
        )
    return found


def _ground_state_settings(defect_folder: Path, calc_method: str, hse: bool = False) -> dict[str, str] | None:
    """VASP settings of the method's ground-state ZFS run (<defect>/ZFS_AO, ZFS_UO, ZFS_full, or a legacy
    name; ``hse``: ZFS_AO_HSE, ZFS_UO_HSE, ZFS_FD_HSE), or None if absent."""
    return _run_folder_settings(ground_state_dir(defect_folder, calc_method, hse=hse))


def _run_folder_settings(folder: Path) -> dict[str, str] | None:
    """VASP settings of one run folder from its INCAR, else its OUTCAR; None if it has neither."""
    if (folder / "INCAR").is_file():
        return read_incar(folder / "INCAR")
    if (folder / "OUTCAR").is_file():
        return outcar_settings(folder / "OUTCAR")
    return None


# Full-spectrum phonon files, most preferred first. Symmetry-reduced spectra
# (``*sym*``) are skipped: packaged mode indices refer to the full spectrum.
_PHONON_NAMES = ("phonon_data.npz", "phonons.npz")


def _npz_reduced_reason(path: Path) -> str | None:
    """models.reduced_reason of a phonon .npz from its keys alone (loading the spectrum would classify its
    modes, minutes for a large cell); None when the file does not say (no mode count, or not readable as
    an npz: it is copied as before, and loading it for the analysis reports the problem)."""
    def value(data, *keys):
        for key in keys:
            if key in data.files:
                item = data[key]
                return None if item.dtype == object and item.ndim == 0 and item.item() is None else item
        return None

    try:
        with np.load(path, allow_pickle=True) as data:
            freqs = value(data, "frequencies", "frequencies_mev", "freqs")
            symbols = value(data, "atom_symbols")
            n_full = value(data, "n_full")
            indices = value(data, "original_indices", "idx")
            if freqs is None:
                return None
            return reduced_reason(
                len(np.atleast_1d(freqs)),
                len(symbols) if symbols is not None else None,
                int(n_full) if n_full is not None else None,
                np.asarray(indices, dtype=int) if indices is not None and np.ndim(indices) == 1 else None,
            )
    except Exception:  # noqa: BLE001 -- np.load raises pickle and zip errors of its own on a non-npz file
        return None


def _find_phonon_npz(defect_folder: Path, needed: bool = True) -> Path | None:
    """The defect's full, unaligned phonon .npz (the phonon code's spectrum), or None.

    Looks in <defect>/data/ (where the VASP trees keep it) before the defect folder itself. A
    symmetry-reduced file is never taken, whatever its name (models.reduced_reason), nor a mirror-aligned
    one: either would be packaged as the defect's own spectrum. Without one, a warning names the files
    passed over and why; with ``needed`` False (every dataset's job scripts name an aligned spectrum,
    which is packaged from them) that is only a debug message.
    """
    search_dirs = [default_phonon(defect_folder).parent, defect_folder]
    reduced: list[str] = []

    def is_full(path: Path) -> bool:
        reason = _npz_reduced_reason(path)
        if reason is not None:
            reduced.append(f"{path.name} ({reason})")
        return reason is None

    tried = []
    for folder in search_dirs:
        for name in _PHONON_NAMES:
            path = folder / name
            if path.is_file():
                tried.append(path)
                if is_full(path):
                    return path
    candidates = sorted(p for folder in search_dirs for p in folder.glob("*phonon*.npz"))
    # Mirror-aligned spectra (spinlabs symmetrize --align, resolve_sym_phonon) are other vectors than the
    # phonon code's: they are packaged as phonon_data_aligned.npz from the job scripts, never as the defect's.
    full = [p for p in candidates if "sym" not in p.stem and "aligned" not in p.stem and p not in tried and is_full(p)]
    if len(full) == 1:
        return full[0]
    report = LOGGER.warning if needed else LOGGER.debug
    if full:
        report(
            f"{defect_folder.name}: several phonon .npz files ({', '.join(p.name for p in full)}); "
            f"rename the full spectrum to {PACKAGED_PHONON_NAME} to package it"
        )
        return None
    passed = [
        f"{p.name} (mirror-aligned: packaged as {ALIGNED_PHONON_NAME} when the job scripts name it)"
        for p in candidates if "aligned" in p.stem and "sym" not in p.stem
    ] + [f"{p.name} (symmetry-reduced)" for p in candidates if "sym" in p.stem]
    passed += [f"{r}: symmetry-reduced" for r in reduced]
    report(
        f"{defect_folder.name}: no unaligned full phonon spectrum (every mode, as the phonon code gave it) "
        f"found; {PACKAGED_PHONON_NAME} not packaged"
        + (f". Passed over: {'; '.join(passed)}" if passed else "")
    )
    return None


def _save_phonons(phonons: dict[tuple[str, int], Path], output_root: Path, name: str = PACKAGED_PHONON_NAME) -> None:
    """Copy each phonon file to <output_root>/<defect>_<cell>/<name> and register it.

    ``name`` is phonon_data.npz, or phonon_data_aligned.npz for the aligned full spectrum that data
    packaged with aligned=True was displaced along (the analysis picks it by that tag).
    """
    for (defect, cell_size), src in phonons.items():
        dest = output_root / f"{defect}_{cell_size}" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        register_file(ensure_db(), dest, "phonon", defect=defect, cell_size=cell_size)
        LOGGER.info(f"saved phonon data: {dest} (copied from {src})")


def _print_scan_summary(scanned: list[_Scanned], phonons: dict[tuple[str, int], Path] | None = None) -> None:
    if not scanned:
        print("No perturbation data found.")
        return
    header = f"{'defect':<12} {'method':<20} {'pert':>8} {'1st-order modes':>16} {'2nd-order pairs':>16}"
    print("Available perturbation data:")
    print(header)
    print("-" * len(header))
    for s in scanned:
        # central: the 2nd-order column counts the modes with their -Q run
        second = f"{len(s.raw.first_order_minus)} (-Q)" if s.raw.is_central else str(len(s.raw.second_order))
        print(
            f"{f'{s.defect}_{s.cell_size}':<12} {s.label:<20} {s.pert_scale:>8g} "
            f"{len(s.raw.first_order):>16} {second:>16}"
        )
        if s.sublevels:
            print(f"{'':<12} one file per spin sublevel: {', '.join(s.sublevels)}")
        if s.phonon is not None:
            tag = "aligned" if s.aligned else "not aligned"
            print(f"{'':<12} phonon spectrum (from the job scripts, {tag}): {s.phonon}")
    if phonons:
        print("\nPhonon data:")
        for (defect, cell_size), path in phonons.items():
            print(f"{f'{defect}_{cell_size}':<12} {path}")
    _print_settings(scanned)
    if phonons:
        _print_shape_flags(scanned, phonons)
    print()


def _print_settings(scanned: list[_Scanned]) -> None:
    """Ground-state vs run VASP settings per dataset; every difference is a warning."""
    print("\nVASP settings (ground state vs the runs differenced against it):")
    for s in scanned:
        _print_settings_of(f"{s.defect}_{s.cell_size} {s.label} pert {s.pert_scale:g}", s.raw.vasp_settings)


def _vasp_settings(ground: dict[str, str] | None, trees: dict[str, dict]) -> dict:
    """The vasp_settings record of one dataset: ground state, trees and their differences."""
    return {
        "ground_state": ground,
        "trees": trees,
        "problems": compare_settings(ground, trees),
        "start_differences": start_differences(ground, trees),
    }


def _print_settings_of(name: str, settings: dict | None) -> None:
    """One dataset's line of the VASP settings check (see _vasp_settings), with its differences."""
    settings = settings or {}
    ground, trees = settings.get("ground_state"), settings.get("trees", {})
    n_runs = sum(t["n_runs"] for t in trees.values())
    if not n_runs:
        print(f"  {name}: no run INCAR or OUTCAR found; not checked")
        return
    where = "" if ground is not None else " (no ground-state INCAR/OUTCAR found)"
    problems = settings.get("problems", [])
    start = settings.get("start_differences", [])
    status = "consistent" if not problems else f"{len(problems)} difference(s)"
    print(f"  {name}: {status}; {summary_line(ground, trees)}{where}")
    for problem in problems:
        print(f"    !! {problem}")
        LOGGER.debug(f"{name}: settings: {problem}")  # kept in the DB log; printed once above
    for label, tree in trees.items():
        unfinished = tree.get("unfinished") or {}
        if not unfinished:
            continue
        print(f"    !! {label}: {len(unfinished)} run(s) not finished (from the tree's slurm-*.out logs):")
        for line in summarize(unfinished):
            print(f"         {line}")
            LOGGER.debug(f"{name}: {label} not finished: {line}")
    if start:
        print(f"    starting point only (ISTART/ICHARG, same converged result): {len(start)} difference(s)")
        for line in start:
            LOGGER.debug(f"{name}: starting point: {line}")


def _print_shape_flags(scanned: list[_Scanned], phonons: dict[tuple[str, int], Path]) -> None:
    """Flag entries whose ZFS change has the wrong shape for their modes' symmetry."""
    from spinlabs.parsers import parse_phonon_data
    from spinlabs.vasp.run_checks import dataset_shape_flags

    print("\nD-tensor shape check (A1/A2 modes may only change the A1 part, E modes mainly the E part):")
    spectra = {}
    for key, path in phonons.items():
        try:
            spectra[key] = parse_phonon_data(path)
        except Exception as error:  # a diagnostic must never stop packaging
            print(f"  {key[0]}_{key[1]}: cannot read {path} ({error.__class__.__name__}); shape check skipped")
    for s in scanned:
        spectrum = spectra.get((s.defect, s.cell_size))
        if spectrum is None:
            continue
        name = f"{s.defect}_{s.cell_size} {s.label} pert {s.pert_scale:g}"
        try:
            flags = dataset_shape_flags(s.raw, spectrum)
        except Exception as error:
            print(f"  {name}: shape check failed ({error.__class__.__name__}: {error}); skipped")
            continue
        if not flags:
            print(f"  {name}: all entries OK")
            continue
        shown = ", ".join(folder for folder, _ in flags[:15]) + (", ..." if len(flags) > 15 else "")
        print(f"  {name}: {len(flags)} suspicious run folder(s): {shown}")
        for folder, problem in flags:
            LOGGER.debug(f"{name}: runs/{folder}: {problem}")  # per-run reasons with -v
        if len(flags) > 15:
            print("    (every folder and its reason: rerun with -v)")


def _save_raw(scanned: list[_Scanned], output_root: Path, cli_unweighted: bool = False) -> None:
    """Write each scanned dataset to <output_root>/<defect>_<cell>/pert_<p>/<method folder>/<date>/ (the method key,
    or its METHODS hse_basis for HSE06) and register it with its functional."""
    date_dir = date.today().strftime("%Y%m%d")
    for s in scanned:
        method_folder = METHODS[s.calc_method].hse_basis if s.is_hse else s.calc_method
        pert_folder = output_root / f"{s.defect}_{s.cell_size}" / f"pert_{s.pert_scale:g}" / method_folder / date_dir
        pert_folder.mkdir(parents=True, exist_ok=True)
        # a full-decontamination set is one file per spin sublevel, all in this folder
        for raw in (s.sublevels or {None: s.raw}).values():
            raw.displacement = _displacement_of(s, cli_unweighted)
            if s.aligned is not None:  # which packaged spectrum the analysis must use (models.packaged_phonon_name)
                raw.aligned = s.aligned
            raw.mass_weighted = raw.displacement != "unweighted"
            raw.functional = s.functional
            save_path = raw.save(pert_folder / raw._default_name())
            register_file(
                ensure_db(),
                save_path,
                SUBLEVEL_KINDS["packaged_zfs"] if raw.spin_sublevel else "packaged_zfs",
                defect=s.defect,
                cell_size=s.cell_size,
                calc_method=s.calc_method,
                pert_order=([1] if raw.has_first_order else []) + ([2] if raw.has_second_order else []),
                pert_scale=s.pert_scale,
                spin_sublevel=raw.spin_sublevel,
                functional=s.functional,
            )
            LOGGER.info(f"saved raw ZFS data: {save_path}")


_DICT_ORDER_SUFFIXES = {
    "12d": [1, 2],
    "1d": [1],
    "2d": [2],
}


def _dict_nonempty(data: np.lib.npyio.NpzFile, key: str) -> bool:
    """True when the npz holds a non-empty pickled dict under ``key``."""
    if key not in data.files:
        return False
    val = data[key]
    if val is None:
        return False
    if isinstance(val, np.ndarray) and val.shape == () and val.dtype == object:
        val = val.item()
    try:
        return len(val) > 0
    except TypeError:
        return False


def _register_only(data_path: Path) -> None:
    """Register already-packaged .npz files under data_path without re-packaging."""
    data_path = data_path.resolve()
    if not data_path.is_dir():
        raise SystemExit(f"Data path not found: {data_path}")

    section(LOGGER, f"Register packaged files: {data_path}")
    conn = ensure_db()
    registered, skipped = 0, 0
    for npz_path in sorted(data_path.rglob("*.npz")):
        if npz_path.name in (PACKAGED_PHONON_NAME, ALIGNED_PHONON_NAME):
            defect, cell_size = split_defect_folder_name(npz_path.parent.name)
            if cell_size is None:
                LOGGER.warning(f"phonon file outside a <defect>_<cell> folder, not registered: {npz_path}")
                skipped += 1
                continue
            register_file(conn, npz_path, "phonon", defect=defect, cell_size=cell_size)
            LOGGER.debug(f"registered phonon data ({defect}_{cell_size}): {npz_path}")
            registered += 1
            continue
        try:
            with np.load(str(npz_path), allow_pickle=True) as data:
                keys = set(data.files)
                if _CONV_KEYS.issubset(keys):
                    if _register_conv(conn, npz_path, data):
                        registered += 1
                    else:
                        skipped += 1
                    continue
                required = {f.name for f in RawZFSData.SCHEMA if not f.optional} | {
                    "defect",
                    "cell_size",
                    "order",
                }
                if not required.issubset(keys):
                    LOGGER.warning(f"not a packaged ZFS, convergence or phonon file, not registered: {npz_path}")
                    skipped += 1
                    continue
                defect = str(data["defect"])
                cell_size = int(data["cell_size"])
                pert_scale = float(data["pert_scale"])
                calc_method = normalize_calc_method(str(data["calc_method"]))
                spin_sublevel = str(data["spin_sublevel"]) if "spin_sublevel" in keys else None
                functional = str(data["functional"]) if "functional" in keys else None  # older files: PBE
                # Derive orders from the npz content itself: a non-empty
                # first_order / second_order mapping means that perturbation
                # order is present in the file. Fall back to the filename
                # suffix only when the order keys are missing or unreadable.
                if _dict_nonempty(data, "first_order") or _dict_nonempty(data, "second_order"):
                    # central packages hold their second order as the -Q runs of first_order_minus
                    second = _dict_nonempty(data, "second_order") or _dict_nonempty(data, "first_order_minus")
                    orders = ([1] if _dict_nonempty(data, "first_order") else []) + ([2] if second else [])
                else:
                    suffix_orders = _DICT_ORDER_SUFFIXES.get(npz_path.stem.rsplit("_", 1)[-1])
                    if suffix_orders is None:
                        LOGGER.warning(
                            f"no order data and no recognizable file name suffix, not registered: {npz_path}"
                        )
                        skipped += 1
                        continue
                    orders = suffix_orders
        except Exception as exc:  # unreadable npz: report and move on
            LOGGER.warning(f"cannot read {npz_path} ({exc}); not registered")
            skipped += 1
            continue
        register_file(
            conn,
            npz_path,
            SUBLEVEL_KINDS["packaged_zfs"] if spin_sublevel else "packaged_zfs",
            defect=defect,
            cell_size=cell_size,
            calc_method=calc_method,
            pert_order=orders,
            pert_scale=pert_scale,
            spin_sublevel=spin_sublevel,
            functional=functional,
        )
        LOGGER.debug(
            f"registered packaged ZFS data ({defect}_{cell_size} {calc_method} order {orders} pert {pert_scale:g}): "
            f"{npz_path}"
        )
        registered += 1
    LOGGER.info(f"registered {registered} file(s), skipped {skipped}")


_CONV_KEYS = {"modes", "perts", "tensors"}  # what save_convergence writes besides metadata


def _register_conv(conn, npz_path: Path, data) -> bool:
    """Register a convergence npz ('package --conv'); False (with a warning) when it cannot be placed.

    Defect, cell and method come from its metadata, else from the file name
    <defect>_<cell>_<date>_conv_<folder suffix>.npz that _run_conv writes.
    """
    try:
        meta = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
    except (TypeError, ValueError):
        meta = {}
    name_part, _, suffix = npz_path.stem.partition("_conv_")
    name_defect, name_cell = split_defect_folder_name(name_part)
    defect = meta.get("defect") or name_defect
    cell = meta.get("cell") or name_cell
    if not defect or cell is None:
        LOGGER.warning(f"convergence file without defect/cell in its metadata or name, not registered: {npz_path}")
        return False
    method = meta.get("method") or _conv_method(meta.get("method_key") or suffix)
    calc_method = normalize_calc_method(method) if method else None
    sublevel = meta.get("spin_sublevel") or (str(data["spin_sublevel"]) if "spin_sublevel" in data.files else None)
    # the metadata's functional, else the folder suffix (HSE06 convergence packs from before the key)
    functional = meta.get("functional") or (FUNCTIONAL_HSE if is_hse_folder(meta.get("method_key") or suffix) else None)
    register_file(
        conn, npz_path, SUBLEVEL_KINDS["convergence"] if sublevel else "convergence", defect=defect,
        cell_size=int(cell), calc_method=calc_method, spin_sublevel=sublevel, functional=functional,
    )
    LOGGER.debug(f"registered convergence data ({defect}_{cell} {calc_method}): {npz_path}")
    return True


def _conv_method(suffix: str) -> str | None:
    """The method (AO, UO, full_decont) a convergence folder suffix names, None when it names none.

    test_AO / test_UO / test_decont, the legacy test_all / test_occup, or AE (all electrons) / UE
    (unpaired electrons) as a token, e.g. AE_mass_weighted.
    """
    tokens = {t.lower() for t in re.split(r"[_.\-]", suffix)}
    if "ae" in tokens:
        return "AO"
    if "ue" in tokens:
        return "UO"
    return method_from_path(f"test_{suffix}" if not suffix.startswith("test") else suffix)


def _auto_ground_state(defect_folder: Path, method: str | None, hse: bool = False) -> Path | None:
    """Flag-only --ground-state: the method's ground-state OUTCAR (ZFS_AO / ZFS_UO or a legacy name; ``hse``:
    ZFS_AO_HSE / ZFS_UO_HSE)."""
    if method not in ("AO", "UO"):
        LOGGER.warning(
            f"{defect_folder.name}: convergence folder name says neither AO ('AO'/'all'/'AE') nor UO "
            "('UO'/'occup'/'UE'); d0 not stored (pass --ground-state OUTCAR)"
        )
        return None
    candidate = ground_state_dir(defect_folder, method, hse=hse) / "OUTCAR"
    if candidate.exists():
        LOGGER.debug(f"ground state: {candidate}")
        return candidate
    LOGGER.warning(f"no ground-state OUTCAR at {candidate}; d0 not stored (pass --ground-state OUTCAR)")
    return None


def _run_conv(args: argparse.Namespace, defect_folder: Path) -> None:
    # _run_conv warns when a --conv run passes options that only apply to raw
    # packaging. These defaults MUST mirror the argparse defaults below; if
    # one changes, change both, or a matching user value silently skips the
    # warning.
    defaults = {"orders": "first,second", "pert": None}
    for opt in ("orders", "pert"):
        if getattr(args, opt, defaults[opt]) != defaults[opt]:
            LOGGER.warning(f"--{opt.replace('_', '-')} is ignored with --conv")
    if getattr(args, "no_mass_weighted", False):
        LOGGER.warning("--no-mass-weighted is ignored with --conv")
    conv_roots = sorted(p for p in defect_folder.glob("convergence*") if p.is_dir())
    functional = getattr(args, "functional", None)
    if functional is not None:  # HSE06 folders are METHODS[...].hse_convergence
        conv_roots = [p for p in conv_roots if is_hse_folder(p.name) == (functional == "hse")]
    methods = getattr(args, "method", None)
    if methods:  # the method a folder belongs to, from its name (methods.method_of_folder)
        keys = {normalize_calc_method(m) for m in methods}
        conv_roots = [p for p in conv_roots if method_of_folder(p.name) in keys]
    if not conv_roots:
        wanted = [f"--functional {functional}"] if functional else []
        wanted += [f"--method {' '.join(methods)}"] if methods else []
        raise SystemExit(f"No convergence* folders found under {defect_folder}"
                         + (f" ({', '.join(wanted)})" if wanted else ""))
    scanned = [s for root in conv_roots for s in _scan_conv(args, defect_folder, root)]
    # The defect's phonon data, chosen as for the perturbation trees: the full spectrum the job scripts name
    # (one of each kind per defect), else (older folders) the defect's phonon file found by name.
    phonons: dict[tuple[str, int], Path] = {}
    if scanned:
        aligned_only = all(s.scan.phonon_file is not None and s.scan.aligned for s in scanned)
        found = _find_phonon_npz(defect_folder, needed=not aligned_only)
        if found is not None:
            phonons[(scanned[0].defect, scanned[0].cell)] = found
    try:
        aligned_phonons = _job_script_phonons(
            [(s.defect, s.cell, s.scan.phonon_file, s.scan.aligned) for s in scanned], phonons
        )
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    section(LOGGER, "Summary")
    _print_conv_summary(scanned, phonons)
    if getattr(args, "scan", False) or not scanned:
        return
    if not getattr(args, "yes", False) and not _confirm("Save the convergence data to file? (Y/n): "):
        LOGGER.info("nothing saved")
        return
    try:
        _check_packaged_aligned(aligned_phonons, args.output_root)
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    section(LOGGER, "Save convergence data")
    _save_phonons(phonons, args.output_root)
    _save_phonons(aligned_phonons, args.output_root, name=ALIGNED_PHONON_NAME)
    date_dir = date.today().strftime("%Y%m%d")
    for s in scanned:
        method_folder = (METHODS[s.calc_method].hse_basis if s.is_hse else s.calc_method) if s.calc_method else "conv"
        leaf = args.output_root / f"{s.defect}_{s.cell}" / method_folder / date_dir
        leaf.mkdir(parents=True, exist_ok=True)
        sublevel = f"_{s.spin_sublevel}" if s.spin_sublevel else ""
        output = leaf / f"{s.defect}_{s.cell}_{date_dir}_conv_{s.suffix}{sublevel}.npz"
        save_convergence(
            s.scan, output, ground_state=s.ground_state, defect=s.defect, cell=s.cell, method=s.method,
            method_key=s.suffix, spin_sublevel=s.spin_sublevel,
            phonon_file=s.scan.phonon_file, aligned=s.scan.aligned, functional=s.functional,
        )
        register_file(
            ensure_db(), output, SUBLEVEL_KINDS["convergence"] if s.spin_sublevel else "convergence",
            defect=s.defect, cell_size=s.cell, calc_method=s.calc_method, spin_sublevel=s.spin_sublevel,
            functional=s.functional,
        )


class _ConvScanned(NamedTuple):
    """One parsed convergence folder, ready to be saved."""

    defect: str
    cell: int
    suffix: str  # folder name without 'convergence', e.g. 'test_all'; names the output file
    method: str | None  # the method the suffix names (AO, UO, full_decont), None when it names none
    calc_method: str | None
    ground_state: Path | None  # OUTCAR stored as d0
    scan: ConvergenceScan
    vasp_settings: dict
    spin_sublevel: str | None = None  # full spin decontamination: one file per sublevel
    functional: str = FUNCTIONAL_PBE  # HSE06 for the METHODS[...].hse_convergence folders

    @property
    def is_hse(self) -> bool:
        return self.functional == FUNCTIONAL_HSE


def _scan_conv(args: argparse.Namespace, defect_folder: Path, root: Path) -> list[_ConvScanned]:
    """Parse one convergence* folder and check its settings against the ground state; empty if it has no runs.

    A full-decontamination folder (input/sublevels/) gives one entry per spin sublevel, each with
    its d0 from <ground>/<sublevel>/OUTCAR, ground = ground_state_dir(defect, "full_decont", hse) (the
    folder's functional).
    """
    section(LOGGER, f"Scan convergence folder {defect_folder.name}/{root.name}")
    suffix = re.sub(r"^convergence[._-]*", "", root.name).lstrip("_-") or "conv"
    hse = is_hse_folder(root.name)  # METHODS[...].hse_convergence (HSE_SUFFIX)
    problem = _functional_problem([root], hse)
    if problem:
        LOGGER.error(f"{defect_folder.name}/{root.name}: {problem}; not packaged")
        return []
    sublevels = decont_sublevels(root)
    if sublevels:
        ground_dir = ground_state_dir(defect_folder, "full_decont", hse=hse)  # where each sublevel's d0 is read
        if getattr(args, "ground_state", None) not in (None, _GS_AUTO):
            LOGGER.warning(
                f"{root.name}: --ground-state {args.ground_state} ignored; each sublevel's d0 is "
                f"{ground_dir}/<sublevel>/OUTCAR"
            )
        return _scan_conv_decont(defect_folder, root, suffix, sublevels, ground_dir, hse=hse)
    method = _conv_method(suffix)
    calc_method = method
    defect, cell = split_defect_folder_name(defect_folder.name)
    try:
        scan = scan_convergence(root)
    except ValueError as exc:
        LOGGER.warning(f"{defect_folder.name}/{root.name}: {exc}; not packaged")
        return []
    LOGGER.info(f"{scan.n_runs} run folder(s), {scan.n_finished} with a ZFS tensor")
    if not _pair_conv_phonon(defect_folder, root, [scan]):
        return []
    ground_state = args.ground_state
    if ground_state == _GS_AUTO:
        ground_state = _auto_ground_state(defect_folder, method, hse=hse)
    # Settings are checked against the stored d0's run, else the method's ground-state folder.
    if ground_state is not None:
        ground = _run_folder_settings(Path(ground_state).parent)
    elif calc_method is not None:
        ground = _ground_state_settings(defect_folder, calc_method, hse=hse)
    else:
        ground = None
    settings = _vasp_settings(ground, {"runs": tree_settings(root)})
    functional = FUNCTIONAL_HSE if hse else FUNCTIONAL_PBE
    return [_ConvScanned(defect, cell, suffix, method, calc_method, ground_state, scan, settings, functional=functional)]


def _pair_conv_phonon(defect_folder: Path, root: Path, scans: list[ConvergenceScan]) -> bool:
    """Set the full spectrum a convergence folder's job script displaces along (PHONON_PATH) and its
    alignment on ``scans``, as for the perturbation trees (_dataset_phonon, _aligned_of).

    A script that names none leaves them None (older folders: the defect's phonon file is packaged, found
    by name). False, with an error, when the named file cannot be paired with its full spectrum.
    """
    named = tree_phonon(root)
    phonon, problem = _dataset_phonon({named} if named is not None else set())
    if problem:
        LOGGER.error(f"{defect_folder.name}/{root.name}: {problem}; not packaged")
        return False
    aligned = _aligned_of(phonon)
    for scan in scans:
        scan.phonon_file, scan.aligned = phonon, aligned
    return True


def _scan_conv_decont(defect_folder: Path, root: Path, suffix: str, sublevels: list[str], ground_dir: Path,
                      hse: bool = False) -> list[_ConvScanned]:
    """One _ConvScanned per spin sublevel of a full-decontamination convergence folder, each with its d0 from
    ``ground_dir``/<sublevel>/OUTCAR (the defect's full-decontamination ground state of the folder's functional).

    Only runs with a ZFS tensor in every sublevel keep their tensors (the others become NaN in
    every sublevel's grid), so all files of the set hold the same points.
    """
    defect, cell = split_defect_folder_name(defect_folder.name)
    settings = _vasp_settings(_run_folder_settings(ground_dir), {"runs": tree_settings(root)})
    functional = FUNCTIONAL_HSE if hse else FUNCTIONAL_PBE
    scans = {}
    for lv in sublevels:
        try:
            scans[lv] = scan_convergence(root, sublevel=lv)
        except ValueError as exc:
            LOGGER.warning(f"{defect_folder.name}/{root.name} sublevel {lv}: {exc}; not packaged")
            return []
    grids = {(tuple(s.modes), tuple(s.perts)) for s in scans.values()}
    if len(grids) > 1:
        LOGGER.warning(f"{defect_folder.name}/{root.name}: the sublevels ran different modes/steps; not packaged")
        return []
    if not _pair_conv_phonon(defect_folder, root, list(scans.values())):
        return []
    incomplete = np.zeros(next(iter(scans.values())).tensors.shape[:2], dtype=bool)
    for scan in scans.values():
        incomplete |= np.isnan(scan.tensors).any(axis=(2, 3))
    out = []
    for lv, scan in scans.items():
        scan.tensors[incomplete] = np.nan
        scan.energies[incomplete] = np.nan
        outcar = ground_dir / lv / "OUTCAR"
        ground = outcar if outcar.is_file() else None
        if ground is None:
            LOGGER.warning(f"{defect_folder.name}: no {outcar}; d0 of sublevel {lv} not stored")
        out.append(_ConvScanned(defect, cell, suffix, "full_decont", "full_decont", ground, scan, settings, lv,
                                functional))
    LOGGER.info(f"{root.name}: sublevels {', '.join(sublevels)}; {int(incomplete.sum())} grid point(s) not complete")
    return out


def _format_steps(perts: list[float]) -> str:
    """'±0.025 ±0.05' when every size was run at both signs, else the steps as found.

    Q = 0 runs (<mode>_pert_0) are the unperturbed point, not a step, and are left out.
    """
    perts = [p for p in perts if p != 0]
    sizes = sorted({abs(p) for p in perts})
    if all(s in perts and -s in perts for s in sizes):
        return " ".join(f"±{s:g}" for s in sizes)
    return " ".join(f"{p:g}" for p in perts)


def _print_conv_summary(scanned: list[_ConvScanned], phonons: dict[tuple[str, int], Path] | None = None) -> None:
    if not scanned:
        print("No convergence data found.")
        return
    columns = ("defect", "folder", "method", "modes", "steps", "finished")
    rows = [
        (
            f"{s.defect}_{s.cell}", f"{s.suffix} {s.spin_sublevel}" if s.spin_sublevel else s.suffix, s.calc_method or "-", " ".join(map(str, s.scan.modes)),
            _format_steps(s.scan.perts), f"{s.scan.n_finished}/{s.scan.n_grid}",
        )
        for s in scanned
    ]
    widths = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(columns)]
    header = " ".join(c.ljust(w) for c, w in zip(columns, widths)).rstrip()
    print("Available convergence data:")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(" ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())
    for s in scanned:
        gaps = s.scan.n_grid - s.scan.n_runs
        if s.scan.unfinished:
            shown = ", ".join(s.scan.unfinished[:10]) + (", ..." if len(s.scan.unfinished) > 10 else "")
            print(f"  !! {s.suffix}: {len(s.scan.unfinished)} run(s) without a ZFS tensor: {shown}")
        if gaps:
            print(f"  !! {s.suffix}: {gaps} mode/step combination(s) have no run folder")
    shown: set[str] = set()  # one line per folder (a decont folder has one entry per sublevel)
    for s in scanned:
        if s.scan.phonon_file is not None and s.suffix not in shown:
            shown.add(s.suffix)
            tag = "aligned" if s.scan.aligned else "not aligned"
            print(f"  {s.suffix}: phonon spectrum (from the job script, {tag}): {s.scan.phonon_file}")
    if phonons:
        print("\nPhonon data:")
        for (defect, cell), path in phonons.items():
            print(f"  {defect}_{cell}: {path}")

    print("\nGround state (stored as d0):")
    for s in scanned:
        name = f"{s.suffix} {s.spin_sublevel}" if s.spin_sublevel else s.suffix
        print(f"  {name}: {s.ground_state or 'none (d0 not stored)'}")

    print("\nDisplacements:")
    for s in scanned:
        convention = s.scan.displacement or "mass_weighted"
        source = "trees' job scripts" if s.scan.displacement is not None else "default"
        print(f"  {s.defect}_{s.cell} {s.suffix}: {_DISPLACEMENT_TEXT[convention]}  [{source}]")

    print("\nVASP settings (ground state vs the convergence runs):")
    for s in scanned:
        _print_settings_of(f"{s.defect}_{s.cell} {s.suffix}", s.vasp_settings)
