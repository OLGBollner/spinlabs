from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from spinlabs.logging_utils import (
    attach_db_logging,
    db_logging_attached,
    detach_db_logging,
    get_logger,
    section,
    set_db_run_id,
)

from spinlabs.constants import CONSTANTS
from spinlabs.methods import method_from_path
from spinlabs.models import (
    PhononSpectrum,
    RawZFSData,
    SpinPhononCouplingData,
    normalize_calc_method,
    packaged_phonon_name,
)
from spinlabs.registry import ensure_db, find_phonon, finish_run, parse_orders, register_file, register_run
from spinlabs.parsers import (
    parse_phonon_data,
    parse_zfs_dataset_npz,
    parse_zfs_simulation_dataset,
    sim_folder_order,
)
from spinlabs.plotter import (
    plot_1d_spectral_functions,
    plot_t1,
    plot_transition_rates_stacked,
)
from spinlabs.relaxation_dynamics import (
    INIT_STATES,
    RelaxationDynamics,
    init_populations,
    init_states as spin_init_states,
    rates_file_spin,
    t1_file_name,
)
from spinlabs.spin import transition_classes
from spinlabs.transition_rate import TransitionRate
from spinlabs.zfs_manager import ZFSManager

LOGGER = get_logger(__name__)


def _pert_dir_name(pert_scale: float | None) -> str:
    """Folder name for a perturbation scale, e.g. 'pert_1.0' or 'pert_none'."""
    if pert_scale is None:
        return "pert_none"
    return f"pert_{pert_scale:g}"


def _git_hash() -> str | None:
    """Short git hash of the spinlabs repo, or None outside a repo."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def get_unique_run_dir(
    output_root: str | Path = "runs",
    defect: str = "defect",
    cell_size: str | int = "",
    calc_method: str = "AO",
    order: int = 1,
    pert_scale: float | None = None,
    run_name: str | None = None,
) -> Path:
    """
    Creates a unique run directory so prior results are never overwritten.

    Layout: <output_root>/<defect>_<cell>/pert_<scale>/<method>/<YYYYmmdd_HHMMSS>
    With --run-name, <output_root>/<run_name>[_N] is used instead.
    """
    base = Path(output_root)

    if run_name:
        base.mkdir(parents=True, exist_ok=True)
        candidate = base / run_name
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        idx = 1
        while (base / f"{run_name}_{idx}").exists():
            idx += 1
        final_dir = base / f"{run_name}_{idx}"
        final_dir.mkdir(parents=True, exist_ok=True)
        return final_dir

    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    leaf = (
        base / f"{defect}_{cell_size}" / _pert_dir_name(pert_scale)
        / (normalize_calc_method(calc_method) or "unknown") / now_str
    )
    if not leaf.exists():
        leaf.mkdir(parents=True, exist_ok=True)
        return leaf

    idx = 1
    while (leaf.parent / f"{now_str}_{idx}").exists():
        idx += 1
    final_dir = leaf.parent / f"{now_str}_{idx}"
    final_dir.mkdir(parents=True, exist_ok=True)
    return final_dir


def find_default_phonon_file(sim_folder: Path | None) -> Path | None:
    """Search conventional defect locations for phonopy.yaml or phonon_data.npz."""
    if sim_folder is None:
        return None
    candidates = [
        sim_folder / "phonopy.yaml",
        sim_folder / "phonon_data.npz",
        sim_folder.parent / "phonopy.yaml",
        sim_folder.parent / "phonon_data.npz",
        sim_folder.parent.parent / "data" / "phonon_data.npz",
        sim_folder.parent.parent / "phonon_data.npz",
        sim_folder.parent.parent.parent / "data" / "phonon_data.npz",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def find_default_phonon_file_for_raw(
    raw_zfs_file: str | Path | Sequence[str | Path], aligned: bool = False
) -> Path | None:
    """Search next to the raw ZFS .npz file(s) for phonon_data.npz / phonopy.yaml.

    Looks from the file's folder up to the defect folder of the packaged layout
    ``data/<defect>/pert_<x>/<method>/<date>/<file>.npz``, nearest first. With ``aligned``
    (data displaced along mirror-aligned modes) the file is phonon_data_aligned.npz instead.
    """
    if raw_zfs_file is None:
        return None
    if isinstance(raw_zfs_file, (list, tuple)):
        if not raw_zfs_file:
            return None
        anchor = Path(raw_zfs_file[0])
    else:
        anchor = Path(raw_zfs_file)
    if anchor.is_dir():  # a full-decontamination set folder: look from a file inside it
        anchor = anchor / "set.npz"
    anchor_dir = anchor.parent
    name = packaged_phonon_name(aligned)
    candidates = [
        anchor_dir / name,
        anchor_dir / "phonopy.yaml",
        anchor_dir.parent / name,
        anchor_dir.parent / "phonopy.yaml",
        anchor_dir.parent.parent / name,
        anchor_dir.parent.parent / "data" / name,
        anchor_dir.parent.parent.parent / name,
    ]
    if aligned:  # a phonopy yaml holds the phonon code's modes, never aligned ones
        candidates = [c for c in candidates if c.name == name]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def raw_mode_count(raw: RawZFSData) -> int:
    """Number of modes a spectrum must have to hold every mode index of the raw data."""
    indices = list(raw.first_order) + [i for pair in raw.second_order for i in pair]
    return max(indices) + 1 if indices else 0


def _covers(spectrum: PhononSpectrum, n_needed: int) -> bool:
    """A spectrum fits the raw data when its full mode count reaches the highest raw mode index."""
    n_full = getattr(spectrum, "n_full", None) or spectrum.n_modes
    return n_full >= n_needed


def _check_requested_orders(user_orders: Sequence[int], *, has_1d: bool | None, has_2d: bool) -> None:
    """Raise when ``--order`` asks for an order the input data lacks.

    ``has_1d=None`` means first-order presence is unknown and is not checked.
    """
    for req, present, label in ((1, has_1d, "first-order (1d)"), (2, has_2d, "second-order (2d)")):
        if req in user_orders and present is False:
            raise ValueError(
                f"--order {req} requested, but the input dataset contains no "
                f"{label} tensors. Rerun without --order {req} or with input that "
                f"includes {label.split(' ')[0]} perturbation data."
            )


def load_raw_inputs(
    *,
    sim_folder: str | Path | Sequence[str | Path] | None = None,
    raw_zfs_file: str | Path | Sequence[str | Path] | None = None,
    raw_zfs_file_1d: str | Path | None = None,
    raw_zfs_file_2d: str | Path | None = None,
    phonon_file: str | Path | None = None,
    calc_method: str = "AO",
    zfs_folder: str | None = None,
    order: int | None = None,
    pert_scale: float | None = None,
    defect: str | None = None,
    cell_size: int | None = None,
) -> tuple[RawZFSData, PhononSpectrum | None, Path | None]:
    """Raw ZFS data and phonon spectrum for an analysis, loaded as ``spinlabs run`` does.

    Exactly one ZFS source is used: simulation folder(s), one raw .npz, or a
    1d + 2d pair. The phonon file is ``phonon_file``, else one found next to
    the inputs, else the registry's match for the defect and cell. Returns
    ``(raw_data, spectrum, phonon_path)``; the spectrum is None without phonons.
    """
    combine_orders = raw_zfs_file_1d is not None and raw_zfs_file_2d is not None
    spectrum: PhononSpectrum | None = None
    # Load phonons
    sim_p = sim_folder[0] if isinstance(sim_folder, (list, tuple)) else sim_folder
    ph_from_sim = find_default_phonon_file(Path(sim_p)) if sim_p else None
    ph_from_raw = find_default_phonon_file_for_raw(raw_zfs_file) if raw_zfs_file is not None else None
    ph_path = Path(phonon_file) if phonon_file else (ph_from_sim or ph_from_raw)
    if ph_path is not None and ph_path.exists():
        spectrum = parse_phonon_data(ph_path)
    elif phonon_file is not None:
        raise FileNotFoundError(f"Phonon file not found: {phonon_file}")
    elif ph_path is not None and not ph_path.exists():
        LOGGER.warning(f"phonon file {ph_path} not found; looking in the registry instead")

    # Load raw ZFS
    if sim_folder is not None:
        if isinstance(sim_folder, (list, tuple)) and len(sim_folder) > 1:
            datasets = []
            for sf in sim_folder:
                # Each folder's own name (first_order/..., second_order/...) gives its order;
                # `order` is the fallback for folders whose name does not say.
                ds = parse_zfs_simulation_dataset(
                    sim_folder=sf,
                    calc_method=calc_method,
                    zfs_folder=zfs_folder,
                    order=sim_folder_order(sf) or order,
                    pert_scale=pert_scale,
                    defect=defect,
                    cell_size=cell_size,
                )
                datasets.append(ds)

            raw_data = datasets[0]
            for other_ds in datasets[1:]:
                raw_data = raw_data.combine(other_ds)
        else:
            sf = sim_folder[0] if isinstance(sim_folder, (list, tuple)) else sim_folder
            raw_data = parse_zfs_simulation_dataset(
                sim_folder=sf,
                calc_method=calc_method,
                zfs_folder=zfs_folder,
                order=order,
                pert_scale=pert_scale,
                defect=defect,
                cell_size=cell_size,
            )
    elif combine_orders:
        # Combine 1d + 2d raw datasets into one RawZFSData with both
        # first_order and second_order perturbation sets.
        raw_data = RawZFSData.load([str(raw_zfs_file_1d), str(raw_zfs_file_2d)])
    elif raw_zfs_file is not None:
        raw_data = parse_zfs_dataset_npz(raw_zfs_file)
    else:
        raise ValueError("Must provide either sim_folder, raw_zfs_file, raw_zfs_file_1d+2d, or coupling_file.")

    defect = raw_data.defect or defect or "defect"
    cell_size = raw_data.cell_size or cell_size or 0
    n_needed = raw_mode_count(raw_data)

    # Data displaced along mirror-aligned modes (aligned=True, spinlabs package) needs the aligned full
    # spectrum: its E modes are other vectors than the phonon code's. A spectrum of the other kind is never used.
    aligned = bool(raw_data.aligned)
    if spectrum is not None and bool(spectrum.aligned) != aligned:
        if phonon_file is not None:
            raise ValueError(
                f"the raw data was displaced along {'aligned' if aligned else 'unaligned'} phonon modes, but "
                f"{ph_path} is {'aligned' if spectrum.aligned else 'not aligned'}; pass the matching spectrum "
                f"({packaged_phonon_name(aligned)})"
            )
        spectrum, ph_path = None, None
    if spectrum is None and aligned and phonon_file is None and raw_zfs_file is not None:
        found = find_default_phonon_file_for_raw(raw_zfs_file, aligned=True)
        if found is not None:
            ph_path, spectrum = found, parse_phonon_data(found)

    # A phonon file found by searching (not passed explicitly) must hold the raw data's modes;
    # otherwise it belongs to another cell and the registry is asked instead.
    if spectrum is not None and phonon_file is None and not _covers(spectrum, n_needed):
        LOGGER.warning(
            f"phonon file {ph_path} has {spectrum.n_modes} modes but the raw data uses mode indices up to "
            f"{n_needed} (another cell?); looking in the registry instead"
        )
        spectrum, ph_path = None, None

    # Registry fallback: resolve phonon by defect/cell when no file found next to the inputs
    if spectrum is None:
        reg = ensure_db()
        reg_hits = find_phonon(reg, str(defect), cell_size)
        candidates = [(p, parse_phonon_data(p)) for p in reg_hits]
        candidates = [(p, s) for p, s in candidates if bool(s.aligned) == aligned]  # the data's kind only
        fitting = [(p, s) for p, s in candidates if _covers(s, n_needed)]
        for p, s in candidates:
            if not _covers(s, n_needed):
                LOGGER.warning(
                    f"registry phonon file {p} for {defect}_{cell_size} has {s.n_modes} modes, "
                    f"fewer than the raw data's {n_needed}; skipped (wrong registry entry?)"
                )
        if fitting:
            ph_path, spectrum = fitting[0]
            if len(fitting) > 1:
                LOGGER.warning(
                    f"{len(fitting)} registry phonon files fit {defect}_{cell_size}; using {ph_path} "
                    "(pass --phonon-file to pick another)"
                )
        elif candidates:
            LOGGER.warning(f"no registry phonon file for {defect}_{cell_size} covers the raw data's modes")
    if spectrum is not None:
        LOGGER.info(f"phonon data: {ph_path}" + (" (aligned modes)" if aligned else ""))
    elif aligned:
        raise FileNotFoundError(
            f"the raw data of {defect}_{cell_size} was displaced along mirror-aligned phonon modes, and no "
            f"{packaged_phonon_name(True)} was found next to it or in the registry; pass it with --phonon-file"
        )
    else:
        LOGGER.warning(f"no phonon data for {defect}_{cell_size}; mode frequencies and symmetries are unknown")

    return raw_data, spectrum, ph_path


DEFAULT_SIGMA_MEV = 3.5  # Gaussian broadening of the spectral functions (meV)
ALL_PROCESSES = ("first_order", "second_order", "two_phonon")
# Production settings, the defaults of `spinlabs run`:
# Debye direct rate, zero-gap pairs left out of the two-phonon lines, sqrt(V_ii V_jj) fill of the pairs not
# run, inconsistent pairs excluded, T1 from the direct and two-phonon rates (no first-order Raman), 0-600 K.
PRODUCTION_DIRECT = "debye"
PRODUCTION_PROCESSES = ("first_order", "two_phonon")
PRODUCTION_T_END, PRODUCTION_T_STEP = 600.0, 5.0
# ZFSManager options of the production runs, the defaults of `spinlabs run` and its stages (cli/production.py
# takes its flag defaults from here) and of every analysis built with build_manager / coupling_manager.
PRODUCTION_COUPLING_OPTIONS = {
    "exclude_inconsistent_pairs": True,
    "degenerate_pairs_from_symmetry": False,
    "offdiag_from_diagonal": True,
    "mirror_projection": True,
}
# Second-order pair treatments (build_manager ``pairs``): which runs enter, and whether the pairs not run are
# filled with the geometric mean of the diagonals (offdiag_from_diagonal).
PAIR_MODES = {
    "sqrt": "every computed pair, the pairs not run filled with sqrt(V_ii V_jj) (production)",
    "computed": "the computed pairs only, no fill",
    "diagonal": "the diagonal (i, i) runs only, no fill; its rate keeps them although their gap is zero "
                "(the diagonal-only Raman estimate, ~1/sigma)",
    "diagonal-sqrt": "the diagonal (i, i) runs only, every off-diagonal pair filled",
    "no_axe": "sqrt without the A x E pairs: neither their runs nor their fill",
    "sqrt-bg": "sqrt, the fill's V_00 from the local part of the diagonal (a common background removed)",
    "diagonal-sqrt-bg": "diagonal-sqrt with the background fill of sqrt-bg",
}
_PAIR_FILL = {"sqrt": True, "computed": False, "diagonal": False, "diagonal-sqrt": True, "no_axe": True,
              "sqrt-bg": True, "diagonal-sqrt-bg": True}
# Pair treatments whose two-phonon rate keeps the zero-gap pairs (TransitionRate.symmetry_zero_gap_pairs). The
# others leave them out, the supercell's continuum estimate; "diagonal" holds nothing but (i, i) pairs, every one
# at zero gap, so leaving them out would leave no two-phonon rate: it keeps them, the diagonal-only estimate.
_PAIR_KEEPS_ZERO_GAP = frozenset({"diagonal"})


def zero_gap_pairs_left_out(pairs: str | None, keep_zero_gap: bool = False) -> bool:
    """Whether the two-phonon rates, the pure dephasing (T2) and their spectral functions of pair treatment
    ``pairs`` (PAIR_MODES, None: the production one) leave out the pairs at zero frequency gap by symmetry.
    ``keep_zero_gap`` keeps them for every treatment (one switch for T1 and T2: the Raman line, gap ~0.01 meV,
    and the dephasing line, gap 0, are nearly the same integral). Kept, each (i, i) pair adds a term ~ 1/sigma
    (sigma standing in for the phonon linewidth) that shrinks with the cell for delocalized modes."""
    return not keep_zero_gap and pairs not in _PAIR_KEEPS_ZERO_GAP


def build_manager(
    raw_data: RawZFSData,
    spectrum: PhononSpectrum | None,
    *,
    pairs: str | None = None,
    displacement: str | None = None,
    calc_method: str | None = None,
    **options: bool,
) -> ZFSManager:
    """The ZFSManager of loaded raw data: the one place an analysis builds it, whatever the method.

    AO, UO and the full decontamination differ only in how load_raw_inputs builds their D tensors (a UO file is
    spin-corrected on load, a full-decont sublevel set is combined into one dataset); from here on they share
    every step. ``options`` override PRODUCTION_COUPLING_OPTIONS. ``pairs`` (PAIR_MODES) picks the second-order
    runs that enter and sets offdiag_from_diagonal to match; None keeps the options' fill and every run.
    ``displacement`` overrides the raw data's displacement convention (for packages flagged wrongly).
    ``calc_method`` overrides the method label, which otherwise comes from the data.
    """
    unknown = sorted(set(options) - set(PRODUCTION_COUPLING_OPTIONS))
    if unknown:
        raise TypeError(f"unknown coupling option(s) {unknown}: choose from {sorted(PRODUCTION_COUPLING_OPTIONS)}")
    opts = {**PRODUCTION_COUPLING_OPTIONS, **options}
    if pairs is not None:
        if pairs not in PAIR_MODES:
            raise ValueError(f"unknown pair treatment {pairs!r}: choose from {sorted(PAIR_MODES)}")
        fill = _PAIR_FILL[pairs]
        if "offdiag_from_diagonal" in options and bool(options["offdiag_from_diagonal"]) != fill:
            raise ValueError(f"pairs={pairs!r} {'fills' if fill else 'does not fill'} the pairs not run, but "
                             f"offdiag_from_diagonal={options['offdiag_from_diagonal']} was asked for")
        opts["offdiag_from_diagonal"] = fill
    if displacement:  # on a copy: the caller's raw data keeps its own convention
        raw_data = replace(raw_data, displacement=displacement)
    manager = ZFSManager(raw_data=raw_data, spectrum=spectrum, **opts)
    if calc_method:
        manager.calc_method = normalize_calc_method(calc_method)
    if pairs in ("sqrt-bg", "diagonal-sqrt-bg"):
        manager.fill_background = True
    if pairs in ("diagonal", "diagonal-sqrt", "diagonal-sqrt-bg"):  # as if only the (i, i) pairs had been run
        manager.zfs_tensors_2d = {k: v for k, v in manager.zfs_tensors_2d.items() if k[0] == k[1]}
    elif pairs == "no_axe":  # the production fill, every A x E pair left out (run or filled)
        a, e = {"A1", "A2"}, {"Ex", "Ey"}
        manager.zfs_tensors_2d = {k: v for k, v in manager.zfs_tensors_2d.items()
                                  if not (set(v["symmetry"]) & a and set(v["symmetry"]) & e)}
        manager.fill_a_x_e = False
    manager.pairs = pairs or ("sqrt" if opts["offdiag_from_diagonal"] else "computed")
    return manager


def sim_folder_method(sim_folder: str | Path | Sequence[str | Path]) -> str:
    """The method (AO, UO, full_decont) simulation folder(s) name in their last three path parts
    (<order>/pert_<p>/<basis>); ValueError when they name none or disagree."""
    folders = sim_folder if isinstance(sim_folder, (list, tuple)) else [sim_folder]
    found = {method_from_path(Path(*Path(f).parts[-3:])) for f in folders}
    if len(found) != 1 or None in found:
        names = ", ".join(str(f) for f in folders)
        raise ValueError(f"cannot tell the method of the simulation folder(s) {names} from their names; pass calc_method")
    return found.pop()


def coupling_manager(
    *,
    sim_folder: str | Path | Sequence[str | Path] | None = None,
    raw_zfs_file: str | Path | Sequence[str | Path] | None = None,
    raw_zfs_file_1d: str | Path | None = None,
    raw_zfs_file_2d: str | Path | None = None,
    phonon_file: str | Path | None = None,
    calc_method: str | None = None,
    zfs_folder: str | None = None,
    order: int | None = None,
    pert_scale: float | None = None,
    defect: str | None = None,
    cell_size: int | None = None,
    pairs: str | None = None,
    displacement: str | None = None,
    **options: bool,
) -> tuple[ZFSManager, Path | None]:
    """load_raw_inputs + build_manager: the ZFSManager of any input, as ``spinlabs run`` builds it.

    ``raw_zfs_file`` may be a package or a full-decontamination folder (its sublevels are combined on load).
    Simulation folders are parsed per method (a UO folder is spin-corrected), so without ``calc_method`` the
    method is read from their paths (method_from_path), and a folder that names none is an error.
    Returns the manager and the phonon file used.
    """
    if calc_method is None and sim_folder is not None:
        calc_method = sim_folder_method(sim_folder)
    raw_data, spectrum, ph_path = load_raw_inputs(
        sim_folder=sim_folder, raw_zfs_file=raw_zfs_file, raw_zfs_file_1d=raw_zfs_file_1d,
        raw_zfs_file_2d=raw_zfs_file_2d, phonon_file=phonon_file, calc_method=calc_method or "AO",
        zfs_folder=zfs_folder, order=order, pert_scale=pert_scale, defect=defect, cell_size=cell_size,
    )
    manager = build_manager(raw_data, spectrum, pairs=pairs, displacement=displacement,
                            calc_method=calc_method, **options)
    sources = raw_zfs_file or sim_folder or raw_zfs_file_2d or raw_zfs_file_1d
    if isinstance(sources, (str, Path)):
        manager.source = Path(sources).name  # its warnings name the package (ZFSManager.data_label)
    return manager, ph_path


def temperature_grid(
    t_start: float = 0.0, t_end: float = 300.0, t_step: float = 10.0, temperatures: Sequence[float] | None = None
) -> np.ndarray:
    """The run's temperature grid in K: ``temperatures`` if given, else t_start..t_end in steps of t_step (finer
    below 1 K)."""
    if temperatures is not None:
        return np.asarray(temperatures, dtype=float)
    grid = np.arange(t_start, t_end + t_step / 2, t_step)  # t_start, t_start + t_step, ..., t_end
    if t_start < 1.0:  # finer below 1 K
        low_range = np.arange(t_start, 1.0, max(0.01, t_step / 100))
        return np.unique(np.concatenate([low_range, grid[grid >= 1.0]]))
    return grid


@dataclass
class RateSeries:
    """Transition rates of one coupling file on a temperature grid (rate_series).

    ``rates``: process -> direction ("m_to_m'", spinlabs.spin.directions) -> rate (1/s) per temperature;
    ``totals``: process -> transition class (spinlabs.spin.transition_classes) -> mean directional rate.
    """

    temperatures: np.ndarray
    rates: dict[str, dict[str, np.ndarray]]
    totals: dict[str, dict[str, np.ndarray]]
    spin: float
    zfs_mev: float
    debye_C: float | None = None
    debye_C_pm: float | None = None
    # pure dephasing rate (1/s) per coherence (coherence_key) and temperature, with the second order; and the part
    # of it the zero-gap pairs give (kept or not: dephasing_zero_gap is what they add when left out)
    dephasing: dict[str, np.ndarray] | None = None
    dephasing_zero_gap: dict[str, np.ndarray] | None = None
    zero_gap_kept: bool = False

    @property
    def directions(self) -> list[str]:
        return list(next(iter(self.rates.values())))

    def directional(self, processes: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Directional rates summed over ``processes`` (default: all of ALL_PROCESSES)."""
        processes = tuple(ALL_PROCESSES if processes is None else processes)
        unknown = [p for p in processes if p not in ALL_PROCESSES]
        if unknown:
            raise ValueError(f"unknown process(es) {unknown}: choose from {ALL_PROCESSES}")
        return {d: sum((self.rates[p][d] for p in processes), np.zeros(len(self.temperatures)))
                for d in self.directions}


def rate_series(
    coupling_path: str | Path | SpinPhononCouplingData,
    temps: Sequence[float],
    *,
    sigma: float = DEFAULT_SIGMA_MEV,
    two_phonon_file: str | Path | None = None,
    has_second_order: bool = False,
    degenerate_groups=None,
    direct: str = "gaussian",
    b_field_mt: float = 0.0,
    spectrum=None,
    res: float = 0.02,
    zero_gap_groups=None,
) -> RateSeries:
    """Transition rates of a coupling file (or its couplings already loaded, a SpinPhononCouplingData) at each
    temperature, every process and direction: the one rate loop.

    ``sigma`` (meV) broadens each mode in the 1D and 2D spectral functions,
    standing in for the continuous phonon bands of a macroscopic crystal. The
    two-phonon rates integrate the 2D spectral function along each transition's
    energy-conservation line (TransitionRate.get_line_spectral_density); with
    ``degenerate_groups`` (PhononSpectrum.deg_groups) the pairs at zero frequency gap by symmetry,
    (i, i) and degenerate partners, are left out there. ``direct`` picks the
    one-phonon rate (TransitionRate.DIRECT_MODELS); "debye" needs the ``spectrum`` the
    couplings were computed on. ``b_field_mt`` is an axial magnetic field (mT): it splits +1 and -1,
    which gives the +1 <-> -1 direct rate (C_+- with "debye") and moves every gap. ``res`` (meV) is the
    energy grid of the 1D spectral density. With the second order it also gives the pure dephasing of every
    coherence (TransitionRate.pure_dephasing_rate, the same zero-gap rule) and the zero-gap pairs' part of it;
    ``zero_gap_groups`` names the degenerate groups for that part when ``degenerate_groups`` is None (pairs kept).
    """
    two_ph_p = Path(two_phonon_file) if two_phonon_file else None
    source = coupling_path if isinstance(coupling_path, SpinPhononCouplingData) else str(coupling_path)
    calculator = TransitionRate(source, two_phonon_data_file=two_ph_p)
    calculator.b_field_mt = b_field_mt
    if direct == "debye":
        if spectrum is None:
            raise ValueError("direct='debye' needs the phonon spectrum of the couplings (spectrum=...)")
        calculator.set_debye_from_spectrum(spectrum)
    elif direct in TransitionRate.DIRECT_MODELS:
        calculator.direct = direct
    else:
        raise ValueError(f"direct must be one of {TransitionRate.DIRECT_MODELS}, got {direct!r}")
    two_phonon = two_ph_p is not None or has_second_order
    # For combined 1d+2d runs the coupling file itself carries the second-order
    # coefficients (V2_*); make sure the calculator sees them as the 2-phonon source.
    if two_ph_p is None and has_second_order:
        calculator.data_2ph = calculator.data

    omega, J_0_pm, J_p_m, J_0_0 = calculator.get_spectral_density(res=res, sigma=sigma)
    if two_phonon:
        lines = calculator.get_line_spectral_density(sigma, degenerate_groups=degenerate_groups)
        dephasing_lines = calculator.dephasing_lines(sigma, degenerate_groups=degenerate_groups,
                                                     zero_gap_groups=zero_gap_groups)
        coherences = calculator.coherences()
        dephasing = {coherence_key(*c): [] for c in coherences}
        dephasing_zero_gap = {coherence_key(*c): [] for c in coherences}
    omega_zfs = calculator.data["zfs"] / CONSTANTS["meV2J"]

    classes = list(transition_classes(calculator.spin))
    rates = {p: {d: [] for d in calculator.directions} for p in ALL_PROCESSES}
    totals = {p: {c: [] for c in classes} for p in ALL_PROCESSES}
    valid_temps = []
    for T in temps:
        calculator.compute_transition_rates(T, omega, J_0_pm, J_p_m, J_0_0, omega_zfs)
        if two_phonon:
            calculator.compute_two_phonon_rates(T, lines)
        total_rates = calculator.get_total_rates()
        if not total_rates:
            continue
        if two_phonon:
            for m, m_prime in coherences:
                key = coherence_key(m, m_prime)
                dephasing[key].append(calculator.pure_dephasing_rate(T, dephasing_lines["line"], m, m_prime))
                dephasing_zero_gap[key].append(
                    calculator.pure_dephasing_rate(T, dephasing_lines["zero_gap"], m, m_prime))
        for p in ALL_PROCESSES:
            for d in calculator.directions:
                rates[p][d].append(float(calculator.transition_rate.get(p, {}).get(d, 0.0)))
            for c in classes:
                totals[p][c].append(total_rates.get(p, {}).get(c, 0.0))
        valid_temps.append(float(T))
    arr = lambda nested: {p: {k: np.asarray(v, dtype=float) for k, v in d.items()} for p, d in nested.items()}  # noqa: E731
    return RateSeries(
        temperatures=np.asarray(valid_temps, dtype=float), rates=arr(rates), totals=arr(totals),
        spin=float(calculator.spin), zfs_mev=float(omega_zfs),
        debye_C=calculator.debye_fit.C if calculator.debye_fit is not None else None,
        debye_C_pm=calculator.debye_fit_pm.C if calculator.debye_fit_pm is not None else None,
        dephasing={k: np.asarray(v, dtype=float) for k, v in dephasing.items()} if two_phonon else None,
        dephasing_zero_gap=({k: np.asarray(v, dtype=float) for k, v in dephasing_zero_gap.items()}
                            if two_phonon else None),
        zero_gap_kept=degenerate_groups is None,
    )


# ---------------------------------------------------------------------------------------------------- T2


def coherence_key(m: float, m_prime: float) -> str:
    """Key of the coherence between levels m and m' (m > m'), e.g. "1_and_0", "1.5_and_0.5"."""
    from spinlabs.spin import m_label

    hi, lo = (m, m_prime) if m > m_prime else (m_prime, m)
    return f"{m_label(hi)}_and_{m_label(lo)}"


T2_COHERENCES = ("lowest |m_s| <-> next", "+S <-> -S")


def coherence_levels(spin: float, which: str) -> tuple[float, float]:
    """The levels (m, m'), m > m', of a coherence (T2_COHERENCES): the lowest |m| level and the next one up
    (S = 1: 0 <-> +1, S = 3/2: +1/2 <-> +3/2), or +S <-> -S (S = 1: the double-quantum +1 <-> -1)."""
    from spinlabs.spin import spin_projections

    ms = spin_projections(spin)
    if which == T2_COHERENCES[1]:
        return ms[0], ms[-1]
    if which != T2_COHERENCES[0]:
        raise ValueError(f"unknown coherence {which!r}: choose from {T2_COHERENCES}")
    low = min(ms, key=lambda m: (abs(m), -m))  # 0, or +1/2
    higher = [m for m in ms if abs(m) > abs(low) and m > 0]
    if not higher:
        raise ValueError(f"spin {spin:g} has no level above {low:g}: its only coherence is {T2_COHERENCES[1]}")
    return min(higher, key=abs), low


@dataclass
class T2Series:
    """Phonon-limited T2 of one coherence: 1/T2 = relaxation + pure dephasing (t2_series)."""

    temperatures: np.ndarray
    levels: tuple[float, float]
    relaxation: np.ndarray  # 1/s: half the summed decay rates out of the two levels
    dephasing: np.ndarray  # 1/s: pure dephasing (elastic two-phonon, Delta0 channel)
    dephasing_zero_gap: np.ndarray  # 1/s: what the zero-gap pairs give (part of dephasing when kept)
    zero_gap_kept: bool

    @property
    def t2(self) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return 1.0 / (self.relaxation + self.dephasing)


def t2_series(series: RateSeries, m: float, m_prime: float, processes: Sequence[str] = PRODUCTION_PROCESSES) -> T2Series:
    """The phonon-limited T2 of the coherence between levels m and m' from rate_series' rates and dephasing.

    Relaxation (Redfield, secular): (1/2) [sum_k W(m -> k) + sum_k W(m' -> k)] over the directional rates of
    ``processes`` (default: the production ones, as T1); for S = 1 at B = 0: (3 Omega + gamma) / 2 for 0 <-> +-1,
    Omega + gamma for +1 <-> -1. Pure dephasing: rate_series' (TransitionRate.pure_dephasing_rate). The spin bath
    (nuclear spins, other defects) is not included: an upper bound on the measured T2, for free decay and echo alike
    (phonon noise is too fast to refocus). ValueError without the second order (no dephasing).
    """
    from spinlabs.spin import m_label

    if series.dephasing is None:
        raise ValueError("T2 needs the second-order couplings (pure dephasing): this rate series has none")
    key = coherence_key(m, m_prime)
    directional = series.directional(processes)
    out = np.zeros(len(series.temperatures))
    for level in (m, m_prime):
        prefix = f"{m_label(level)}_to_"
        out += sum((v for d, v in directional.items() if d.startswith(prefix)), np.zeros(len(series.temperatures)))
    hi, lo = (m, m_prime) if m > m_prime else (m_prime, m)
    return T2Series(series.temperatures, (hi, lo), 0.5 * out, np.asarray(series.dephasing[key]),
                    np.asarray(series.dephasing_zero_gap[key]), series.zero_gap_kept)


@dataclass
class ThermalShift:
    """The phonon part of the ZFS's temperature dependence (zfs_thermal_shift)."""

    temperatures: np.ndarray
    shift_mhz: np.ndarray  # D(T) - D(0) (MHz), from the second-order Delta0 couplings
    zero_point_mhz: float  # the T = 0 part, 3 sum_i s_i: in D(0) already
    n_unsigned: int  # modes with a diagonal V2_00 but no tensor to take its sign from: left out


def signed_diagonal_v00(data: SpinPhononCouplingData, deg_groups=None) -> tuple[np.ndarray, int]:
    """The diagonal second-order Delta0 couplings with their sign (J), and how many had none.

    V2_0_0 holds |s_i|, s_i = (d2D_zz - (d2D_xx + d2D_yy) / 2) / 6 the signed diagonal of the dm = 0 coupling; the
    sign comes from the stored second-derivative tensors (zfs_2nd_derivs), the magnitude from V2_0_0 (as the rates
    use it, after any projection or denoising). A mode without its own tensor takes the sign of a degenerate partner
    that has one (the A1 part is shared); a mode with neither gets 0 and is counted.
    """
    v2 = np.asarray(data.V2_0_0, dtype=float)
    diag = np.abs(np.diag(v2))
    n = len(diag)
    tensors = None if data.zfs_2nd_derivs is None else np.asarray(data.zfs_2nd_derivs, dtype=float)
    if tensors is None or tensors.shape[:2] != (n, n):
        return np.zeros(n), int(np.count_nonzero(diag))
    t = tensors[np.arange(n), np.arange(n)]
    s = t[:, 2, 2] - 0.5 * (t[:, 0, 0] + t[:, 1, 1])
    sign = np.sign(s)
    for group in deg_groups or ():
        idx = [int(i) for i in group]
        known = [i for i in idx if sign[i] != 0]
        for i in idx:
            if sign[i] == 0 and known:
                sign[i] = sign[known[0]]
    unsigned = (sign == 0) & (diag > 0)
    return sign * diag, int(np.count_nonzero(unsigned))


def zfs_thermal_shift(data: SpinPhononCouplingData, temps: Sequence[float], deg_groups=None) -> ThermalShift:
    """D(T) - D(0) from the second-order Delta0 couplings: the cross-check of the couplings T2's dephasing uses.

    The thermal average of F_z(m) sum_ij V2_00,ij q_i q_j is F_z(m) sum_i s_i (2 n_i + 1) (<q_i q_j> =
    (2 n_i + 1) delta_ij), so E_m - E_m' moves by 3 (m^2 - m'^2) sum_i s_i (2 n_i + 1) and D by 3 sum_i s_i
    (2 n_i + 1): D(T) - D(0) = 6 sum_i s_i n_i(T), s_i the signed diagonal (signed_diagonal_v00). Not included:
    thermal expansion, and the first-order couplings at second order (a constant, or suppressed by D / hbar w).
    """
    from spinlabs.transition_rate import Phonons

    data = data.to_unit("J").frequencies_to_unit("meV")
    s, n_unsigned = signed_diagonal_v00(data, deg_groups)
    freqs_mev = np.asarray(data.frequencies, dtype=float)
    keep = freqs_mev > 0
    to_mhz = 1.0 / CONSTANTS["MHz2J"]
    temps = np.asarray(temps, dtype=float)
    shift = np.array([6.0 * float(np.sum(s[keep] * Phonons.bose_einstein(freqs_mev[keep], T))) for T in temps])
    return ThermalShift(temps, shift * to_mhz, 3.0 * float(np.sum(s[keep])) * to_mhz, n_unsigned)


def compute_rates(
    coupling_path: str | Path,
    temps: Sequence[float],
    *,
    sigma: float = DEFAULT_SIGMA_MEV,
    two_phonon_file: str | Path | None = None,
    has_second_order: bool = False,
    degenerate_groups=None,
    direct: str = "gaussian",
    b_field_mt: float = 0.0,
    spectrum=None,
    processes: Sequence[str] | None = None,
) -> tuple[np.ndarray, dict, dict]:
    """Transition rates of a coupling file at each temperature (rate_series, in the form the run saves).

    The directional rates (which T1 is solved from) sum ``processes`` (default: all of ALL_PROCESSES); the total
    rates keep every process. Returns the temperatures with a result, the total rates per process (lists per
    transition class) and the directional rates (lists per direction).
    """
    processes = tuple(ALL_PROCESSES if processes is None else processes)
    unknown = [p for p in processes if p not in ALL_PROCESSES]
    if unknown:
        raise ValueError(f"unknown process(es) {unknown}: choose from {ALL_PROCESSES}")
    series = rate_series(coupling_path, temps, sigma=sigma, two_phonon_file=two_phonon_file,
                         has_second_order=has_second_order, degenerate_groups=degenerate_groups, direct=direct,
                         b_field_mt=b_field_mt, spectrum=spectrum)
    totals = {p: {c: v.tolist() for c, v in d.items()} for p, d in series.totals.items()}
    directional = {d: v.tolist() for d, v in series.directional(processes).items()}
    return series.temperatures, totals, directional


def t1_details(
    temps: Sequence[float], directional_rates: dict, init_state: str, spin: float = 1.0
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """T1 (s) by the population fit, T1 by the eigenvalue, and the source per temperature: the one T1 solver.

    RelaxationDynamics.get_T1_fit_details at each temperature: "fit", the "eigenvalue" fallback, or "none"
    (0 K). ``init_state`` names a state of ``spin`` (relaxation_dynamics.init_populations: ms_0, ms_1, ms_-1 for
    S = 1; ms_pm1_2, ms_pm3_2 for S = 3/2, fitted to the doublet's summed population).
    """
    populations = init_populations(spin)
    if init_state not in populations:
        raise ValueError(f"init_state {init_state!r} is not a state of this spin: {', '.join(populations)}")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "directional.npz"
        np.savez(path, temperatures=np.asarray(temps, dtype=float), spin=float(spin),
                 **{k: np.asarray(v, dtype=float) for k, v in directional_rates.items()})
        dynamics = RelaxationDynamics(init_state=populations[init_state], rates_data=str(path))
        rows = [dynamics.get_T1_fit_details(temp_index=i) for i in range(len(dynamics.temperatures))]
    if not rows:
        return np.zeros(0), np.zeros(0), []
    t1, t1_eig, source = zip(*rows)
    return np.asarray(t1, dtype=float), np.asarray(t1_eig, dtype=float), list(source)


def solve_t1(directional_rates_path: str | Path, init_state: str) -> tuple[np.ndarray, np.ndarray]:
    """ODE-fit and eigenvalue T1 (s) at each temperature of a directional-rates file (t1_details).

    ``init_state`` names a state of the file's spin (relaxation_dynamics.init_populations: ms_0, ms_1, ms_-1 for
    S = 1; ms_pm1_2, ms_pm3_2 for S = 3/2).
    """
    spin = rates_file_spin(directional_rates_path)
    with np.load(directional_rates_path, allow_pickle=True) as data:
        temps = np.asarray(data["temperatures"], dtype=float)
        rates = {k: np.asarray(data[k], dtype=float) for k in data.files if "_to_" in k}
    t1_fit, t1_eig, _ = t1_details(temps, rates, init_state, spin)
    return t1_fit, t1_eig


def run_full_pipeline(
    *,
    sim_folder: str | Path | Sequence[str | Path] | None = None,
    raw_zfs_file: str | Path | Sequence[str | Path] | None = None,
    raw_zfs_file_1d: str | Path | None = None,
    raw_zfs_file_2d: str | Path | None = None,
    coupling_file: str | Path | None = None,
    phonon_file: str | Path | None = None,
    two_phonon_file: str | Path | None = None,
    calc_method: str = "AO",
    zfs_folder: str | None = None,
    order: list[int] | int | None = None,
    pert_scale: float | None = None,
    defect: str | None = None,
    cell_size: int | None = None,
    t_start: float = 0.0,
    t_end: float = 300.0,
    t_step: float = 10.0,
    temperatures: Sequence[float] | None = None,
    init_state: str | Sequence[str] = INIT_STATES,
    output_root: str | Path = "runs",
    run_name: str | None = None,
    save_plots: bool = True,
    show_plots: bool = False,
    exclude_inconsistent_pairs: bool = False,
    degenerate_pairs_from_symmetry: bool = False,
    offdiag_from_diagonal: bool = False,
    mirror_projection: bool = False,
    sigma: float = DEFAULT_SIGMA_MEV,
    b_field_mt: float = 0.0,
    direct: str = "gaussian",
    nogap: bool = False,
    processes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Executes the entire end-to-end pipeline:
      1. Ingest raw simulation (OUTCARs or raw .npz)
      2. Calculate ZFS spin-phonon couplings and derivatives
      3. Compute 1-phonon, Raman and two-phonon transition rates vs temperature
      4. Compute population relaxation dynamics and T_1 times, once per
         initial state in ``init_state`` (one state or several; default all)
    ``direct`` is the one-phonon model (TransitionRate.DIRECT_MODELS; "debye" fits the phonon spectrum's
    acoustic modes), ``nogap`` leaves the zero-gap pairs (PhononSpectrum.deg_groups) out of the two-phonon
    lines, and ``processes`` are the rate processes T1 is solved from (default all). The `spinlabs run`
    defaults are the production settings (PRODUCTION_*).
      5. Save all results bunched together in a dedicated unique run folder
      6. (Optional) Generate and save publication-ready figures
    Keyword-only wrapper: see :func:`_execute_pipeline` for the pipeline body.
    """
    owns_db_logging = not db_logging_attached()
    if owns_db_logging:
        # Library callers may have attached their own DB handler already; only
        # attach (and later detach) when none is present, so ownership is clear.
        attach_db_logging(ensure_db())
    try:
        return _execute_pipeline(
            sim_folder=sim_folder,
            raw_zfs_file=raw_zfs_file,
            raw_zfs_file_1d=raw_zfs_file_1d,
            raw_zfs_file_2d=raw_zfs_file_2d,
            coupling_file=coupling_file,
            phonon_file=phonon_file,
            two_phonon_file=two_phonon_file,
            calc_method=calc_method,
            zfs_folder=zfs_folder,
            order=order,
            pert_scale=pert_scale,
            defect=defect,
            cell_size=cell_size,
            t_start=t_start,
            t_end=t_end,
            t_step=t_step,
            temperatures=temperatures,
            init_state=init_state,
            output_root=output_root,
            run_name=run_name,
            save_plots=save_plots,
            show_plots=show_plots,
            exclude_inconsistent_pairs=exclude_inconsistent_pairs,
            degenerate_pairs_from_symmetry=degenerate_pairs_from_symmetry,
            offdiag_from_diagonal=offdiag_from_diagonal,
            mirror_projection=mirror_projection,
            sigma=sigma,
            b_field_mt=b_field_mt,
            direct=direct,
            nogap=nogap,
            processes=processes,
        )
    finally:
        if owns_db_logging:
            detach_db_logging()


def _execute_pipeline(
    *,
    sim_folder: str | Path | Sequence[str | Path] | None = None,
    raw_zfs_file: str | Path | Sequence[str | Path] | None = None,
    raw_zfs_file_1d: str | Path | None = None,
    raw_zfs_file_2d: str | Path | None = None,
    coupling_file: str | Path | None = None,
    phonon_file: str | Path | None = None,
    two_phonon_file: str | Path | None = None,
    calc_method: str = "AO",
    zfs_folder: str | None = None,
    order: int | None = None,
    pert_scale: float | None = None,
    defect: str | None = None,
    cell_size: int | None = None,
    t_start: float = 0.0,
    t_end: float = 300.0,
    t_step: float = 10.0,
    temperatures: Sequence[float] | None = None,
    init_state: str | Sequence[str] = INIT_STATES,
    output_root: str | Path = "runs",
    run_name: str | None = None,
    save_plots: bool = True,
    show_plots: bool = False,
    exclude_inconsistent_pairs: bool = False,
    degenerate_pairs_from_symmetry: bool = False,
    offdiag_from_diagonal: bool = False,
    mirror_projection: bool = False,
    sigma: float = DEFAULT_SIGMA_MEV,
    b_field_mt: float = 0.0,
    direct: str = "gaussian",
    nogap: bool = False,
    processes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Pipeline body of :func:`run_full_pipeline` (DB logging already owned)."""

    section(LOGGER, "Load input data")
    init_states = list(dict.fromkeys([init_state] if isinstance(init_state, str) else init_state))
    # Names are checked against the spin once the couplings are loaded (step 6); here only their form
    unknown = [s for s in init_states if s not in INIT_STATES and not str(s).startswith("ms_")]
    if unknown or not init_states:
        raise ValueError(f"init_state must be one or more of {', '.join(INIT_STATES)}, got {init_state!r}")
    # ── 1. Resolve order and method ──────────────────────────────────────────
    # ``--order`` is a filter: which orders to analyze / look for. It accepts
    # one or more integers (1, 2); the legacy scalar 12 means "both".
    user_orders: list[int] | None = None
    if order is not None:
        user_orders = parse_orders(order) or None
    is_multi_sim = isinstance(sim_folder, (list, tuple)) and len(sim_folder) > 1
    combine_orders = (raw_zfs_file_1d is not None and raw_zfs_file_2d is not None) or is_multi_sim
    if combine_orders:
        order = 2 if order is None else order  # combined run is handled below
    elif order is None:
        if sim_folder is not None:
            s = str(sim_folder).lower()
            if any(k in s for k in ("second_order", "2d", "2nd")):
                order = 2
            else:
                order = 1
        elif raw_zfs_file is not None and any(k in str(raw_zfs_file).lower() for k in ("second_order", "2d", "2nd")):
            order = 2
        else:
            order = 1

    if user_orders is not None and len(user_orders) == 1:
        # A single explicitly requested order pins the parsing/branch scalar.
        order = user_orders[0]

    # zfs_folder None: the parser takes the method's ground-state folder (ZFS_AO / ZFS_UO, or a legacy name)
    calc_method = normalize_calc_method(calc_method) or calc_method

    raw_data: RawZFSData | None = None
    spectrum: PhononSpectrum | None = None
    coupling_data: SpinPhononCouplingData | None = None

    # ── 2. Ingest Input Data ─────────────────────────────────────────────────
    ph_path = None
    _zfs_paths: list[Path] = []
    if coupling_file is not None:
        coupling_data = SpinPhononCouplingData.load(coupling_file)
        if phonon_file is not None:  # the spectrum of the couplings, for the Debye fit and the zero-gap pairs
            ph_path = Path(phonon_file)
            spectrum = parse_phonon_data(ph_path)
        defect = coupling_data.defect or defect or "defect"
        cell_size = coupling_data.cell_size or cell_size or 0
        calc_method = coupling_data.calc_method or calc_method
        order = coupling_data.order or order
        dims = [1, 2] if coupling_data.has_second_order else [1]
        if user_orders is not None:
            _check_requested_orders(user_orders, has_1d=None, has_2d=coupling_data.has_second_order)
            analyzed = list(user_orders)
        else:
            analyzed = list(dims)
    else:
        raw_data, spectrum, ph_path = load_raw_inputs(
            sim_folder=sim_folder,
            raw_zfs_file=raw_zfs_file,
            raw_zfs_file_1d=raw_zfs_file_1d,
            raw_zfs_file_2d=raw_zfs_file_2d,
            phonon_file=phonon_file,
            calc_method=calc_method,
            zfs_folder=zfs_folder,
            order=order,
            pert_scale=pert_scale,
            defect=defect,
            cell_size=cell_size,
        )
        if combine_orders:
            order = 2  # both orders present; run combined analysis
        if not (raw_data.first_order or raw_data.second_order):
            raise ValueError(f"No perturbation tensors in the input ({raw_zfs_file or sim_folder}); nothing to analyze")
        defect = raw_data.defect or defect or "defect"
        cell_size = raw_data.cell_size or cell_size or 0

        # Resolve calc_method (avoid string "None")
        if calc_method in (None, "None", ""):
            if raw_data.calc_method not in (None, "None", ""):
                calc_method = raw_data.calc_method
            elif raw_zfs_file:
                from spinlabs.utils import relative_to_cwd

                paths = raw_zfs_file if isinstance(raw_zfs_file, (list, tuple)) else [raw_zfs_file]
                calc_method = method_from_path(" ".join(relative_to_cwd(p) for p in paths)) or calc_method

        # Orders actually present in the input data; ``dims`` is the single
        # source of truth for what the data contains, ``order`` keeps the
        # legacy scalar for parsing and branch selection below.
        dims: list[int] = []
        if raw_data is not None:
            if raw_data.has_second_order:
                dims.append(2)
            if len(raw_data.first_order) > 0:
                dims.append(1)
        if user_orders is not None:
            has_1d = bool(raw_data is not None and len(raw_data.first_order) > 0)
            has_2d = (raw_data is not None and raw_data.has_second_order) or (
                coupling_data is not None and coupling_data.has_second_order
            )
            _check_requested_orders(user_orders, has_1d=has_1d if raw_data is not None else None, has_2d=has_2d)
            # ``analyzed`` is what this run will actually compute and register:
            # the user filter intersected with reality (validated above).
            analyzed = list(user_orders)
        elif combine_orders or (raw_data is not None and raw_data.has_second_order):
            order = 2
        elif raw_data is not None and raw_data.order is not None and str(raw_data.order) != "None":
            order = int(raw_data.order)
        elif raw_zfs_file is not None and any(k in str(raw_zfs_file).lower() for k in ("2d", "second_order", "2nd")):
            order = 2
        elif raw_data is not None and len(raw_data.first_order) > 0:
            order = 1
        # No explicit filter: analyze everything the data contains.
        if user_orders is None:
            analyzed = (
                list(dims)
                if dims
                else ([1, 2] if (coupling_data is not None and coupling_data.has_second_order) else [1])
            )

    # ── 2b. Registry: record input files so future lookups and queries work ──
    reg = ensure_db()
    if isinstance(raw_zfs_file, (list, tuple)):
        _zfs_paths = [Path(p) for p in raw_zfs_file]
    elif raw_zfs_file:
        _zfs_paths = [Path(raw_zfs_file)]
    _zfs_paths += [Path(p) for p in (raw_zfs_file_1d, raw_zfs_file_2d) if p]
    for p in _zfs_paths:
        # A packaged file registered by `spinlabs package` keeps its richer
        # metadata (pert_order/pert_scale/calc_method); don't overwrite it with
        # a bare 'raw_zfs' row just because the pipeline read the file.
        cur = reg.execute("SELECT kind FROM files WHERE path = ?", (str(Path(p).resolve()),))
        row = cur.fetchone()
        if row is not None and row[0] == "packaged_zfs":
            continue
        register_file(reg, p, "raw_zfs", defect=str(defect), cell_size=cell_size, calc_method=calc_method)
    if coupling_file is not None:
        register_file(
            reg, coupling_file, "coupling", defect=str(defect), cell_size=cell_size, calc_method=calc_method
        )
    if ph_path is not None and ph_path.exists():
        register_file(reg, ph_path, "phonon", defect=str(defect), cell_size=cell_size)

    # ── 3. Create Unique Run Folder ──────────────────────────────────────────
    pert_eff = (
        pert_scale
        if pert_scale is not None
        else (raw_data.pert_scale if raw_data else coupling_data.pert_scale)
    )
    run_dir = get_unique_run_dir(
        output_root=output_root,
        defect=str(defect),
        cell_size=cell_size,
        calc_method=calc_method,
        order=order,
        pert_scale=pert_eff,
        run_name=run_name,
    )
    name = f"{defect}_{cell_size} {calc_method}"  # names the data in every chapter below
    LOGGER.info(f"data: {name}, orders {sorted(analyzed)}")
    LOGGER.info(f"run folder: {run_dir}")

    # ── 4. Save Raw ZFS Data (if generated/loaded) ───────────────────────────
    raw_path = run_dir / "raw_zfs_data.npz"
    if raw_data is not None:
        raw_data.save(raw_path, spectrum=spectrum)
        LOGGER.info(f"saved raw ZFS data: {raw_path}")

    # ── 5. Calculate Spin-Phonon Couplings ───────────────────────────────────
    section(LOGGER, f"Spin-phonon coupling: {name}")
    coupling_path = run_dir / "spin_phonon_coupling.npz"
    inconsistent_pairs: list[tuple[int, int, float, float]] = []
    symmetry_derived_pairs: list[tuple[int, int]] = []
    mirror_projected: list[int] = []
    mirror_projected_central: list[int] = []
    mirror_inherited: list[tuple[int, int]] = []
    mirror_uncorrected: list[int] = []
    mirror_projected_pairs: list[tuple[int, int]] = []
    offdiag_filled = offdiag_filled_a_x_e = 0
    if coupling_data is not None:
        coupling_data.save(coupling_path)
        LOGGER.info(f"saved coupling data (copied from the input): {coupling_path}")
    else:
        manager = build_manager(
            raw_data,
            spectrum,
            calc_method=calc_method or None,
            exclude_inconsistent_pairs=exclude_inconsistent_pairs,
            degenerate_pairs_from_symmetry=degenerate_pairs_from_symmetry,
            offdiag_from_diagonal=offdiag_from_diagonal,
            mirror_projection=mirror_projection,
        )
        out_base = str(run_dir / "spin_phonon_coupling")
        has_both = bool(manager.zfs_tensors_2d and manager.zfs_tensors)

        # ``analyzed`` drives which analyses run: the user filter (or, when no
        # filter was given, everything the data contains).
        if 1 in analyzed and 2 in analyzed and has_both:
            # Combined 1d + 2d analysis: compute both and save in one file.
            manager.process_both_orders(output_filename=out_base)
        elif 2 in analyzed and manager.zfs_tensors_2d:
            manager.process_second_order_perturbations(output_filename=out_base)
        elif 1 in analyzed:
            manager.process_first_order_perturbations(output_filename=out_base)
        elif manager.zfs_tensors_2d:
            manager.process_second_order_perturbations(output_filename=out_base)
        else:
            manager.process_first_order_perturbations(output_filename=out_base)
        coupling_data = SpinPhononCouplingData.load(coupling_path)
        inconsistent_pairs = manager.inconsistent_pairs
        symmetry_derived_pairs = manager.symmetry_derived_pairs
        offdiag_filled = manager.n_offdiag_filled
        offdiag_filled_a_x_e = manager.n_offdiag_filled_a_x_e
        mirror_projected = manager.mirror_projected
        mirror_projected_central = manager.mirror_projected_central
        mirror_inherited = manager.mirror_inherited
        mirror_uncorrected = manager.mirror_uncorrected
        mirror_projected_pairs = manager.mirror_projected_pairs

    # ── 6. Transition Rates Calculation ──────────────────────────────────────
    # Initial states against the spin of the couplings, for every spin (S = 1 included), before any rates
    spin = float(coupling_data.spin) if coupling_data is not None and coupling_data.spin is not None else 1.0
    if spin != 1.0 and init_states == list(INIT_STATES):  # the S = 1 default: use this spin's states
        init_states = list(spin_init_states(spin))
        LOGGER.info(f"spin S = {spin:g}: initial states {', '.join(init_states)}")
    unknown = [s for s in init_states if s not in init_populations(spin)]
    if unknown:
        raise ValueError(
            f"init_state {', '.join(unknown)} is not a state of spin {spin:g}: {', '.join(init_populations(spin))}"
        )
    temps = temperature_grid(t_start, t_end, t_step, temperatures)
    processes = tuple(ALL_PROCESSES if processes is None else processes)
    section(
        LOGGER,
        f"Transition rates: {name}, {len(temps)} temperatures, sigma {sigma:g} meV, direct {direct}, "
        f"{'zero-gap pairs left out' if nogap else 'all pairs'}, T1 from {' + '.join(processes)}",
    )
    if (direct == "debye" or nogap) and spectrum is None:
        raise ValueError(
            "direct='debye' and nogap need the phonon spectrum of the couplings: give a phonon file (-ph), "
            "or use direct='gaussian' without nogap"
        )
    started = time.perf_counter()
    valid_temps_arr, rate_results, directional_results = compute_rates(
        coupling_path,
        temps,
        sigma=sigma,
        two_phonon_file=two_phonon_file,
        has_second_order=coupling_data is not None and coupling_data.has_second_order,
        degenerate_groups=(spectrum.deg_groups or []) if nogap else None,
        direct=direct,
        b_field_mt=b_field_mt,
        spectrum=spectrum,
        processes=processes,
    )

    # Save rates
    rates_path = run_dir / "transition_rates.npz"
    np.savez(
        rates_path,
        defect=defect,
        cell_size=cell_size,
        calc_method=calc_method,
        pert_scale=raw_data.pert_scale if raw_data else coupling_data.pert_scale,
        spin=spin,
        temperatures=valid_temps_arr,
        **rate_results,
    )

    dir_rates_path = run_dir / "directional_rates.npz"
    np.savez(
        dir_rates_path,
        defect=defect,
        cell_size=cell_size,
        calc_method=calc_method,
        pert_scale=raw_data.pert_scale if raw_data else coupling_data.pert_scale,
        spin=spin,
        temperatures=valid_temps_arr,
        **directional_results,
    )
    LOGGER.info(f"saved transition rates: {rates_path} ({time.perf_counter() - started:.1f} s)")
    LOGGER.info(f"saved directional rates: {dir_rates_path}")

    # ── 7. Population Relaxation Dynamics & T1 Times ─────────────────────────
    # Only this step depends on the initial state, so every state shares the
    # run directory (and the couplings/rates above) and gets its own T1 file.
    section(LOGGER, f"T1 relaxation: {name}, initial state(s) {', '.join(init_states)}")
    t1_paths: dict[str, Path] = {}
    for state in init_states:
        started = time.perf_counter()
        t1_fit_arr, t1_eig_arr = solve_t1(dir_rates_path, state)
        rates_fit = np.where(np.isfinite(t1_fit_arr) & (t1_fit_arr > 0), 1.0 / t1_fit_arr, np.nan)
        rates_eig = np.where(np.isfinite(t1_eig_arr) & (t1_eig_arr > 0), 1.0 / t1_eig_arr, np.nan)

        t1_path = run_dir / t1_file_name(state)
        np.savez(
            t1_path,
            defect=defect,
            cell_size=cell_size,
            calc_method=calc_method,
            order=analyzed,
            init_state=state,
            spin=spin,
            pert_scale=pert_eff if pert_eff is not None else np.nan,
            sigma_mev=sigma,
            temperatures=valid_temps_arr,
            t1_fit=t1_fit_arr,
            t1_eigenval=t1_eig_arr,
            rates_fit=rates_fit,
            rates_eigenval=rates_eig,
        )
        t1_paths[state] = t1_path
        LOGGER.info(f"saved T1 ({state}): {t1_path} ({time.perf_counter() - started:.1f} s)")

    # ── 8. Summary and Metadata ──────────────────────────────────────────────
    run_info = {
        "defect": defect,
        "cell_size": cell_size,
        "calc_method": calc_method,
        "order": analyzed,
        "timestamp": datetime.now().isoformat(),
        "inputs": {
            "sim_folder": str(sim_folder) if sim_folder else None,
            "raw_zfs_file": str(raw_zfs_file) if raw_zfs_file else None,
            "coupling_file": str(coupling_file) if coupling_file else None,
            "phonon_file": str(phonon_file) if phonon_file else None,
            "two_phonon_file": str(two_phonon_file) if two_phonon_file else None,
        },
        "outputs": {
            "raw_zfs_data": str(raw_path) if raw_data else None,
            "spin_phonon_coupling": str(coupling_path),
            "transition_rates": str(rates_path),
            "directional_rates": str(dir_rates_path),
            "t1_relaxation": {state: str(p) for state, p in t1_paths.items()},
        },
        "temperatures": {
            "min": float(np.min(valid_temps_arr)),
            "max": float(np.max(valid_temps_arr)),
            "count": len(valid_temps_arr),
            "points": len(valid_temps_arr),
        },
        "init_state": init_states,
        "sigma_mev": sigma,
        "b_field_mt": b_field_mt,
        "direct": direct,
        "nogap": nogap,
        "processes": list(processes),
        # Second-order entries departing from the first-order expectation (run folders, 1-based).
        "inconsistent_second_order": {
            "excluded": bool(inconsistent_pairs) and exclude_inconsistent_pairs,
            "pairs": [
                {"pair": f"{i + 1}_{j + 1}", "alpha": round(a, 3), "remainder_mhz": round(r, 3)}
                for i, j, a, r in inconsistent_pairs
            ],
        },
        # Degenerate (Ex, Ey) pairs (1-based modes) whose couplings came from the Ex-Ex curvature.
        "degenerate_pairs_from_symmetry": {
            "enabled": degenerate_pairs_from_symmetry,
            "pairs": [f"{x + 1}_{y + 1}" for x, y in symmetry_derived_pairs],
        },
        # Second-order pairs i != j not computed, approximated from the diagonal couplings: same-type
        # pairs as sqrt(V_ii V_jj), A x E pairs as sqrt(V00_aa V_ee) (counted in both numbers).
        "offdiag_from_diagonal": {
            "enabled": offdiag_from_diagonal,
            "pairs_filled": offdiag_filled,
            "a_x_e_pairs_filled": offdiag_filled_a_x_e,
        },
        # Forward diagonal second differences with their odd-in-Q error removed by mirror symmetry
        # (1-based modes): projected (mirror-odd), even partners given their odd twin's couplings,
        # and E diagonals that could not be corrected.
        "mirror_projection": {
            "enabled": mirror_projection,
            "projected": [i + 1 for i in mirror_projected],
            # central diagonals of mirror-aligned modes, the noise in their forbidden part removed
            "projected_central": [i + 1 for i in mirror_projected_central],
            "inherited": [f"{i + 1}<-{t + 1}" for i, t in mirror_inherited],
            "uncorrected": [i + 1 for i in mirror_uncorrected],
            # computed off-diagonal pairs projected on their s_i s_j parity part (count; 1-based pairs in the log)
            "projected_pairs": len(mirror_projected_pairs),
        },
    }

    info_path = run_dir / "run_info.json"
    with open(info_path, "w") as f:
        json.dump(run_info, f, indent=2)

    # ── 8b. Registry ──
    # The runs table is the only index: one row per analysis run, carrying
    # the metadata the old runs_index.csv used to hold.
    reg = ensure_db()
    run_id = register_run(
        reg,
        run_dir=run_dir,
        zfs_files=[str(Path(p).resolve()) for p in _zfs_paths] if raw_data is not None else None,
        phonon_file=ph_path if ph_path is not None else None,
        method=calc_method,
        init_state=init_states,
        defect=str(defect),
        cell=cell_size,
        order=analyzed,
        pert=pert_eff,
        temp_min=float(np.min(valid_temps_arr)),
        temp_max=float(np.max(valid_temps_arr)),
        n_temps=len(valid_temps_arr),
        npz_files=[p.name for p in sorted(run_dir.glob("*.npz"))],
        git_hash=_git_hash(),
    )
    reg.commit()
    set_db_run_id(run_id)
    LOGGER.debug(f"registered run {run_id}: {run_dir}")

    # Mark the run failed on any unhandled error so queries don't skip
    # files that were never fully analyzed.
    try:
        # ── 9. Optional Plotting ─────────────────────────────────────────────────
        figures_saved = []
        if save_plots:
            fig_dir = run_dir / "figures"
            fig_dir.mkdir(exist_ok=True)
            section(LOGGER, f"Figures: {name}")

            # Coupling plots (1D and 2D diagonal)
            try:
                coupling_display = coupling_data.to_unit("MHz").frequencies_to_unit("meV")

                # 1D coupling plot
                fig_c1, _, _ = plot_1d_spectral_functions(
                    frequencies_mev=coupling_display.frequencies,
                    V_0_0=coupling_display.V_0_0,
                    V_p_m=coupling_display.V_p_m,
                    V_0_pm=coupling_display.V_0_pm,
                    order=1,
                )
                fc1_path = fig_dir / "coupling_spectral_1d.png"
                fig_c1.savefig(fc1_path, dpi=300)
                figures_saved.append(fc1_path)

                # Also save alias coupling_spectral.png for backward compatibility
                fc_path = fig_dir / "coupling_spectral.png"
                fig_c1.savefig(fc_path, dpi=300)
                figures_saved.append(fc_path)

                # 2D coupling plot (diagonal phonons i == j)
                if coupling_display.V2_0_0 is not None:
                    v2_00 = coupling_display.V2_0_0
                    v2_pm = coupling_display.V2_p_m
                    v2_0pm = coupling_display.V2_0_pm

                    v2_00_diag = np.diag(v2_00) if v2_00.ndim == 2 else v2_00
                    v2_pm_diag = (
                        np.diag(v2_pm)
                        if (v2_pm is not None and v2_pm.ndim == 2)
                        else (v2_pm if v2_pm is not None else np.zeros_like(v2_00_diag))
                    )
                    v2_0pm_diag = (
                        np.diag(v2_0pm)
                        if (v2_0pm is not None and v2_0pm.ndim == 2)
                        else (v2_0pm if v2_0pm is not None else np.zeros_like(v2_00_diag))
                    )

                    fig_c2, _, _ = plot_1d_spectral_functions(
                        frequencies_mev=coupling_display.frequencies,
                        V_0_0=v2_00_diag,
                        V_p_m=v2_pm_diag,
                        V_0_pm=v2_0pm_diag,
                        order=2,
                    )
                    fc2_path = fig_dir / "coupling_spectral_2d.png"
                    fig_c2.savefig(fc2_path, dpi=300)
                    figures_saved.append(fc2_path)
                for path in figures_saved:
                    LOGGER.info(f"saved figure: {path}")
            except Exception as e:
                LOGGER.warning(f"{name}: coupling plot failed: {e}")

            # Transition rate stacked plots
            try:
                fr_path = fig_dir / "transition_rates.png"
                plot_transition_rates_stacked(rates_path, output_path=fr_path)
                figures_saved.append(fig_dir / "transition_rates_0_1.png")
                figures_saved.append(fig_dir / "transition_rates_1_-1.png")
            except Exception as e:
                LOGGER.warning(f"{name}: transition rate plots failed: {e}")

            # T1 plot
            try:
                ft1_path = fig_dir / "t1_vs_temperature.png"
                plot_t1(list(t1_paths.values()), output_path=ft1_path, plain_name=True)
                figures_saved.append(ft1_path)
            except Exception as e:
                LOGGER.warning(f"{name}: T1 plot failed: {e}")

        LOGGER.info(f"run finished: {run_dir}")

        finish_run(reg, run_id, "done")
        reg.commit()

        return {
            "run_dir": run_dir,
            "run_info": run_info,
            "raw_zfs_path": raw_path if raw_data else None,
            "coupling_path": coupling_path,
            "rates_path": rates_path,
            "directional_rates_path": dir_rates_path,
            "t1_paths": t1_paths,
            "figures": figures_saved,
        }
    except Exception:
        finish_run(reg, run_id, 'failed')
        reg.commit()
        raise

