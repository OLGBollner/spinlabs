"""Production couplings, spectral functions, rates and T1 for the GUI's comparison tabs.

Every number comes from the production code in :mod:`spinlabs.pipeline`: ``coupling_manager`` builds the
couplings exactly as ``spinlabs run`` does (production options, the method read from the data),
``rate_series`` gives the rates and ``t1_details`` T1. The spectral functions are those the rates integrate:
the one-phonon density of |V|^2 and the two-phonon density of TransitionRate.pair_weights with the zero-gap
pairs left out. Nothing here imports Tk, so it runs headless (tests, and the GUI's worker process: the GUI
queues every computation on a separate process, ``worker_executor``, so the window never waits for numpy and
no Tk object is ever touched outside the Tk thread).

Building the couplings of a large cell takes on the order of a minute, so they are cached on disk under
``~/.spinlabs/gui_cache/``, keyed on the package's registered sha256 (registry.package_digest; a file
content hash for an unregistered package) and the coupling settings; the rates likewise, with sigma, the
direct model and the temperatures in the key.
"""

from __future__ import annotations

from concurrent.futures import BrokenExecutor, CancelledError, ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import threading

import numpy as np

from spinlabs import pipeline, registry
from spinlabs.methods import FUNCTIONAL_PBE
from spinlabs.models import PhononSpectrum, SpinPhononCouplingData
from spinlabs.relaxation_dynamics import init_populations
from spinlabs.spin import direction_key, spin_projections
from spinlabs.transition_rate import TransitionRate
from spinlabs.utils import MathUtils

# Channel -> (first-order key, second-order key) of a coupling file; the names of convergence_channels
CHANNELS = ("d0", "d1", "d2")
CHANNEL_KEYS = {"d0": ("V_0_0", "V2_0_0"), "d1": ("V_0_pm", "V2_0_pm"), "d2": ("V_p_m", "V2_p_m")}
CHANNEL_LABELS = {"d0": r"$\Delta 0$", "d1": r"$\Delta 1$", "d2": r"$\Delta 2$"}
SPIN_FLIP = ("d1", "d2")  # the channels that drive transitions (d0 only modulates the levels)
PAIR_TREATMENTS = tuple(pipeline.PAIR_MODES)
DIRECT_MODELS = ("debye", "gaussian")
# Rate processes shown: production total (direct + two-phonon), and each process alone
PROCESSES = {
    "total": pipeline.PRODUCTION_PROCESSES,
    "direct": ("first_order",),
    "two-phonon": ("two_phonon",),
    "Raman (1st order)": ("second_order",),
}
# T1 initial states: the lowest |m_s| (optically pumped), m_s = +S, and m_s = -S (differs from +S in a B field;
# for S = 3/2 the T1 states are the +-m doublets, so +S and -S are the same doublet)
T1_STATES = ("lowest |m_s|", "highest |m_s|", "m_s = -S")
_DATE = re.compile(r"(?<!\d)(\d{8})(?!\d)")


CACHE_FORMAT = 3  # bump when the layout of the cached files changes
KEEP_RESULTS = 3  # results kept in memory per kind (and T1 state); older ones come back from the disk cache
KEEP_COUPLING_FILES = 2  # coupling files kept loaded for the rates (one NV_512 file is ~60 MB)
_CODE_FINGERPRINT: str | None = None


def code_fingerprint() -> str:
    """A hash of the spinlabs code that computes couplings and rates (everything but the GUI, the CLI and the
    plotting), in the cache key: a change to that code recomputes instead of showing stale numbers."""
    global _CODE_FINGERPRINT
    if _CODE_FINGERPRINT is None:
        root = Path(pipeline.__file__).resolve().parent
        h = hashlib.sha1(f"format {CACHE_FORMAT}".encode())
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root)
            if rel.parts[0] in ("gui", "cli") or rel.name.startswith("plot"):
                continue
            h.update(str(rel).encode())
            h.update(path.read_bytes())
        _CODE_FINGERPRINT = h.hexdigest()[:16]
    return _CODE_FINGERPRINT


def default_cache_dir() -> Path:
    return Path.home() / ".spinlabs" / "gui_cache"


# ---------------------------------------------------------------------------------------------------- packages


@dataclass(frozen=True)
class ProductionPackage:
    """One production dataset: a packaged ZFS file, or a full-decontamination folder of sublevel files."""

    path: Path
    defect: str
    cell: int | None = None
    method: str | None = None
    step: float | None = None
    date: str = "unknown"
    # Whether it holds second-order data (pairs, or central -Q runs): without it there is no two-phonon spectral
    # function, rate or T1. Older first-order-only packages (*_1d.npz) and empty ones are not complete.
    complete: bool = True
    # Registry id (a full-decontamination set: its newest file). Within a setup the latest data is the latest
    # folder date, the id breaking ties (registry.version_key), as registry.find_packaged(latest=True) picks it.
    registered: int = 0
    # The AO dataset of a full-decontamination set: its high-spin sublevel file (e.g. ms_1), the m_s = S
    # determinant with the AO occupations, here on its own as an AO package (central differences, the set's step)
    sublevel: str | None = None
    # PBE or HSE06 (registry functional; rows from before it are PBE): one setup per functional, never mixed
    functional: str = FUNCTIONAL_PBE

    @property
    def functional_tag(self) -> str:
        """" HSE06" for a non-PBE package, "" for PBE: the labels name a functional other than the default."""
        return "" if self.functional == FUNCTIONAL_PBE else f" {self.functional}"

    @property
    def key(self) -> str:
        return str(self.path)

    @property
    def setup(self) -> tuple:
        """What the registry groups versions by: defect, cell, canonical method and step (and the functional,
        in setup_key)."""
        return (self.defect, self.cell or 0, str(registry._canonical(self.method) or ""),
                self.step if self.step is not None else float("nan"))

    @property
    def setup_key(self) -> str:
        defect, cell, method, step = self.setup
        source = "|FD" if self.sublevel else ""  # an FD set's AO data: its own setup, apart from AO packages
        functional = "" if self.functional == FUNCTIONAL_PBE else f"|{self.functional}"  # PBE keys as before
        return f"{defect}|{cell}|{method}|{step:g}{source}{functional}"

    @property
    def setup_label(self) -> str:
        defect, cell, method, step = self.setup
        cell_text = f" ({cell})" if cell else ""
        step_text = f" {step:g}" if self.step is not None else ""
        return f"{defect}{cell_text} {method or '?'}{step_text}{self.functional_tag}"

    @property
    def label(self) -> str:
        cell = f" ({self.cell})" if self.cell else ""
        step = f" {self.step:g}" if self.step is not None else ""
        source = f" (FD {self.sublevel})" if self.sublevel else ""
        return f"{self.defect}{cell} {self.method or '?'}{step}{source}{self.functional_tag}"

    @property
    def long_label(self) -> str:
        return f"{self.label} [{self.date}]"


def _date_of(path: Path) -> str:
    for part in reversed(Path(path).parts):
        match = _DATE.search(part)
        if match:
            return match.group(1)
    return "unknown"


def _has_second_order(pert_order) -> bool:
    """Whether a registry pert_order ('[1, 2]', '[1]', legacy 12 or None) includes the second order."""
    text = str(pert_order or "")
    return "2" in text  # '[1, 2]' and the legacy '12'; '[1]' is first order only


def production_packages(conn=None, *, complete_only: bool = True) -> list[ProductionPackage]:
    """Every registered production dataset that still exists: packaged ZFS files, and full-decontamination
    sets (their sublevel files grouped by folder), sorted by defect, cell, method and date.

    ``complete_only`` (default) leaves out the packages without second-order data (registry pert_order [1]:
    the older first-order-only *_1d.npz files, and empty ones): they have no two-phonon spectral function,
    rates or T1. Central-difference packages are complete (their second order comes from the -Q runs).
    """
    conn = conn or registry.ensure_db()
    rows = conn.execute(
        "SELECT id, kind, path, defect, cell_size, calc_method, pert_scale, pert_order, spin_sublevel, functional "
        "FROM files "
        "WHERE kind IN ('packaged_zfs', 'packaged_zfs_sublevel')"
    ).fetchall()
    out: dict[str, ProductionPackage] = {}
    sublevel_files: dict[str, list[tuple]] = {}  # set folder -> (file, sublevel, row id, complete) of its files
    for row_id, kind, path, defect, cell, method, step, pert_order, sublevel, functional in rows:
        complete = _has_second_order(pert_order)
        path = Path(path)
        if kind == "packaged_zfs_sublevel":
            if path.exists():
                sublevel_files.setdefault(str(path.parent), []).append(
                    (path, sublevel or _sublevel_name(path), int(row_id), complete))
            path = path.parent  # the set is the folder of its sublevel files
            method = method or "full_decont"
        if not path.exists():
            continue
        try:
            step = float(step) if step is not None else None
        except (TypeError, ValueError):
            step = None
        previous = out.get(str(path))
        out[str(path)] = ProductionPackage(
            path=path, defect=str(defect or "?"), cell=int(cell) if cell else None, method=method, step=step,
            date=_date_of(path), complete=complete and (previous is None or previous.complete),
            registered=max(int(row_id), previous.registered if previous else 0),
            functional=functional or FUNCTIONAL_PBE,
        )
    # Each full-decontamination set's AO data: its high-spin sublevel file on its own
    for folder, files in sublevel_files.items():
        fd = out.get(folder)
        high = _high_spin_file([(f, name) for f, name, _row, _complete in files])
        if fd is None or high is None:
            continue
        path, name = high
        row_id, complete = next((r, c) for f, _n, r, c in files if f == path)
        out[str(path)] = ProductionPackage(path=path, defect=fd.defect, cell=fd.cell, method="AO", step=fd.step,
                                           date=fd.date, complete=complete, registered=row_id, sublevel=name,
                                           functional=fd.functional)
    # Filtered after a decontamination set's sublevel files are merged: one first-order-only file makes the set
    # incomplete
    packages = [p for p in out.values() if p.complete or not complete_only]
    packages.sort(key=lambda p: registry.version_key(p.path, p.registered), reverse=True)  # newest first per setup
    return sorted(packages, key=lambda p: (p.defect, p.cell or 0, p.setup[2], p.step if p.step is not None else -1))


def _sublevel_name(path: Path) -> str | None:
    """The spin_sublevel a package file records (for registry rows from before the registry stored it)."""
    try:
        with np.load(str(path), allow_pickle=True) as data:
            return str(data["spin_sublevel"]) if "spin_sublevel" in data.files else None
    except Exception:  # noqa: BLE001 -- an unreadable file has no sublevel to offer
        return None


def _high_spin_file(files: list[tuple[Path, str | None]]) -> tuple[Path, str] | None:
    """(file, sublevel name) of a full-decontamination set's m_s = S sublevel (spinlabs.decont.high_spin), from
    (file, sublevel name) pairs."""
    from spinlabs.decont import high_spin, sublevel_info

    names = {}
    for path, name in files:
        if name is None:
            continue
        try:
            sublevel_info(name)
        except ValueError:
            continue
        names[name] = path
    if not names:
        return None
    name = high_spin(names)
    return names[name], name


def production_setups(packages: list[ProductionPackage]) -> dict[str, list[ProductionPackage]]:
    """The packages grouped by setup (defect, cell, method, step, functional) as the registry groups them, each group
    newest first: its first package is the latest data for that setup (registry ``--latest``)."""
    groups: dict[str, list[ProductionPackage]] = {}
    for package in packages:
        groups.setdefault(package.setup_key, []).append(package)
    for versions in groups.values():
        versions.sort(key=lambda p: registry.version_key(p.path, p.registered), reverse=True)
    return groups


def version_labels(versions: list[ProductionPackage]) -> list[str]:
    """Dropdown labels of a setup's versions (newest first): the date, the file name when dates repeat."""
    dates = [p.date for p in versions]
    labels = []
    for index, package in enumerate(versions):
        label = package.date if dates.count(package.date) == 1 else f"{package.date} · {package.path.name}"
        labels.append(f"{label} (latest)" if index == 0 else label)
    return labels


def package_for_path(path: Path) -> ProductionPackage:
    """A package opened by hand: the registry's description if it is registered, else its own metadata.

    Raises ValueError for a package without second-order data (nothing to compare beyond the first order).
    """
    path = Path(path).expanduser().resolve()
    from spinlabs.models import RawZFSData

    first = sorted(path.glob("*.npz"))[0] if path.is_dir() else path
    raw = RawZFSData.load(first)
    if not (raw.second_order or raw.first_order_minus):
        what = "no ZFS data at all (an empty package)" if not raw.first_order else "first-order data only"
        raise ValueError(f"{path.name} has {what}: no second-order couplings, so no two-phonon spectral function, "
                         "rates or T1. Use the package of the same step with both orders (*_12d.npz or central).")
    for package in production_packages(complete_only=False):
        if package.path == path:
            return package
    if not path.is_dir() and raw.spin_sublevel:  # one sublevel file of a full-decontamination set
        from spinlabs.decont import sublevel_info

        ms, flipped = sublevel_info(raw.spin_sublevel)
        if flipped is not None or (raw.spin is not None and abs(ms - float(raw.spin)) > 1e-9):
            raise ValueError(f"{path.name} is the spin-flip sublevel {raw.spin_sublevel} of a full-decontamination "
                             "set: not a dataset on its own. Open the set's folder (FD), or its m_s = S file (AO).")
        return ProductionPackage(
            path=path, defect=str(raw.defect or path.stem), cell=int(raw.cell_size) if raw.cell_size else None,
            method="AO", step=float(raw.pert_scale) if raw.pert_scale is not None else None, date=_date_of(path),
            sublevel=raw.spin_sublevel,
        )
    method = "full_decont" if path.is_dir() else raw.calc_method
    return ProductionPackage(
        path=path, defect=str(raw.defect or path.stem), cell=int(raw.cell_size) if raw.cell_size else None,
        method=method, step=float(raw.pert_scale) if raw.pert_scale is not None else None, date=_date_of(path),
    )


def package_digest(path: Path) -> str:
    """Content key of a package: its registered sha256 (re-hashed when rewritten), else a hash of its bytes."""
    try:
        return registry.package_digest(registry.ensure_db(), path)
    except registry.UnregisteredPackageError:
        h = hashlib.sha256()
        files = sorted(Path(path).glob("*.npz")) if Path(path).is_dir() else [Path(path)]
        for f in files:
            h.update(f.name.encode())
            h.update(f.read_bytes())
        return h.hexdigest()


# ---------------------------------------------------------------------------------------------------- experiment

# <root>/experimental_data/<defect>/*.csv: spinlabs.experimental


@dataclass(frozen=True)
class ExperimentSeries:
    """One digitized experimental series of a defect, in K and Hz (rates) or s (T1)."""

    defect: str
    source: str  # the CSV's file name, e.g. Author_2000
    label: str  # the series name in the CSV, e.g. sample_a, omega
    kind: str  # "relaxation" (T1 or 1/T1 of a polarized state), "omega" (0 <-> +-1) or "gamma" (+1 <-> -1)
    citation: str
    x: np.ndarray  # K
    y: np.ndarray  # Hz for omega/gamma; s (T1) for relaxation

    @property
    def key(self) -> str:
        return f"{self.defect}/{self.source}/{self.label}"

    @property
    def legend(self) -> str:
        name = {"omega": "Ω", "gamma": "γ"}.get(self.kind, self.label)
        return f"{self.citation} {name}".strip()


def experiment_folder(defect: str, near: Path | None = None, root: str | Path | None = None) -> Path | None:
    """``experimental_data/<defect>`` in the working directory or a parent of ``near`` (the package: the data
    tree lives next to it in the repository). ``root``: an experimental-data folder chosen instead (holding one
    ``<defect>/`` folder per defect); only that one is looked in."""
    from spinlabs.experimental import find_experiment_folder

    return find_experiment_folder(defect, near=near, root=root)


def experimental_series(defect: str, near: Path | None = None, root: str | Path | None = None) -> list[ExperimentSeries]:
    """Every experimental series of ``defect`` (none without a folder): relaxation data as T1 (s), Omega and
    gamma as rates (Hz), temperatures in K, positive values only. ``root`` as in :func:`experiment_folder`."""
    from spinlabs.experimental import load_experimental_data

    folder = experiment_folder(defect, near, root)
    if folder is None:
        return []
    out = []
    for source, series_list in load_experimental_data(folder).items():
        for s in series_list:
            s = s.to_units(x_unit="K", y_unit="s" if s.kind == "relaxation" else "Hz")
            keep = np.isfinite(s.y) & (s.y > 0)
            out.append(ExperimentSeries(defect, source, s.label, s.kind, s.citation or source.replace("_", " "),
                                        np.asarray(s.x[keep], dtype=float), np.asarray(s.y[keep], dtype=float)))
    return out


def experiment_rates(series: list[ExperimentSeries], channel: str) -> list[ExperimentSeries]:
    """The measured single-transition rates of a spin-flip channel: Omega for Delta1 (the m_s 1 -> 0 rate of the
    Rates view), gamma for Delta2 (1 -> -1). S = 1 defects only (that is what Omega and gamma name)."""
    kind = {"d1": "omega", "d2": "gamma"}.get(channel)
    return [s for s in series if s.kind == kind and len(s.x)]


def experiment_t1(series: list[ExperimentSeries], which: str) -> list[tuple[ExperimentSeries, np.ndarray, np.ndarray]]:
    """(series, temperatures, T1 in s) to draw with the computed T1 of initial state ``which`` (T1_STATES).

    The relaxation data are the T1 of the polarization the experiment prepares (optical pumping: the lowest
    |m_s|), so they are drawn for that state only. Omega and gamma of a source give T1 of any S = 1 state by the
    rate-equation solver (spinlabs.experimental.t1_from_rates), drawn as a series of the Omega entry.
    """
    from spinlabs.experimental import ExperimentalSeries as Raw, t1_from_rates

    out = []
    if which == T1_STATES[0]:
        out += [(s, s.x, s.y) for s in series if s.kind == "relaxation" and len(s.x)]
    by_source: dict[tuple, dict[str, ExperimentSeries]] = {}
    for s in series:
        if s.kind in ("omega", "gamma") and len(s.x):
            by_source.setdefault((s.defect, s.source), {})[s.kind] = s
    state = initial_state(1.0, which)
    for rates in by_source.values():
        if "omega" not in rates or "gamma" not in rates:
            continue
        omega, gamma = rates["omega"], rates["gamma"]
        try:
            t1 = t1_from_rates(Raw(omega.label, omega.x, omega.y, "K", "Hz", omega.source, "omega"),
                               Raw(gamma.label, gamma.x, gamma.y, "K", "Hz", gamma.source, "gamma"), state)
        except ValueError:  # Omega and gamma share no temperature range
            continue
        label = f"T1 {state} from Ω, γ"
        out.append((ExperimentSeries(omega.defect, omega.source, label, "relaxation", omega.citation, t1.x, t1.y),
                    t1.x, t1.y))
    return out


# ---------------------------------------------------------------------------------------------------- settings


@dataclass
class Settings:
    """What the couplings and rates of a comparison are computed with (production defaults)."""

    pairs: str = "sqrt-bg"  # the paper's production pair treatment (pipeline.PAIR_MODES)
    mirror_projection: bool = pipeline.PRODUCTION_COUPLING_OPTIONS["mirror_projection"]
    direct: str = pipeline.PRODUCTION_DIRECT
    sigma: float = pipeline.DEFAULT_SIGMA_MEV
    t_min: float = 5.0
    t_max: float = pipeline.PRODUCTION_T_END
    t_step: float = pipeline.PRODUCTION_T_STEP
    b_field_mt: float = 0.0  # axial magnetic field (mT): Zeeman-splits +m and -m, moves every gap
    # the modes kept by IPR (ipr_min <= IPR <= ipr_max; None: no bound): every result uses only those modes
    ipr_min: float | None = None
    ipr_max: float | None = None
    # the spectral functions of the couplings per dimensionless phonon coordinate q = Q sqrt(2 omega / hbar) (as
    # the rates use them: True), or with that sqrt(hbar / 2 omega) per mode taken out (dD/dQ). Spectral only
    zero_point: bool = True
    # keep the pairs at zero frequency gap by symmetry in the two-phonon rates, T2's dephasing and the 2D spectral
    # function (pipeline.zero_gap_pairs_left_out: one switch for T1 and T2); the diagonal treatment always keeps them
    keep_zero_gap: bool = False

    def __post_init__(self):
        if self.pairs not in PAIR_TREATMENTS:
            raise ValueError(f"pair treatment must be one of {', '.join(PAIR_TREATMENTS)}, got {self.pairs!r}")
        if self.direct not in DIRECT_MODELS:
            raise ValueError(f"direct model must be one of {', '.join(DIRECT_MODELS)}, got {self.direct!r}")
        if not self.sigma > 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        if not (0 < self.t_min < self.t_max and self.t_step > 0):
            raise ValueError("temperatures: need 0 < T min < T max and a positive step")
        if not np.isfinite(self.b_field_mt):
            raise ValueError(f"B must be a number of mT, got {self.b_field_mt}")
        for bound in (self.ipr_min, self.ipr_max):
            if bound is not None and not 0 < bound <= 1:
                raise ValueError(f"an IPR bound must lie in (0, 1], got {bound}")
        if self.ipr_min is not None and self.ipr_max is not None and not self.ipr_min < self.ipr_max:
            raise ValueError(f"the IPR range needs min < max, got {self.ipr_min} and {self.ipr_max}")

    @property
    def temperatures(self) -> np.ndarray:
        return np.arange(self.t_min, self.t_max + 0.5 * self.t_step, self.t_step)

    @property
    def ipr_range(self) -> tuple[float, float] | None:
        """(lowest, highest) IPR of the modes kept, or None when every mode is kept."""
        if self.ipr_min is None and self.ipr_max is None:
            return None
        return (0.0 if self.ipr_min is None else float(self.ipr_min), np.inf if self.ipr_max is None else float(self.ipr_max))

    def coupling_key(self) -> tuple:
        key = (self.pairs, bool(self.mirror_projection))
        return key + (("ipr", *self.ipr_range),) if self.ipr_range else key  # every mode: the earlier cache keys

    def rate_key(self) -> tuple:
        key = (*self.coupling_key(), self.direct, float(self.sigma), float(self.t_min), float(self.t_max),
               float(self.t_step))
        key = key + (float(self.b_field_mt),) if self.b_field_mt else key  # B = 0 keeps the earlier cache keys
        return key + ("zero_gap",) if self.keep_zero_gap else key

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> Settings:
        known = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        try:
            return cls(**known)
        except (TypeError, ValueError):
            return cls()


# ---------------------------------------------------------------------------------------------------- results


@dataclass
class Couplings:
    """Production couplings of one package, in MHz (energies in meV)."""

    frequencies: np.ndarray
    first: dict[str, np.ndarray]  # channel -> |V| per mode
    second: dict[str, np.ndarray]  # channel -> V2 (N x N), the fill included
    symmetries: list[str]
    deg_groups: list[list[int]]
    spin: float
    convention: str
    phonon_file: str | None
    coupling_path: Path  # the coupling file of every mode as the manager wrote it (J); the rates zero those not kept
    spectrum_path: Path  # its phonon spectrum (labels, groups), for the Debye direct rate
    iprs: np.ndarray | None = None  # inverse participation ratio per mode (None: the spectrum has no eigenvectors)
    kept: np.ndarray | None = None  # the modes in the IPR range (bool per mode; None: every mode)
    # with an IPR range, the couplings of every mode before it zeroed those outside (to draw them faded)
    unfiltered_first: dict[str, np.ndarray] | None = None
    unfiltered_second: dict[str, np.ndarray] | None = None

    def kept_iprs(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(energies, IPR) of the modes kept, or None without the IPR."""
        if self.iprs is None:
            return None
        keep = np.ones(len(self.frequencies), bool) if self.kept is None else self.kept
        return self.frequencies[keep], self.iprs[keep]


@dataclass
class Rates:
    temperatures: np.ndarray
    rates: dict[str, dict[str, np.ndarray]]  # process -> direction -> 1/s
    spin: float
    zfs_mev: float
    direct: str  # the direct model used (gaussian when Debye could not be fitted)
    warnings: list[str] = field(default_factory=list)
    b_field_mt: float = 0.0
    # pure dephasing per coherence (pipeline.coherence_key) and the zero-gap pairs' part of it (1/s)
    dephasing: dict[str, np.ndarray] | None = None
    dephasing_zero_gap: dict[str, np.ndarray] | None = None
    zero_gap_kept: bool = False
    # D(T) - D(0) from the second-order Delta0 couplings (pipeline.zfs_thermal_shift), MHz per temperature
    d_shift_mhz: np.ndarray | None = None
    d_zero_point_mhz: float = 0.0
    d_unsigned: int = 0  # modes left out of it: no tensor to sign their V2_00

    def total(self, processes) -> dict[str, np.ndarray]:
        directions = next(iter(self.rates.values())).keys()
        return {d: sum(np.asarray(self.rates[p][d], dtype=float) for p in processes) for d in directions}

    def series(self) -> pipeline.RateSeries:
        """As a pipeline.RateSeries (for pipeline.t2_series)."""
        return pipeline.RateSeries(self.temperatures, self.rates, {}, self.spin, self.zfs_mev, dephasing=self.dephasing,
                                   dephasing_zero_gap=self.dephasing_zero_gap, zero_gap_kept=self.zero_gap_kept)


def zero_point_amplitude(frequencies_mev) -> np.ndarray:
    """sqrt(hbar / 2 omega) of each mode in Angstrom sqrt(amu): the normal-coordinate length of one unit of the
    dimensionless phonon coordinate q = Q sqrt(2 omega / hbar) the couplings are per (PhononSpectrum.get_phonon_pert).
    inf for omega <= 0."""
    from scipy import constants as Cn

    from spinlabs.constants import CONSTANTS

    omega = np.asarray(frequencies_mev, float) * CONSTANTS["meV2rads"]
    with np.errstate(divide="ignore", invalid="ignore"):
        q0 = np.sqrt(Cn.hbar / (2.0 * omega)) / CONSTANTS["ang_amu2SI"]
    return np.where(omega > 0, q0, np.inf)


def per_normal_coordinate(c: Couplings) -> Couplings:
    """The couplings with the zero-point amplitude taken out: dD/dQ_i = V_i / sqrt(hbar / 2 omega_i) in
    MHz / (Angstrom sqrt(amu)), and the second order over both modes' (MHz / (Angstrom^2 amu)). A mode with
    omega <= 0 gets 0."""
    f = 1.0 / zero_point_amplitude(c.frequencies)
    pair = np.outer(f, f)

    def first(d):
        return None if d is None else {k: np.asarray(v, float) * f for k, v in d.items()}

    def second(d):
        return None if d is None else {k: np.asarray(v, float) * pair if np.ndim(v) == 2 else v for k, v in d.items()}

    return replace(c, first=first(c.first), second=second(c.second), unfiltered_first=first(c.unfiltered_first),
                   unfiltered_second=second(c.unfiltered_second))


def pair_kept(kept: np.ndarray) -> np.ndarray:
    """The second-order pairs (i, j) an IPR range keeps: those with at least one mode in it. A pair of a
    localized and a delocalized mode still moves the atoms near the defect, so it acts locally as well."""
    kept = np.asarray(kept, bool)
    return np.logical_or.outer(kept, kept)


def keep_modes(data: SpinPhononCouplingData, kept: np.ndarray) -> SpinPhononCouplingData:
    """``data`` with the couplings of the modes not ``kept`` zeroed: their first order, and the second-order
    pairs of two such modes (pair_kept). The modes stay (the same energies and indices), but add nothing to
    any rate beyond their pairs with kept modes."""
    kept = np.asarray(kept, bool)
    first = {k: np.where(kept, np.asarray(getattr(data, k)), 0) for k in ("V_0_0", "V_p_m", "V_0_pm")}
    second = {k: None if getattr(data, k) is None else np.where(pair_kept(kept), np.asarray(getattr(data, k)), 0)
              for k in ("V2_0_0", "V2_p_m", "V2_0_pm")}
    return replace(data, **first, **second)


# the IPR slider's track: 1 (one atom) down to 1/1000 (delocalized over a 1000-atom cell); a handle at the
# bottom end is no lower bound, so a larger cell's lowest IPRs are still kept
IPR_SLIDER_RANGE = (1e-3, 1.0)
IPR_SMEAR_REACH = 3.0  # the smeared IPR is left out (NaN) farther than this many sigma from every mode


def smeared_ipr(frequencies, iprs, res: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """The IPR with the spectral functions' Gaussian smearing (MathUtils.smear_data, same grid): the mean IPR of
    the modes near each energy, sum_i IPR_i g(w - w_i) / sum_i g(w - w_i), so the mode density does not enter.
    NaN where no mode lies within IPR_SMEAR_REACH sigma (there it would be the IPR of a far-off tail)."""
    omega, weighted = MathUtils.smear_data(frequencies, iprs, res, sigma)
    _omega, density = MathUtils.smear_data(frequencies, np.ones(len(frequencies)), res, sigma)
    floor = np.exp(-0.5 * IPR_SMEAR_REACH**2) / (sigma * np.sqrt(2 * np.pi))  # one mode's g at the reach
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(density >= floor, weighted / density, np.nan)
    return np.asarray(omega, dtype=float), np.asarray(mean, dtype=float)


def rate_direction(spin: float, channel: str, sign: int = 1) -> str:
    """The transition a channel's rate is shown for: from m = S down by 1 (d1) or 2 (d2), or with ``sign`` -1
    its mirror from m = -S up by 1 or 2.

    S = 1: 1 -> 0 (Omega) and 1 -> -1 (gamma), mirrors -1 -> 0 and -1 -> 1; S = 3/2: +3/2 -> +1/2 and
    +3/2 -> -1/2. Without a field the mirror rates are equal; at the temperatures shown each rate also equals
    its reverse (the levels are split by ~ D << kT).
    """
    top = max(spin_projections(spin))
    step = {"d1": 1, "d2": 2}[channel]
    if top - step < -top:
        raise ValueError(f"no {channel} transition for spin {spin:g}")
    return direction_key(sign * top, sign * (top - step))


def initial_state(spin: float, which: str) -> str:
    """The T1 initial state (relaxation_dynamics.init_populations names) of the lowest |m_s|, m_s = +S or
    m_s = -S: S = 1: ms_0, ms_1, ms_-1; S = 3/2: ms_pm1_2, ms_pm3_2, ms_pm3_2 (doublets). Lowest is the
    optically pumped state of NV- and V2."""
    states = list(init_populations(spin))
    if which == T1_STATES[0]:
        target = min(_abs_m(s) for s in states)
        return next(s for s in states if _abs_m(s) == target)
    target = max(_abs_m(s) for s in states)
    top = [s for s in states if _abs_m(s) == target]
    negative = [s for s in top if s.startswith("ms_-")]
    if which == T1_STATES[2] and negative:
        return negative[0]
    return next((s for s in top if not s.startswith("ms_-")), top[0])


def _abs_m(state: str) -> float:
    """|m| of a state name: ms_0, ms_1, ms_-1, ms_pm1_2, ms_pm3_2, ..."""
    text = state.removeprefix("ms_").removeprefix("pm")
    if "_" in text:
        num, den = text.split("_")
        return abs(float(num) / float(den))
    return abs(float(text))


# ---------------------------------------------------------------------------------------------------- session


class ProductionSession:
    """The couplings, spectral functions, rates and T1 of one package, computed on demand and cached.

    Each ``compute_*`` method runs the work and returns the result (call it from a worker thread); ``get``
    returns a finished result, or None after queueing the work on ``executor`` (the GUI polls). Results are
    kept in memory per settings key, and the couplings and rates on disk as well.
    """

    def __init__(self, package: ProductionPackage, *, cache_dir: Path | None = None, phonon_file: Path | None = None):
        self.package = package
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.phonon_file = phonon_file
        self._results: dict[tuple, object] = {}
        self._errors: dict[tuple, str] = {}
        self._pending: set[tuple] = set()
        self._died: dict[tuple, int] = {}  # times the worker process died on a computation
        self._lock = threading.Lock()
        self._digest: str | None = None
        self._coupling_files: dict[Path, SpinPhononCouplingData] = {}  # loaded coupling files, for the rates

    # -- the asynchronous front -------------------------------------------------------------------------

    def get(self, kind: str, settings: Settings, *args, executor=None):
        """A finished result of ``compute_<kind>``, or None while it is computed on ``executor``.

        Raises RuntimeError with the message of a computation that failed. Without an executor the work
        runs here and now.
        """
        key = (kind, self._settings_key(kind, settings), args)
        with self._lock:
            if key in self._results:
                self._results[key] = self._results.pop(key)  # most recently used last
                return self._results[key]
            if key in self._errors:
                raise RuntimeError(self._errors[key])
            if executor is not None and key in self._pending:
                return None
            if executor is not None:
                self._pending.add(key)
        if executor is None:
            return self._run(key, kind, settings, args, swallow=False)
        try:
            future = executor.submit(compute_remote, self.package, self.cache_dir, self.phonon_file, kind,
                                     settings, args)
        except Exception as exc:  # noqa: BLE001 -- a shut-down or broken pool
            with self._lock:
                self._pending.discard(key)
                self._errors[key] = f"{type(exc).__name__}: {exc}"
            return None
        future.add_done_callback(lambda f, key=key: self._finish(key, f))
        return None

    def _finish(self, key, future) -> None:
        """Keep a queued job's outcome (runs on the executor's thread, never touches Tk)."""
        try:
            status, value = future.result()
        except CancelledError:
            with self._lock:
                self._pending.discard(key)
            return
        except BrokenExecutor as exc:  # the worker process died (killed, out of memory): the Worker restarts it
            with self._lock:
                self._pending.discard(key)
                self._died[key] = self._died.get(key, 0) + 1
                if self._died[key] > 1:  # this job killed it twice: report instead of retrying forever
                    self._errors[key] = (f"the worker process died twice on this computation ({exc or 'killed'}); "
                                         "out of memory?")
            return  # else 'missing' again: the next draw queues it on the restarted worker
        except Exception as exc:  # noqa: BLE001
            status, value = "error", f"{type(exc).__name__}: {exc}"
        with self._lock:
            if status == "ok":
                self._store(key, value)
            else:
                self._errors[key] = value
            self._pending.discard(key)

    def _store(self, key, value) -> None:
        """Keep a result (call with the lock held): at most KEEP_RESULTS per kind and arguments, the least
        recently used dropped (couplings and rates come back from the disk cache)."""
        self._results.pop(key, None)
        self._results[key] = value
        same = [k for k in self._results if k[0] == key[0] and k[2] == key[2]]
        for old in same[:-KEEP_RESULTS]:
            del self._results[old]

    def status(self, kind: str, settings: Settings, *args) -> str:
        """'ready', 'failed', 'pending' or 'missing' (never queued); never starts any work."""
        key = (kind, self._settings_key(kind, settings), args)
        with self._lock:
            if key in self._results:
                return "ready"
            if key in self._errors:
                return "failed"
            return "pending" if key in self._pending else "missing"

    def _run(self, key, kind, settings, args, *, swallow: bool):
        """Compute and keep one result; a failure is recorded (shown by the tab) and raised unless ``swallow``
        (a queued job: nobody waits for it)."""
        try:
            result = getattr(self, f"compute_{kind}")(settings, *args)
        except Exception as exc:  # noqa: BLE001 -- reported in the tab, never fatal
            message = str(exc) if isinstance(exc, RuntimeError) else f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._errors[key] = message
                self._pending.discard(key)
            if swallow:
                return None
            raise RuntimeError(message) from exc
        with self._lock:
            self._store(key, result)
            self._pending.discard(key)
        return result

    def peek(self, kind: str, settings: Settings, *args):
        """A finished result, or None; never starts any work (for reports of what is already there)."""
        key = (kind, self._settings_key(kind, settings), args)
        with self._lock:
            return self._results.get(key)

    def busy(self) -> bool:
        with self._lock:
            return bool(self._pending)

    def errors(self, settings: Settings | None = None) -> list[str]:
        """The errors of failed computations; with ``settings`` only those of these settings (an entry that
        failed under other settings is not failed now)."""
        with self._lock:
            items = list(self._errors.items())
        if settings is not None:
            items = [(k, v) for k, v in items if k[1] == self._settings_key(k[0], settings)]
        return list(dict.fromkeys(v for _k, v in items))

    @staticmethod
    def _settings_key(kind: str, settings: Settings) -> tuple:
        if kind == "couplings":
            return settings.coupling_key()
        if kind in ("spectral", "spectral_map"):
            key = (*settings.coupling_key(), float(settings.sigma))
            key = key if settings.zero_point else (*key, "per_Q")  # scaled: the earlier cache keys
            return (*key, "zero_gap") if settings.keep_zero_gap else key
        return settings.rate_key()

    # -- couplings --------------------------------------------------------------------------------------

    def digest(self) -> str:
        if self._digest is None:
            self._digest = package_digest(self.package.path)
        return self._digest

    def _folder(self, kind: str, key: tuple) -> Path:
        """The cache folder of a result: the package's content, the settings, the phonon spectrum override and
        the code that computes it (code_fingerprint)."""
        phonon = str(Path(self.phonon_file).expanduser().resolve()) if self.phonon_file is not None else None
        text = json.dumps([self.digest(), kind, list(key), phonon, code_fingerprint()], default=str)
        return self.cache_dir / f"{kind}_{hashlib.sha1(text.encode()).hexdigest()[:16]}"

    def compute_couplings(self, settings: Settings) -> Couplings:
        """The couplings with the production settings; with an IPR range, those of every mode (computed once and
        kept) with the first order of the modes outside it and the pairs of two such modes zeroed (pair_kept).
        The rates zero the same ones in the coupling file of every mode (:meth:`rate_couplings`)."""
        if settings.ipr_range is None:
            return self._all_mode_couplings(settings)
        c = self.get("couplings", replace(settings, ipr_min=None, ipr_max=None))
        if c.iprs is None:
            raise RuntimeError("an IPR range needs the modes' IPR, and this phonon spectrum has no eigenvectors")
        lo, hi = settings.ipr_range
        kept = (c.iprs >= lo) & (c.iprs <= hi)
        mask = pair_kept(kept)
        return replace(c, first={k: np.where(kept, v, 0.0) for k, v in c.first.items()},
                       second={k: np.where(mask, v, 0.0) for k, v in c.second.items()}, kept=kept,
                       unfiltered_first=c.first, unfiltered_second=c.second)

    def rate_couplings(self, c: Couplings) -> SpinPhononCouplingData:
        """The couplings the rates of ``c`` use: its coupling file of every mode, loaded once and kept in memory
        (KEEP_COUPLING_FILES), with the modes outside an IPR range zeroed (:func:`keep_modes`). A new range
        therefore costs no file read or write."""
        data = self._coupling_file(c.coupling_path)
        return data if c.kept is None else keep_modes(data, c.kept)

    def _coupling_file(self, path: Path, data: SpinPhononCouplingData | None = None) -> SpinPhononCouplingData:
        """A coupling file, loaded (or ``data``, just loaded from it) and kept, the least recently used dropped."""
        with self._lock:
            data = self._coupling_files.pop(path, None) if data is None else data
        if data is None:
            data = SpinPhononCouplingData.load(str(path))
        with self._lock:
            self._coupling_files.pop(path, None)
            self._coupling_files[path] = data
            for old in list(self._coupling_files)[:-KEEP_COUPLING_FILES]:
                del self._coupling_files[old]
        return data

    def _all_mode_couplings(self, settings: Settings) -> Couplings:
        folder = self._folder("couplings", settings.coupling_key())
        coupling_path, spectrum_path, meta_path = folder / "coupling.npz", folder / "spectrum.npz", folder / "meta.json"
        if not (coupling_path.is_file() and spectrum_path.is_file() and meta_path.is_file()):
            manager, phonon = pipeline.coupling_manager(
                raw_zfs_file=self.package.path, phonon_file=self.phonon_file, pairs=settings.pairs,
                mirror_projection=settings.mirror_projection,
                # an FD set's m_s = S file is AO data (the label; no spin correction either way)
                calc_method="AO" if self.package.sublevel else None,
            )
            folder.mkdir(parents=True, exist_ok=True)
            manager.process_both_orders(output_filename=str(folder / "coupling"))
            manager.spectrum.save(spectrum_path)
            raw = manager.raw_data
            meta = {
                "deg_groups": [list(map(int, g)) for g in (manager.spectrum.deg_groups or [])],
                "spin": float(raw.spin) if raw.spin is not None else 1.0,
                "convention": f"{raw.defect}_{raw.cell_size} step {raw.pert_scale:g}: {manager.displacement}",
                "phonon_file": str(phonon) if phonon is not None else None,
            }
            _write_atomic(meta_path, lambda tmp: tmp.write_text(json.dumps(meta)))
        meta = json.loads(meta_path.read_text())
        data = self._coupling_file(coupling_path, SpinPhononCouplingData.load(str(coupling_path)))
        data = data.to_unit("MHz").frequencies_to_unit("meV")
        spectrum = PhononSpectrum.load(spectrum_path)
        symmetries = [str(s) for s in (spectrum.symmetries or [])]
        iprs = spectrum.iprs
        if iprs is None and spectrum.eigenvectors is not None and len(spectrum.eigenvectors):
            iprs = spectrum.get_ipr()
        if iprs is not None and len(iprs) != len(data.frequencies):
            iprs = None  # not one value per coupling mode: leave it out rather than misplace it
        return Couplings(
            frequencies=np.asarray(data.frequencies, dtype=float),
            first={c: np.abs(np.asarray(getattr(data, k1), dtype=float)) for c, (k1, _k2) in CHANNEL_KEYS.items()},
            second={c: np.asarray(getattr(data, k2), dtype=float) for c, (_k1, k2) in CHANNEL_KEYS.items()},
            symmetries=symmetries, deg_groups=meta["deg_groups"], spin=float(meta["spin"]),
            convention=meta["convention"], phonon_file=meta["phonon_file"], coupling_path=coupling_path,
            spectrum_path=spectrum_path, iprs=None if iprs is None else np.asarray(iprs, dtype=float),
        )

    # -- spectral functions -----------------------------------------------------------------------------

    def compute_spectral(self, settings: Settings) -> dict:
        """One-phonon J1(w) = sum_i |V_i|^2 g(w - w_i) per channel (MHz^2/meV) and the two-phonon density along
        its diagonal, J2(w, w), of the pair weights the two-phonon rate integrates (MHz^2/meV^2); with
        ``settings.zero_point`` off, of the couplings per normal coordinate (:func:`per_normal_coordinate`). ``ipr``: the IPR
        on J1's grid with J1's smearing (:func:`smeared_ipr`) of every mode, the IPR range's or not, or None when
        the spectrum has no IPR; ``kept``: with an IPR range, the share of the modes near each energy that it keeps
        (the same smearing, on the same grid; NaN far from any mode), else None; ``kept_modes``: the energies of
        the modes it keeps (meV), else None."""
        c = self.get("couplings", settings)
        if not settings.zero_point:
            c = per_normal_coordinate(c)
        sigma = float(settings.sigma)
        res1 = min(0.1, sigma / 10)
        has_ipr = c.iprs is not None and len(c.iprs) > 0
        ipr = smeared_ipr(c.frequencies, c.iprs, res1, sigma) if has_ipr else None
        kept = (smeared_ipr(c.frequencies, c.kept.astype(float), res1, sigma)[1]
                if has_ipr and c.kept is not None else None)
        kept_modes = c.frequencies[c.kept] if has_ipr and c.kept is not None else None
        out = {"one": {}, "two": {}, "ipr": ipr, "kept": kept, "kept_modes": kept_modes}
        for channel in CHANNELS:
            omega, density = MathUtils.smear_data(c.frequencies, c.first[channel] ** 2, res1, sigma)
            out["one"][channel] = (np.asarray(omega), np.asarray(density))
        maps = self.get("spectral_map", settings)
        for channel, (omega, _y, density) in maps.items():
            out["two"][channel] = (omega, np.diag(density))
        return out

    def compute_spectral_map(self, settings: Settings) -> dict:
        """J2(w_x, w_y) per channel: (w grid, w grid, density) of the pairs the rate integrates: without the
        zero-gap pairs, unless the pair treatment keeps them (pipeline.zero_gap_pairs_left_out)."""
        c = self.get("couplings", settings)
        if not settings.zero_point:
            c = per_normal_coordinate(c)
        sigma = float(settings.sigma)
        groups, n = self._rate_groups(c, settings), len(c.frequencies)
        zero_gap = TransitionRate.symmetry_zero_gap_pairs(n, groups) if groups is not None else np.zeros((n, n), bool)
        res = min(0.5, sigma / 4)
        out = {}
        for channel in CHANNELS:
            weights = TransitionRate.pair_weights(np.where(zero_gap, 0.0, c.second[channel]))
            X, Y, J = MathUtils.get_2d_spectral_density(c.frequencies, weights, res, sigma)
            omega = X[0] if X.ndim == 2 else X
            out[channel] = (np.asarray(omega), np.asarray(Y[:, 0] if Y.ndim == 2 else Y), np.asarray(J))
        return out

    # -- rates and T1 -----------------------------------------------------------------------------------

    @staticmethod
    def _rate_groups(c: Couplings, settings: Settings):
        """The degenerate groups the rate leaves the zero-gap pairs of out (TransitionRate.get_line_spectral_density),
        or None when the pair treatment keeps them."""
        return c.deg_groups if pipeline.zero_gap_pairs_left_out(settings.pairs, settings.keep_zero_gap) else None

    def compute_rates(self, settings: Settings) -> Rates:
        c = self.get("couplings", settings)
        path = self._folder("rates", settings.rate_key()) / "rates.npz"
        if not path.is_file():
            temps = settings.temperatures
            warnings: list[str] = []
            direct = settings.direct
            spectrum = PhononSpectrum.load(c.spectrum_path) if direct == "debye" else None
            b_field = float(settings.b_field_mt)
            try:
                series = pipeline.rate_series(
                    self.rate_couplings(c), temps, sigma=settings.sigma, has_second_order=True,
                    degenerate_groups=self._rate_groups(c, settings), direct=direct, spectrum=spectrum, b_field_mt=b_field,
                    zero_gap_groups=c.deg_groups,
                )
            except Exception as exc:  # noqa: BLE001 -- a spectrum the Debye fit cannot use
                if direct != "debye":
                    raise
                warnings.append(f"Debye direct rate not available ({exc}); Gaussian direct rate used")
                direct = "gaussian"
                series = pipeline.rate_series(
                    self.rate_couplings(c), temps, sigma=settings.sigma, has_second_order=True,
                    degenerate_groups=self._rate_groups(c, settings), direct=direct, b_field_mt=b_field,
                    zero_gap_groups=c.deg_groups,
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            arrays = {f"{p}:{d}": np.asarray(v, dtype=float) for p, by_d in series.rates.items() for d, v in by_d.items()}
            for name, values in (("dephasing", series.dephasing), ("dephasing_zero_gap", series.dephasing_zero_gap)):
                arrays.update({f"{name}@{k}": np.asarray(v, dtype=float) for k, v in (values or {}).items()})
            shift = pipeline.zfs_thermal_shift(self.rate_couplings(c), series.temperatures, c.deg_groups)

            def write(tmp: Path) -> None:
                with open(tmp, "wb") as handle:
                    np.savez(handle, temperatures=series.temperatures, spin=series.spin, zfs_mev=series.zfs_mev,
                             direct=direct, warnings=np.array(json.dumps(warnings)),
                             zero_gap_kept=series.zero_gap_kept, d_shift_mhz=shift.shift_mhz,
                             d_zero_point_mhz=shift.zero_point_mhz, d_unsigned=shift.n_unsigned, **arrays)

            _write_atomic(path, write)
        with np.load(path, allow_pickle=True) as d:
            rates: dict[str, dict[str, np.ndarray]] = {}
            dephasing: dict[str, dict[str, np.ndarray]] = {"dephasing": {}, "dephasing_zero_gap": {}}
            for key in d.files:
                if ":" in key:
                    process, direction = key.split(":", 1)
                    rates.setdefault(process, {})[direction] = np.asarray(d[key], dtype=float)
                elif "@" in key:
                    name, coherence = key.split("@", 1)
                    dephasing[name][coherence] = np.asarray(d[key], dtype=float)
            return Rates(
                temperatures=np.asarray(d["temperatures"], dtype=float), rates=rates, spin=float(d["spin"]),
                zfs_mev=float(d["zfs_mev"]), direct=str(d["direct"]), warnings=json.loads(str(d["warnings"])),
                b_field_mt=float(settings.b_field_mt), dephasing=dephasing["dephasing"] or None,
                dephasing_zero_gap=dephasing["dephasing_zero_gap"] or None, zero_gap_kept=bool(d["zero_gap_kept"]),
                d_shift_mhz=np.asarray(d["d_shift_mhz"], dtype=float), d_zero_point_mhz=float(d["d_zero_point_mhz"]),
                d_unsigned=int(d["d_unsigned"]),
            )

    def compute_lines(self, settings: Settings) -> dict:
        """J2 on the energy-conservation line of each channel's transition (rate_direction: d1 and d2), as the
        two-phonon rate integrates it (TransitionRate.get_line_spectral_density, with the same couplings, pair
        treatment, sigma, field and zero-gap rule as :meth:`compute_rates`): {channel: (omega, density, gap,
        spin factor, direction)}. TransitionRate.two_phonon_integrand of a line at T, summed times the grid
        spacing, is that transition's two-phonon rate at T."""
        c = self.get("couplings", settings)
        calculator = TransitionRate(self.rate_couplings(c))
        calculator.b_field_mt = float(settings.b_field_mt)
        calculator.data_2ph = calculator.data
        lines = calculator.get_line_spectral_density(settings.sigma, degenerate_groups=self._rate_groups(c, settings))
        out = {}
        for channel in ("d1", "d2"):
            direction = rate_direction(c.spin, channel)
            omega, density, gap, factor = lines[direction]
            if omega is None:
                continue
            out[channel] = (np.asarray(omega, dtype=float), np.asarray(density, dtype=float), float(gap),
                            float(factor), direction)
        return out

    def compute_t2(self, settings: Settings, which: str) -> tuple[pipeline.T2Series, np.ndarray | None]:
        """The phonon-limited T2 of the coherence ``which`` (pipeline.T2_COHERENCES) from the production processes
        (as T1) and the pure dephasing, and D(T) - D(0) (MHz) on the same temperatures."""
        r = self.get("rates", settings)
        levels = pipeline.coherence_levels(r.spin, which)
        return pipeline.t2_series(r.series(), *levels, pipeline.PRODUCTION_PROCESSES), r.d_shift_mhz

    def compute_t1(self, settings: Settings, which: str) -> tuple[np.ndarray, np.ndarray, str]:
        """(temperatures, T1 in s, initial state) from the production processes (direct + two-phonon)."""
        r = self.get("rates", settings)
        state = initial_state(r.spin, which)
        t1, _eig, _source = pipeline.t1_details(r.temperatures, r.total(pipeline.PRODUCTION_PROCESSES), state, r.spin)
        return r.temperatures, t1, state


def _write_atomic(path: Path, write) -> None:
    """Write a cache file through a temporary name, so a job killed mid-write (the GUI closed) leaves no
    truncated file behind."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------- worker

_WORKER_SESSIONS: dict[tuple, ProductionSession] = {}
_WORKER_LOCK = threading.Lock()


def compute_remote(package: ProductionPackage, cache_dir: Path, phonon_file: Path | None, kind: str,
                   settings: Settings, args: tuple) -> tuple[str, object]:
    """One queued computation, run in the worker (a process, or a thread in tests): ("ok", result) or
    ("error", message). The worker keeps a session per package, so a spectral function or T1 reuses the
    couplings and rates it already holds."""
    key = (package.key, str(cache_dir), str(phonon_file))
    with _WORKER_LOCK:
        session = _WORKER_SESSIONS.get(key)
        if session is None:
            session = _WORKER_SESSIONS[key] = ProductionSession(package, cache_dir=cache_dir,
                                                                phonon_file=phonon_file)
    try:
        return "ok", session.get(kind, settings, *args)
    except RuntimeError as exc:
        return "error", str(exc)


def _init_worker() -> None:
    import matplotlib

    from spinlabs.logging_utils import configure_logging

    matplotlib.use("Agg")  # the worker never draws on screen
    # A spawned worker starts unconfigured: without this its warnings reach the terminal bare (Python's
    # last-resort handler), with no warning: prefix or where they were logged. Warnings and errors only.
    configure_logging(quiet=True)


def _process_pool() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init_worker)


class Worker:
    """The GUI's computation worker: one separate process (spawned, so it shares no Tk or thread state with
    the window), jobs in the order queued. If the process dies (killed, out of memory) the pool is broken; the
    next submit starts a fresh one, so one lost job does not fail every later computation."""

    def __init__(self, factory=_process_pool):
        self._factory = factory
        self._pool = None
        self._lock = threading.Lock()
        self.restarts = 0

    def submit(self, fn, *args, **kwargs):
        with self._lock:
            if self._pool is None:
                self._pool = self._factory()
            try:
                return self._pool.submit(fn, *args, **kwargs)
            except BrokenExecutor:
                _stop_pool(self._pool)
                self._pool = self._factory()
                self.restarts += 1
                return self._pool.submit(fn, *args, **kwargs)

    def stop(self) -> None:
        with self._lock:
            if self._pool is not None:
                _stop_pool(self._pool)
                self._pool = None


def worker_executor() -> Worker:
    return Worker()


def _stop_pool(pool) -> None:
    pool.shutdown(wait=False, cancel_futures=True)
    for process in list((getattr(pool, "_processes", None) or {}).values()):
        try:
            process.terminate()
        except Exception:  # noqa: BLE001 -- already gone
            pass


def stop_worker(executor) -> None:
    """Drop the queue and end the worker now, also mid-job (cache files are written atomically)."""
    if isinstance(executor, Worker):
        executor.stop()
    else:
        _stop_pool(executor)
