"""LaTeX tables built from the analysis runs in the registry."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from spinlabs.experimental import find_experiment_folder, read_measured_d
from spinlabs.models import normalize_calc_method
from spinlabs.logging_utils import get_logger
from spinlabs.registry import find_runs, more_complete
from spinlabs.relaxation_dynamics import INIT_STATES, find_t1_files

LOGGER = get_logger(__name__)

# Significant figures of every number in the tables.
SIG_FIGS = 3
_INIT_STATE_HEADERS = {"ms_1": "$m_s=+1$", "ms_0": "$m_s=0$", "ms_-1": "$m_s=-1$"}
_METHOD_SUFFIX = {"AO": "", "UO": " (spin corrected)", "full_decont": " (full decontamination)"}
# AO before the spin-corrected UO row of the same defect (keys: spinlabs.methods canonical names).
_METHOD_RANK = {"AO": 0, "UO": 1, "full_decont": 2}
_PERT_RE = re.compile(r"(?<![A-Za-z])pert_([0-9.]+)")


@dataclass
class T1Row:
    """Latest T1 (s) per initial state for one defect/cell/method/pert-scale."""

    defect: str
    cell: int | None
    method: str
    pert: float | None
    t1: dict[str, float] = field(default_factory=dict)
    run_dirs: dict[str, Path] = field(default_factory=dict)

    @property
    def label(self) -> str:
        head = f"{self.defect} {self.cell}" if self.cell is not None else self.defect
        method = normalize_calc_method(self.method) or ""
        return head + _METHOD_SUFFIX.get(method, f" ({method.replace('_', ' ')})")

    def sort_key(self) -> tuple:
        # Largest supercell first within a defect, as in the reference table.
        return (
            self.defect,
            -(self.cell or 0),
            self.pert if self.pert is not None else float("inf"),
            _METHOD_RANK.get(normalize_calc_method(self.method), 99),
            self.method,
        )


def t1_at(npz_path: str | Path, temperature: float) -> float:
    """ODE-fit T1 (s) at ``temperature``, interpolated linearly in log T1.

    Returns NaN when the temperature lies outside the run's grid or there is
    no valid T1 to interpolate.
    """
    data = np.load(str(npz_path), allow_pickle=True)
    temps = np.asarray(data["temperatures"], dtype=float)
    t1 = np.asarray(data["t1_fit"], dtype=float)
    valid = np.isfinite(t1) & (t1 > 0)
    temps, t1 = temps[valid], t1[valid]
    if temps.size == 0 or not temps.min() <= temperature <= temps.max():
        return float("nan")
    order = np.argsort(temps)
    return float(np.exp(np.interp(temperature, temps[order], np.log(t1[order]))))


def _npz_str(data: np.lib.npyio.NpzFile, key: str) -> str | None:
    if key not in data.files:
        return None
    value = str(data[key])
    return value or None


def _single_state(run_states: str | None, npz: Path) -> str | None:
    """The registry's initial state for a T1 file lacking one, if unambiguous.

    The registry stores a JSON list (legacy rows: one state as a plain string).
    A run that solved several states cannot tell which one the file holds.
    """
    if not run_states:
        return None
    try:
        states = json.loads(run_states)
    except json.JSONDecodeError:
        return run_states
    if isinstance(states, str):
        return states
    if len(states) == 1:
        return states[0]
    LOGGER.warning(f"{npz.name} has no init_state and its run solved {', '.join(states)}; cannot tell which")
    return None


def collect_t1_rows(
    conn: sqlite3.Connection,
    temperature: float = 300.0,
    filters: list[tuple[str, object]] | None = None,
    output_root: str | Path | None = None,
    by_pert: bool = True,
) -> list[T1Row]:
    """Latest completed run per defect, cell, method, pert-scale and initial state.

    With ``by_pert=False`` runs of all pert-scales share one row per
    defect/cell/method (the row's ``pert`` is then ``None``). The run with the
    most perturbation orders is preferred (a first-order-only run never hides
    one with second-order data), then the newest wins (``more_complete``); rows that had runs at several pert-scales or order sets to
    choose from are reported with the one used.

    Runs are those matching ``filters`` (same fields as :func:`find_runs`).
    Each run directory holds one T1 file per initial state it solved
    (:func:`find_t1_files`). Older registry rows lack defect/cell/pert; those
    fall back to the T1 file metadata and a ``pert_<scale>`` path component.
    Runs without a T1 file or metadata to place them are skipped with a warning.
    """
    rows: dict[tuple, T1Row] = {}
    chosen: dict[tuple, tuple] = {}  # (row key, state) -> (orders, pert, orders) of the run used
    seen: dict[tuple, set] = {}  # row key -> {(pert, orders)} of every candidate run
    # find_runs yields oldest first, so later runs overwrite earlier ones.
    run_dirs = find_runs(conn, filters or [], output_root=output_root)
    meta = {
        row[0]: row[1:]
        for row in conn.execute(
            'SELECT run_dir, defect, cell, method, pert, init_state, "order" FROM runs WHERE status = \'done\''
        )
    }
    by_name = {Path(k).name: v for k, v in meta.items() if k}
    for run_dir in run_dirs:
        t1_files = find_t1_files(run_dir)
        if not t1_files:
            LOGGER.warning(f"no t1_relaxation*.npz in {run_dir}; run left out")
            continue
        run_defect, run_cell, run_method, pert, run_states, run_orders = meta.get(str(run_dir)) or by_name.get(
            run_dir.name, (None,) * 6
        )
        if pert is None:
            match = _PERT_RE.search(str(run_dir))
            pert = float(match.group(1).rstrip(".")) if match else None
        run_pert = float(pert) if pert is not None else None
        row_pert = run_pert if by_pert else None
        for npz in t1_files:
            data = np.load(str(npz), allow_pickle=True)
            defect = run_defect or _npz_str(data, "defect")
            cell = run_cell if run_cell is not None else _npz_str(data, "cell_size")
            method = run_method or _npz_str(data, "calc_method")
            init_state = _npz_str(data, "init_state") or _single_state(run_states, npz)
            if not (defect and method and init_state):
                LOGGER.warning(f"no defect/method/initial state metadata in {npz}; left out")
                continue
            cell = int(cell) if cell is not None else None
            orders = _run_orders(run_orders, data)
            key = (defect, cell, method, row_pert)
            seen.setdefault(key, set()).add((run_pert, orders))
            # A run with fewer orders (e.g. no two-phonon channel) never replaces a more
            # complete one; otherwise the newer run wins.
            previous = chosen.get((key, init_state))
            if not more_complete(frozenset(orders), previous[0] if previous is not None else None):
                continue
            chosen[(key, init_state)] = (frozenset(orders), run_pert, orders)
            row = rows.setdefault(key, T1Row(defect, cell, method, row_pert))
            row.t1[init_state] = t1_at(npz, temperature)
            row.run_dirs[init_state] = run_dir
    for key, configs in seen.items():
        if len(configs) > 1 and key in rows:
            used = {chosen[(key, state)][1:] for state in rows[key].t1}
            LOGGER.warning(
                f"{rows[key].label}: runs at {_fmt_configs(configs)}; using {_fmt_configs(used)}"
            )
    return sorted(rows.values(), key=T1Row.sort_key)


def _run_orders(registry_orders: str | None, data: np.lib.npyio.NpzFile) -> tuple[int, ...]:
    """Perturbation orders a run analyzed: the registry's JSON list, else the T1 file's ``order``."""
    try:
        orders = json.loads(registry_orders) if registry_orders else None
    except json.JSONDecodeError:
        orders = None
    if orders is None and "order" in data.files:
        orders = np.atleast_1d(data["order"]).tolist()
    return tuple(sorted(int(o) for o in orders or []))


def _fmt_configs(configs: set[tuple]) -> str:
    """'pert 0.025 orders [1], pert 0.1 orders [1, 2]' for a set of (pert, orders)."""
    ordered = sorted(configs, key=lambda c: (c[0] is None, c[0] or 0.0, c[1]))
    return ", ".join(f"pert {'?' if p is None else f'{p:g}'} orders {list(o)}" for p, o in ordered)


def _fmt_ms(seconds: float | None) -> str:
    """T1 in ms with :data:`SIG_FIGS` significant figures (e.g. 1350, 92.1, 7.53, 13.0)."""
    if seconds is None or not np.isfinite(seconds):
        return "---"
    return _fmt_sig(seconds * 1e3)


def _fmt_pert(pert: float | None) -> str:
    return "---" if pert is None else f"{pert:g}"


def format_t1_table(
    rows: list[T1Row],
    temperature: float = 300.0,
    label: str = "tab:t1",
    show_pert: bool | None = None,
) -> str:
    """LaTeX table of T1 (ms) per initial state, one row per defect/method/pert.

    A perturbation-scale column is added when the rows span more than one
    scale (``show_pert=None``), otherwise the scale goes in the caption.
    Requires ``\\usepackage{multirow}``.
    """
    perts = sorted({r.pert for r in rows}, key=lambda p: (p is None, p))
    if show_pert is None:
        show_pert = len(perts) > 1
    n_lead = 2 if show_pert else 1
    cols = "c|" + ("c|" if show_pert else "") + "ccc"
    lead = r"\multirow{2}{*}{Defect}" + (r" & \multirow{2}{*}{Pert.\ scale}" if show_pert else "")
    states = " & ".join(_INIT_STATE_HEADERS[s] for s in INIT_STATES)

    caption = f"Spin-lattice relaxation time $T_1$ at $T = {temperature:g}$~K for each initial spin state."
    if not show_pert and perts and perts[0] is not None:
        caption += f" Perturbation scale {_fmt_pert(perts[0])}."

    lines = [
        "% generated by spinlabs table t1",
        r"% requires \usepackage{multirow}",
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \begin{{tabular}}{{{cols}}}",
        rf"    {lead} & \multicolumn{{3}}{{c}}{{$T_1$ (ms)}} \\",
        rf"    {' & ' * (n_lead - 1)} & {states} \\",
        r"    \hline",
    ]
    for row in rows:
        cells = [row.label]
        if show_pert:
            cells.append(_fmt_pert(row.pert))
        cells.extend(_fmt_ms(row.t1.get(s)) for s in INIT_STATES)
        lines.append("    " + " & ".join(cells) + r" \\")
    lines += [
        r"  \end{tabular}",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# ── Defect table: ground-state D and T1 per defect ───────────────────────────

# calc_method -> table column for D and T1.
METHOD_COLUMN = {
    "AO": "contaminated",  # ZFS_AO: all orbitals, no correction applied
    "UO": "corrected",  # ZFS_UO: unpaired orbitals (defect-band approximation), spin-corrected
    "full_decont": "decontaminated",  # ZFS_full: full spin decontamination (spin sublevels)
}
COLUMNS = ("corrected", "contaminated")  # always in the defect table
OPTIONAL_COLUMNS = ("decontaminated",)  # in the defect table when some defect has a value for it
# Display names of the methods: unpaired orbitals (defect-band approximation), all orbitals, and the
# full spin decontamination
COLUMN_NAMES = {"corrected": "UO", "contaminated": "AO", "decontaminated": "FD"}

# What the defect table shows per defect besides the computed values: the name and the configuration (lattice
# sites). Defects missing here show their own name and ---. "spin" (S) picks the states behind the generic T1
# columns (T1_STATE_ROLES); a defect without one gets its spin from the names of its T1 states. The measured D
# and its citation are experimental data: they come from experimental_data/<defect>/D.json
# (spinlabs.experimental.read_measured_d), and a defect without one shows ---.
DEFECT_INFO = {
    "ClV": {"name": "ClV", "configuration": "kk", "spin": 1.0},
    "DiV": {"name": "VV", "configuration": "kk", "spin": 1.0},
    "V_Si": {"name": "V$_{\\mathrm{Si}}$", "configuration": "k", "spin": 1.5},
    "NV": {"name": "NV", "configuration": "---", "spin": 1.0},
    "OV": {"name": "OV", "configuration": "hh", "spin": 1.0},  # O_C V_Si, 4H-SiC
}

# Spin -> initial states (spinlabs.relaxation_dynamics.init_populations names) behind the defect table's
# spin-independent T1 columns: "pumped" is the optically pumped state, "other" the state(s) it is compared
# with. Several "other" states relax alike at zero field (S = 1: ms_1, ms_-1); a cell shows the first and
# adds the rest only where they differ ("a / b", e.g. under an axial B field). A new spin needs one entry.
T1_STATE_ROLES: dict[float, dict[str, tuple[str, ...]]] = {
    1.0: {"pumped": ("ms_0",), "other": ("ms_1", "ms_-1")},
    1.5: {"pumped": ("ms_pm1_2",), "other": ("ms_pm3_2",)},
}
T1_ROLES = ("pumped", "other")

# Values from different sources (OUTCAR vs npz, 1d vs 2d npz) closer than this
# are the same ground state; anything further apart is reported.
CONFLICT_TOL_MHZ = 0.01

# Base crystal per defect family. NV sits in diamond; the rest of the
# defects studied here are point defects in the 4H polytype of SiC.
BASE_CRYSTAL = {"NV": "Diamond"}
DEFAULT_BASE_CRYSTAL = "4H-SiC"


def base_crystal_of(defect: str) -> str:
    return BASE_CRYSTAL.get(defect.upper(), DEFAULT_BASE_CRYSTAL)


def infer_cell(path: Path) -> str:
    """Pull the supercell size (e.g. '512' in NV_512_k) out of a path, or '' if absent."""
    for part in reversed(path.parts):  # innermost folder first, never the user's home path
        match = re.search(r"(?<![\dA-Za-z])(1?\d{2,3})(?![\dA-Za-z])", part)
        if match:
            return match.group(1)
    return ""


def infer_defect(folder: Path) -> str:
    """Defect name from a folder like NV_512, V_Si_128 or NV_512_kk (everything before the cell size)."""
    match = re.fullmatch(r"(.+?)_\d+(?:_.*)?", folder.name)
    return match.group(1) if match else folder.name


def _method_column(npz_path: Path, calc_method: str | None = None) -> str | None:
    """Table column from the stored calc_method, else from the file name (new or legacy method names)."""
    from spinlabs.methods import method_from_path

    stored = normalize_calc_method(calc_method)
    if stored in METHOD_COLUMN:
        return METHOD_COLUMN[stored]
    return METHOD_COLUMN.get(method_from_path(npz_path.name))


def _is_sublevel_file(path: Path) -> bool:
    """Whether a package file is one spin sublevel of a full-decontamination set."""
    try:
        with np.load(str(path), allow_pickle=True) as data:
            return "spin_sublevel" in data.files
    except (OSError, ValueError):
        return False


def collect_d_rows(paths: list[Path]) -> list[dict]:
    """One ground-state D (MHz) per data source.

    ``paths`` are packaged ZFS npz files and/or folders, which are searched
    for packaged npz files (``*_raw_zfs_data_*.npz``) and relaxed-structure
    ground states (``ZFS_AO/OUTCAR``, ``ZFS_UO/OUTCAR`` or their legacy names). The per-sublevel files of
    a full-decontamination set count as one source, the decontaminated set.
    """
    from spinlabs.models import RawZFSData

    rows: list[dict] = []
    for path in paths:
        if path.is_dir():
            rows += collect_outcar_rows(path)
        npz_files = sorted(path.rglob("*_raw_zfs_data_*.npz")) if path.is_dir() else [path]
        # a full-decontamination set is one source: its folder, loaded (decontaminated) once
        sets = sorted({f.parent for f in npz_files if _is_sublevel_file(f)})
        npz_files = [f for f in npz_files if not _is_sublevel_file(f)] + sets
        for npz_path in npz_files:
            try:
                data = RawZFSData.load(str(npz_path))
            except Exception as error:
                LOGGER.warning(
                    f"cannot load {npz_path} ({error.__class__.__name__}, a git-lfs pointer stub?); left out"
                )
                continue
            zfs = data.ground_state_zfs
            if zfs is None:
                LOGGER.warning(f"no ground-state ZFS in {npz_path}; left out")
                continue
            column = _method_column(npz_path, data.calc_method)
            if column is None:
                LOGGER.warning(f"unknown calculation method in {npz_path}; left out")
                continue
            rows.append({
                "defect": data.defect or infer_defect(npz_path.parent),
                "column": column,
                "cell": str(data.cell_size) if data.cell_size else (infer_cell(npz_path.parent) or infer_cell(path)),
                "d_mhz": zfs.to_unit("MHz").D,
                "source": npz_path,
            })
    return rows


def run_packages(conn, t1_rows: list["T1Row"]) -> list[Path]:
    """The packaged ZFS file(s) each chosen T1 run analysed, so D comes from the same data as T1."""
    paths: list[Path] = []
    for row in t1_rows:
        for run_dir in dict.fromkeys(row.run_dirs.values()):
            found = conn.execute(
                "SELECT zfs_files FROM runs WHERE run_dir = ? ORDER BY id DESC LIMIT 1", (str(run_dir),)
            ).fetchone()
            for p in json.loads(found[0]) if found and found[0] else []:
                if Path(p).exists() and Path(p) not in paths:
                    paths.append(Path(p))
    return paths


def collect_outcar_rows(folder: Path) -> list[dict]:
    """Read ground-state ZFS straight from relaxed-structure folders.

    ``folder`` is either the defect folder itself (containing ZFS_AO/ and
    ZFS_UO/, or the legacy ZFS_hyp/ and ZFS_occup/) or a parent folder containing defect folders;
    ZFS_* dirs are found recursively. ZFS_AO/OUTCAR is the contaminated (all orbitals)
    ground state, ZFS_UO/OUTCAR the corrected one (unpaired orbitals),
    which gets the same spin-correction scaling as RawZFSData.load applies
    to packaged approx data (its factor from the run's NUPDOWN).
    """
    from spinlabs.models import apply_spin_correction, spin_correction_scale
    from spinlabs.parsers import defect_spin, parse_outcar_zfs

    rows: list[dict] = []
    from spinlabs.methods import METHODS, method_of_folder

    names = [n for key in ("AO", "UO") for n in (METHODS[key].ground_state, *METHODS[key].legacy_ground_state)]
    for zfs_dir in [d for name in names for d in sorted(folder.rglob(name))]:
        defect_root = zfs_dir.parent
        corrected = method_of_folder(zfs_dir.name) == "UO"
        outcar = zfs_dir / "OUTCAR"
        if not outcar.is_file():
            continue
        try:
            zfs = parse_outcar_zfs(outcar)
        except Exception as error:
            LOGGER.warning(f"cannot parse {outcar} ({error.__class__.__name__}); left out")
            continue
        if zfs is None:
            LOGGER.warning(f"no ZFS block in {outcar}; left out")
            continue
        if corrected:
            # The spin (S = NUPDOWN / 2) of the ZFS_UO run sets the correction factor.
            spin, _ = defect_spin(zfs_dir)
            if spin is None:
                LOGGER.warning(f"no NUPDOWN in {zfs_dir}/INCAR or OUTCAR; spin correction assumes S = 1 (x3/2)")
            scale = spin_correction_scale(spin)
            LOGGER.debug(f"applied spin correction (UO, S = {spin}, x{scale:.4g}): {outcar}")
            zfs = apply_spin_correction(zfs, scale)
        rows.append({
            "defect": infer_defect(defect_root),
            "column": "corrected" if corrected else "contaminated",
            "cell": infer_cell(defect_root),
            "d_mhz": zfs.to_unit("MHz").D,
            "source": outcar,
        })
    return rows


def _entry(merged: dict, defect: str, cell: str) -> dict:
    return merged.setdefault((defect, cell), {
        "defect": defect,
        "cell": cell,
        "d": {c: None for c in (*COLUMNS, *OPTIONAL_COLUMNS)},
        "t1": {},
        "sources": {},
    })


def _state_abs_m(state: str) -> float | None:
    """|m| of an initial-state name (ms_-1 -> 1, ms_pm3_2 -> 1.5), or None if it is not one."""
    match = re.fullmatch(r"ms_(?:pm|[+-]?)(\d+)(?:_(\d+))?", state)
    if not match:
        return None
    return int(match.group(1)) / int(match.group(2) or 1)


def _spin_tex(spin: float) -> str:
    return f"{spin:g}" if float(spin).is_integer() else f"{round(2 * spin)}/2"


def _t1_spin(defect: str, states: set[str]) -> float | None:
    """Spin of a defect for the T1 columns: DEFECT_INFO's "spin", else the largest |m| among its T1 states."""
    spin = DEFECT_INFO.get(defect, {}).get("spin")
    if spin is not None:
        return float(spin)
    sizes = [m for m in map(_state_abs_m, states) if m is not None]
    return max(sizes) if sizes else None


def merge_rows(d_rows: list[dict], t1_rows: list[T1Row] = ()) -> list[dict]:
    """One entry per defect+cell holding D and T1 per column.

    D sources disagreeing by more than :data:`CONFLICT_TOL_MHZ` are reported
    and the first one kept (OUTCARs are collected before packaged npz files; the
    table command passes the packages of the chosen T1 runs first).
    ``entry["t1"]`` maps ``(column, init_state)`` to T1 in seconds.
    """
    merged: dict[tuple[str, str], dict] = {}
    for row in d_rows:
        entry = _entry(merged, row["defect"], row["cell"])
        column = row["column"]
        previous = entry["d"][column]
        if previous is None:
            entry["d"][column] = row["d_mhz"]
            entry["sources"][column] = row["source"]
        elif abs(previous - row["d_mhz"]) > CONFLICT_TOL_MHZ:
            name = " ".join(filter(None, (row["defect"], row["cell"])))
            LOGGER.warning(
                f"conflicting {column} D for {name}: {previous:.3f} MHz ({entry['sources'][column]}) "
                f"vs {row['d_mhz']:.3f} MHz ({row['source']}); keeping the first"
            )
    for t1_row in t1_rows:
        column = METHOD_COLUMN.get(normalize_calc_method(t1_row.method))
        if column is None:
            continue
        cell = str(t1_row.cell) if t1_row.cell is not None else ""
        entry = _entry(merged, t1_row.defect, cell)
        for state, value in t1_row.t1.items():
            entry["t1"][(column, state)] = value
    # Largest supercell first within a defect.
    return sorted(merged.values(), key=lambda e: (e["defect"], -int(e["cell"] or 0)))


def assign_letters(merged: list[dict]) -> dict[str, str]:
    """Map each cell size to one letter for the whole table, in order of first
    occurrence (rows already sorted by defect, then cell).

    Letters are shared across defects so the caption footnote is unambiguous.
    """
    cells: list[str] = []
    for row in merged:
        if row["cell"] and row["cell"] not in cells:
            cells.append(row["cell"])
    return {c: chr(ord("a") + i) for i, c in enumerate(cells)}


def tex_defect(defect: str) -> str:
    """LaTeX label: V_Si -> V$_\\mathrm{Si}$."""
    base, _, sub = defect.partition("_")
    sub = sub.replace("_", r"\_")
    return f"{base}$_\\mathrm{{{sub}}}$" if sub else base


def _fmt_sig(value: float, digits: int = SIG_FIGS) -> str:
    """``digits`` significant figures: 2946 -> 2950, 3.249 -> 3.25, 13 -> 13.0.

    Magnitudes of 10^4 and above are written as a power of ten
    (``$2.11\\times10^{6}$``) so trailing zeros never pose as digits.
    """
    if value == 0:
        return "0"
    value = float(f"{value:.{digits - 1}e}")  # round first so 99.96 -> 100 sets the magnitude
    magnitude = int(np.floor(np.log10(abs(value))))
    if magnitude >= 4:
        mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
        return rf"${mantissa}\times10^{{{int(exponent)}}}$"
    if magnitude >= digits - 1:
        return f"{round(value, digits - 1 - magnitude):.0f}"
    return f"{value:#.{digits}g}"


def _roles_caption(spins: list[float]) -> str:
    """Caption sentence naming the states behind "Pumped" and "Other" for each spin in the table."""
    from spinlabs.plotter import init_state_label

    def states(spin: float, role: str) -> str:
        names = T1_STATE_ROLES[spin][role]
        text = init_state_label(names[0])
        if len(names) > 1:
            text += ", or " + " / ".join(init_state_label(n) for n in names) + " where they differ,"
        return text

    per_role = {
        role: "; ".join(f"{states(spin, role)} for $S={_spin_tex(spin)}$" for spin in spins) for role in T1_ROLES
    }
    return (f"Pumped: $T_1$ from the optically pumped initial state ({per_role['pumped']}); "
            f"Other: from the remaining initial state ({per_role['other']}).")


def render_defect_table(
    merged: list[dict],
    temperature: float = 300.0,
    include_t1: bool = True,
    label: str = "tab:zfs_d",
    experiment_root: str | Path | None = None,
) -> str:
    """LaTeX table of D (MHz) and, optionally, T1 (ms) from the pumped and the other initial state.

    One row per defect; the values of the different supercells
    are comma-separated with a superscript letter per cell, explained in the
    caption. Rows are grouped under base-crystal headers (4H-SiC, Diamond); the
    configuration comes from DEFECT_INFO, the measured D with its citation from the defect's
    experimental_data/<defect>/D.json (spinlabs.experimental): in ``experiment_root`` when given, else in the
    working directory's experimental_data/ (--- without one).
    The methods are named UO (unpaired orbitals) and AO (all orbitals), FD for the full decontamination. The T1
    columns are spin-independent: :data:`T1_STATE_ROLES` names each spin's
    pumped and other states, and the caption spells them out.
    Requires ``booktabs`` and ``siunitx``.
    """
    letters = assign_letters(merged)

    def joined(values: list[tuple[float | None, str]], scale: float = 1.0) -> str:
        parts = []
        for value, cell in values:
            if value is None or not np.isfinite(value):
                continue
            letter = letters.get(cell, "")
            number = _fmt_sig(value * scale).strip("$")  # one math group with its superscript
            parts.append(f"${number}" + (rf"^{{({letter})}}" if letter else "") + "$")
        return ", ".join(parts) or "---"

    def joined_t1(cells: list[dict], column: str, states: tuple[str, ...]) -> str:
        """T1 (ms) of the first of ``states`` per cell, plus the others where they differ (shown "a / b")."""
        parts = []
        for entry in cells:
            numbers: list[str] = []
            for state in states:
                value = entry["t1"].get((column, state))
                if value is None or not np.isfinite(value):
                    continue
                number = _fmt_sig(value * 1e3).strip("$")
                if number not in numbers:
                    numbers.append(number)
            if numbers:
                letter = letters.get(entry["cell"], "")
                parts.append("$" + " / ".join(numbers) + (rf"^{{({letter})}}" if letter else "") + "$")
        return ", ".join(parts) or "---"

    grouped: dict[str, list[dict]] = {}
    for row in merged:
        grouped.setdefault(row["defect"], []).append(row)

    # Spin of each defect with T1 data; a spin missing from T1_STATE_ROLES shows --- and is reported.
    spins: dict[str, float | None] = {}
    if include_t1:
        for defect, cells in grouped.items():
            states = {state for e in cells for _, state in e["t1"]}
            if not states:
                continue
            spin = spins[defect] = _t1_spin(defect, states)
            if spin not in T1_STATE_ROLES:
                LOGGER.warning(
                    f"{defect}: no T1 state mapping for spin S = {spin} (T1_STATE_ROLES); its T1 columns show ---"
                )

    entries = [e for cells in grouped.values() for e in cells]
    columns = list(COLUMNS) + [
        c for c in OPTIONAL_COLUMNS
        if any(e["d"].get(c) is not None or any(k[0] == c for k in e["t1"]) for e in entries)
    ]
    t1_keys = [(c, role) for c in columns for role in T1_ROLES] if include_t1 else []
    n_d = len(columns)
    n_cols = 3 + n_d + len(t1_keys)
    mhz = r"(\si{\mega\hertz})"
    head = [r"Defect", "Configuration", r"$D_\text{experiment}$"]
    head += [rf"$D_\text{{{COLUMN_NAMES[c]}}}$" for c in columns]
    sub = ["", "", mhz] + [mhz] * n_d
    rules = ""
    if include_t1:
        n_roles = len(T1_ROLES)
        head += [rf"\multicolumn{{{n_roles}}}{{c}}{{$T_{{1,\text{{{COLUMN_NAMES[c]}}}}}$ (ms)}}" for c in columns]
        sub += [role.capitalize() for _, role in t1_keys]
        rules = "    " + " ".join(
            rf"\cmidrule(lr){{{4 + n_d + i * n_roles}-{3 + n_d + (i + 1) * n_roles}}}" for i in range(len(columns))
        ) + "\n"

    footnote = "; ".join(f"({letter}) cell size {cell}" for cell, letter in letters.items())
    caption = "Zero-field splitting parameter $D$"
    if include_t1:
        caption += " and longitudinal relaxation $T_1$"
    caption += " of the treated point defects."
    if include_t1:
        caption += f" The presented $T_1$ value is for a system at $T = {temperature:g}$~K."
        shown = sorted({spin for spin in spins.values() if spin in T1_STATE_ROLES})
        if shown:
            caption += " " + _roles_caption(shown)
    if footnote:
        caption += f" The superscripts refer to different defect supercells: {footnote}."
    env = "table*" if include_t1 else "table"  # the T1 columns need the full page width
    lines = [
        rf"\begin{{{env}}}[htbp]",
        rf"  \caption{{{caption}}}",
        r"  \centering",
        rf"  \begin{{tabular}}{{ll{'c' * (n_cols - 2)}}}",
        r"    \toprule",
        "    " + " & ".join(head) + r" \\",
        rules + "    " + " & ".join(sub) + r" \\",
        r"    \midrule",
    ]
    last_base = None
    for defect in sorted(grouped, key=lambda d: (base_crystal_of(d) == "Diamond", d)):
        base = base_crystal_of(defect)
        if base != last_base:
            if last_base is not None:
                lines.append(r"    \midrule")
            lines.append(rf"    \multicolumn{{{n_cols}}}{{c}}{{\textit{{{base}}}}} \\")
            last_base = base
        cells = grouped[defect]
        info = DEFECT_INFO.get(defect, {})
        folder = find_experiment_folder(defect, root=experiment_root)
        measured = read_measured_d(folder) if folder is not None else None
        experiment = measured["d_mhz"] if measured else "---"
        if measured and measured["cite"]:
            experiment += rf"~\cite{{{measured['cite']}}}"
        values = [info.get("name") or tex_defect(defect), info.get("configuration") or "---", experiment]
        values += [joined([(e["d"][c], e["cell"]) for e in cells]) for c in columns]
        roles = T1_STATE_ROLES.get(spins.get(defect), {})
        values += [joined_t1(cells, column, roles.get(role, ())) for column, role in t1_keys]
        lines.append("    " + " & ".join(values) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        rf"  \label{{{label}}}",
        rf"\end{{{env}}}",
    ]
    return "\n".join(lines) + "\n"
