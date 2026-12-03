"""LaTeX tables built from the analysis runs in the registry."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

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
