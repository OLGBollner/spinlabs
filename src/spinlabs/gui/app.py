"""Tk application for the convergence viewer.

The heavy analysis lives in :mod:`spinlabs.gui.analysis` and
:mod:`spinlabs.gui.plots`; this module only wires it to widgets so it can be
tested headlessly.  Tkinter is stdlib but not guaranteed on every Python
installation, so the import failure is turned into a helpful message.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")  # must precede the pyplot import in gui.plots

from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from spinlabs.convergence import SNR_TARGET, TRUNC_TOL, format_snr
from spinlabs.convergence_channels import CHANNELS, CHANNEL_NAMES, ChannelAnalysis
from spinlabs.convergence_summary import WEAK_FRACTION
from spinlabs.gui import plots, theme
from spinlabs.gui.analysis import ModeEntry, NormResult, PackSession
from spinlabs.gui.catalog import Catalog, Group, Scheme
from spinlabs.gui.collector import MainThreadCollector
from spinlabs.gui.comparison import ComparisonTab
from spinlabs.gui.phonon_viewer import PhononViewerTab
from spinlabs.gui.thermal import ThermalTab
from spinlabs.gui.production import (
    ProductionPackage,
    ProductionSession,
    production_packages,
    production_setups,
    stop_worker,
    version_labels,
    worker_executor,
)
from spinlabs.gui.state import GuiState, TabState, load_state, save_state
from spinlabs.gui.tabs import TabView
from spinlabs.gui.tooltips import Tooltip
from spinlabs.gui.widgets import FigureHost, ReportData, ScrollableFrame, _fmt, _safe_name
from spinlabs.figure_style import paper_style, to_paper_layout
from spinlabs.logging_utils import get_logger
from spinlabs.methods import normalize_calc_method
from spinlabs.utils import resolve_path

LOGGER = get_logger(__name__)
_REPORT_HEIGHT = 230
DATA_LIST_FRACTION = 0.55  # the Data tab's list: at least this share of its height by default (the divider moves it)


@dataclass
class ColumnState:
    scheme: Scheme
    date: str
    session: PackSession
    plot_label: str = ""

    @property
    def label(self) -> str:
        return self.scheme.label

    @property
    def path(self) -> Path:
        return self.session.path


class PackTab(ttk.Frame):
    """One defect tab: columns (schemes) plus Summary/Mode detail views."""

    def __init__(self, master, app: "ConvergenceApp", group: Group, columns_spec: list[tuple[str, str]] | None):
        super().__init__(master, style="Card.TFrame")
        self.app = app
        self.group = group
        self.key = group.key  # the tab's key in ConvergenceApp.tabs (comparison tabs: "comparison:<n>")
        self.columns: list[ColumnState] = []
        self.mode_cache = app.mode_cache
        self.forward = True
        self.central = False
        self.display = "norm"
        self.phonon_preference = "auto"
        self.noise: float | None = None
        self.target = SNR_TARGET
        self.tol = TRUNC_TOL
        self.weak_fraction = WEAK_FRACTION
        self.drop_anchor = False
        self.deviation = False
        self.quad = False
        self.visible_modes: set[int] = set()
        self.active_mode: int | None = None
        self.active_column = 0
        self._mode_entries: dict[int, ModeEntry] = {}
        self._summary_columns = None
        self._mode_result = None
        self._last_render_keys: dict[int, tuple | None] = {0: None, 1: None}
        self._last_report_key: tuple | None = None

        self.nested = ttk.Notebook(self)
        # Ttk notebook pages must be children of the notebook, not of PackTab.
        self.summary_view = FigureHost(self.nested)
        self.mode_page = ttk.Frame(self.nested, style="Card.TFrame")
        mode_bar = ttk.Frame(self.mode_page, style="Card.TFrame")
        mode_bar.pack(fill=tk.X, padx=10, pady=(8, 4))
        ttk.Label(mode_bar, text="Column:", style="CardMuted.TLabel").pack(side=tk.LEFT)
        self.column_combo = ttk.Combobox(
            mode_bar, textvariable=app.active_column_var, state="readonly", width=24
        )
        self.column_combo.pack(side=tk.LEFT, padx=(4, 0))
        self.mode_view = FigureHost(self.mode_page)
        self.mode_view.pack(fill=tk.BOTH, expand=True)
        self.nested.add(self.summary_view, text="Summary")
        self.nested.add(self.mode_page, text="Mode detail")
        self.nested.pack(fill=tk.BOTH, expand=True)
        self.nested.bind("<<NotebookTabChanged>>", lambda _e: self.render_current())
        self.set_columns(columns_spec, initial=True)

    # -- columns and modes -------------------------------------------------

    def default_columns(self) -> list[tuple[str, str]]:
        return [(scheme.id, scheme.latest.date) for scheme in self.group.schemes]

    def set_columns(self, columns_spec: list[tuple[str, str]] | None, *, initial: bool = False) -> None:
        spec = list(dict(self.default_columns() if columns_spec is None else columns_spec).items())
        old_visible = set(self.visible_modes)
        old_modes = set(self._mode_entries)
        old_active = self.active_mode
        old_active_col = self.active_column
        old_sessions = {col.scheme.id: col.session for col in self.columns}
        columns: list[ColumnState] = []
        for scheme_id, date in spec:
            scheme = self.group.scheme(scheme_id)
            if scheme is None:
                continue
            item = scheme.file_for(date)
            session = old_sessions.get(scheme_id)
            if session is None or session.path != item.path:
                session = PackSession(
                    item.path, scheme.label, self.group.displacement, self.mode_cache,
                    phonon_preference=self.phonon_preference,
                )
            columns.append(
                ColumnState(
                    scheme, item.date, session,
                    f"{self.group.defect}_{self.group.cell} {scheme.label}".strip(),
                )
            )
        self.columns = columns
        entries: dict[int, ModeEntry] = {}
        for column in columns:
            for entry in column.session.modes():
                current = entries.get(entry.mode)
                if current is None or (current.symmetry is None and entry.symmetry is not None):
                    entries[entry.mode] = entry
        self._mode_entries = entries
        if initial or not old_modes:
            self.visible_modes = set(entries)
        else:
            # Keep the user's choices; newly discovered modes start visible.
            self.visible_modes = (old_visible & set(entries)) | (set(entries) - old_modes)
        if old_active in entries:
            self.active_mode = old_active
        else:
            self.active_mode = min(entries) if entries else None
        self.active_column = min(old_active_col, max(0, len(columns) - 1))
        self._last_render_keys = {0: None, 1: None}
        self._last_report_key = None
        self.sync_column_combo()
        self.render_current()

    def set_phonon_preference(self, preference: str) -> None:
        preference = preference if preference in ("auto", "aligned", "unaligned") else "auto"
        self.phonon_preference = preference
        spec = [(column.scheme.id, column.date) for column in self.columns]
        for column in self.columns:
            column.session.set_phonon_preference(preference)
        self.set_columns(spec, initial=False)

    def sync_column_combo(self) -> None:
        labels = [col.label for col in self.columns]
        self.column_combo["values"] = labels
        if labels:
            previous = self.app._syncing
            self.app._syncing = True
            try:
                self.app.active_column_var.set(labels[min(self.active_column, len(labels) - 1)])
            finally:
                self.app._syncing = previous

    @property
    def active_session(self) -> PackSession | None:
        if not self.columns:
            return None
        return self.columns[min(self.active_column, len(self.columns) - 1)].session

    @property
    def mode_entries(self) -> dict[int, ModeEntry]:
        return self._mode_entries

    def enabled_schemes(self) -> tuple[str, ...]:
        out = []
        if self.forward:
            out.append("forward")
        if self.central:
            out.append("central")
        return tuple(out)

    def set_visible(self, modes: set[int], visible: bool) -> None:
        if visible:
            self.visible_modes |= set(modes)
        else:
            self.visible_modes -= set(modes)
        self.render_current()

    def invert_visible(self, modes: set[int]) -> None:
        for mode in modes:
            if mode in self.visible_modes:
                self.visible_modes.discard(mode)
            else:
                self.visible_modes.add(mode)
        self.render_current()

    # -- analysis and rendering -------------------------------------------

    def _norm(self, column: ColumnState, central: bool) -> NormResult:
        try:
            return column.session.norm(
                self.visible_modes, noise=self.noise, target=self.target, tol=self.tol, central=central
            )
        except Exception as exc:  # one broken pack must not take down the tab
            LOGGER.exception("norm analysis failed for %s", column.path)
            return NormResult([], float("nan"), float("nan"), central, [str(exc)])

    def _column_note(self, column: ColumnState) -> str:
        availability = column.session.availability()
        if not availability.has_q0:
            return "no Q=0 anchor (no pert=0 run and no d0 key); Summary cannot measure differences"
        if not availability.has_minus:
            return "no -Q runs; Central differences are unavailable"
        return ""

    def _channels(self, column: ColumnState) -> ChannelAnalysis:
        try:
            return column.session.channels(
                self.visible_modes, schemes=self.enabled_schemes(), noise=self.noise, target=self.target,
                tol=self.tol, weak_fraction=self.weak_fraction,
            )
        except Exception as exc:
            LOGGER.exception("channel analysis failed for %s", column.path)
            return ChannelAnalysis(
                path=column.path, sigma=float("nan"), offset=float("nan"), modes=[], errors={}, common={},
                warnings=[str(exc)],
            )

    def _render_key(self):
        return (
            self.display, self.enabled_schemes(),
            tuple(sorted(self.visible_modes)), self.active_mode, self.active_column,
            self.noise, self.target, self.tol, self.weak_fraction,
            self.drop_anchor, self.deviation, self.quad,
            tuple((str(column.path), column.date) for column in self.columns),
        )

    def render_current(self) -> None:
        view = self.nested.index("current")
        key = self._render_key()
        if key != self._last_render_keys[view]:
            self.app.set_busy(True)
            try:
                if view == 1:
                    self.render_mode()
                else:
                    self.render_summary()
            finally:
                self.app.set_busy(False)
            self._last_render_keys[view] = key
        report_key = (view, key)
        if report_key != self._last_report_key:
            self.update_report()
            self._last_report_key = report_key
        self.app.set_status(self.status_text())

    def status_text(self) -> str:
        if not self.columns:
            return "No columns selected"
        col = self.columns[min(self.active_column, len(self.columns) - 1)]
        bits = [self.group.title, f"{len(self.columns)} column(s)", col.label]
        if col.session.warnings():
            bits.append(f"{len(col.session.warnings())} warning(s)")
        return "  |  ".join(bits)

    def _summary_figure(self, *, canonical: bool = False) -> Figure:
        schemes = self.enabled_schemes()
        if not schemes:
            return plots.message_figure("Select Forward and/or Central to draw differences")
        if not self.visible_modes:
            return plots.message_figure("No modes selected for the Summary")
        if self.display == "channels":
            columns = [
                plots.ChannelColumnPlot(
                    col.plot_label, self._mode_entries, self._channels(col), self._column_note(col)
                )
                for col in self.columns
            ]
            self._summary_columns = columns
            return plots.build_channel_summary_figure(
                columns, schemes=schemes, figsize=None if canonical else self.summary_view.target_figsize(),
                canonical=canonical,
            )
        columns = [
            plots.NormColumnPlot(
                col.plot_label, self._mode_entries,
                self._norm(col, False) if "forward" in schemes else None,
                self._norm(col, True) if "central" in schemes else None,
                self._column_note(col),
            )
            for col in self.columns
        ]
        self._summary_columns = columns
        return plots.build_norm_summary_figure(
            columns, target=self.target, tol=self.tol, weak_fraction=self.weak_fraction,
            figsize=None if canonical else self.summary_view.target_figsize(), canonical=canonical,
        )

    def render_summary(self) -> None:
        self.summary_view.set_figure(self._summary_figure())

    def _mode_figure(self, *, canonical: bool = False):
        session = self.active_session
        mode = self.active_mode
        if session is None or mode is None:
            return plots.message_figure("Select a pack column and a mode"), None
        try:
            result = plots.build_mode_figure(
                session, mode, quad=self.quad, deviation=self.deviation, drop_anchor=self.drop_anchor,
                noise=self.noise, snr_target=self.target, trunc_tol=self.tol, schemes=self.enabled_schemes(),
                figsize=None if canonical else self.mode_view.target_figsize(), canonical=canonical,
            )
        except Exception as exc:
            return plots.message_figure(str(exc)), None
        return result.figure, result

    def render_mode(self) -> None:
        figure, result = self._mode_figure()
        self._mode_result = result
        self.mode_view.set_figure(figure)

    def canonical_figure(self, paper: bool = False) -> Figure:
        """The figure for a file, independent of the window size.

        The GUI applies its own muted Matplotlib style for the screen.  Exports
        are rebuilt under Matplotlib's default style so they match the figures
        written by ``spinlabs plot convergence``, or with ``paper`` in the paper
        figures' style and width (spinlabs.figure_style).
        """
        context = paper_style() if paper else matplotlib.rc_context(matplotlib.rcParamsDefault)
        with context:
            if self.nested.index("current") == 1:
                figure, _result = self._mode_figure(canonical=True)
            else:
                figure = self._summary_figure(canonical=True)
            if paper:
                to_paper_layout(figure)
            return figure

    # -- report ------------------------------------------------------------

    def _details(self) -> str:
        active_label = "—"
        if self.active_mode is not None:
            entry = self._mode_entries.get(self.active_mode)
            if entry is not None:
                active_label = entry.label
            else:
                active_label = str(self.active_mode)
        lines = [
            f"{self.group.title}  ({self.group.displacement})",
            f"tab: {len(self.columns)} column(s); view: {self.nested.tab(self.nested.select(), 'text')}",
            f"modes visible: {len(self.visible_modes)} / {len(self.mode_entries)}; "
            f"active mode: {active_label}",
        ]
        for column in self.columns:
            lines.append("")
            lines.append(f"column: {column.plot_label}  ({column.path})")
            phonon = column.session.phonon_path
            if phonon is not None:
                lines.append(f"  phonon: {phonon}")
            for warning in column.session.warnings():
                lines.append(f"  warning: {warning}")
        if self.nested.index("current") == 0:
            if self.display == "channels":
                for column in self.columns:
                    analysis = self._channels(column)
                    lines.append("")
                    lines.append(f"[{column.label}] coupling channels")
                    for warning in analysis.warnings:
                        lines.append(f"  warning: {warning}")
                    lines.extend("  " + line for line in plots.channel_report_lines(analysis))
            else:
                for column in self.columns:
                    if column.session.path != (self.active_session.path if self.active_session else None):
                        continue
                    forward = self._norm(column, False) if self.forward else None
                    central = self._norm(column, True) if self.central else None
                    for scheme, result in (("forward", forward), ("central", central)):
                        if result is None:
                            continue
                        lines.append("")
                        lines.append(f"[{column.label}] {scheme}: σ = {_fmt(result.sigma)} MHz, "
                                     f"D0 offset {_fmt(result.offset)} MHz")
                        for warning in result.warnings:
                            lines.append(f"  warning: {warning}")
                        row = next((r for r in result.rows if int(r[0]) == self.active_mode), None)
                        if row is not None:
                            lines.append(format_snr(row[4], sorted({abs(float(x)) for x in row[1] if x != 0})))
        else:
            result = self._mode_result
            if result is not None:
                lines.append("")
                lines.append(f"noise σ = {_fmt(result.noise)} MHz; D0 offset {_fmt(result.offset)} MHz")
                for warning in result.warnings:
                    lines.append(f"warning: {warning}")
                lines.extend(result.extra_lines)
                if result.report is not None and self.columns:
                    column = self.columns[min(self.active_column, len(self.columns) - 1)]
                    central = bool(self.central and not self.forward)
                    row = next((r for r in self._norm(column, central).rows
                                if int(r[0]) == self.active_mode), None)
                    if row is not None:
                        lines.append(format_snr(row[4], sorted({abs(float(x)) for x in row[1] if x != 0})))
        return "\n".join(lines)

    def report(self) -> ReportData:
        if self.nested.index("current") == 0 and self.display == "channels":
            return self._channel_report()
        if self.nested.index("current") == 1:
            return self._mode_report()
        return self._norm_report()

    def update_report(self) -> None:
        self.app.set_report(self.report())

    def _norm_report(self) -> ReportData:
        columns = [
            ("column", "Column", 90), ("scheme", "Scheme", 70), ("mode", "Mode", 55),
            ("sym", "Sym", 45), ("freq", "freq/meV", 65), ("b", "b", 70), ("c", "2c", 70),
            ("lo1", "q_lo1", 65), ("hi1", "q_hi1", 65), ("lo2", "q_lo2", 65), ("hi2", "q_hi2", 65),
            ("flags", "Flags", 120),
        ]
        rows: list[dict[str, str]] = []
        for column in self.columns:
            for scheme, enabled, central in (("forward", self.forward, False), ("central", self.central, True)):
                if not enabled:
                    continue
                result = self._norm(column, central)
                for mode, _p, _first, _second, report in result.rows:
                    entry = self._mode_entries.get(int(mode), ModeEntry(int(mode)))
                    flags = []
                    if not report.b_resolved:
                        flags.append("b~0")
                    if not report.c_resolved:
                        flags.append("c~0")
                    if not report.next1_resolved:
                        flags.append("1st upper bound")
                    if not report.next2_resolved:
                        flags.append("2nd upper bound")
                    rows.append({
                        "column": column.plot_label, "scheme": scheme, "mode": str(int(mode)),
                        "sym": entry.symmetry or "", "freq": _fmt(entry.frequency, 3), "b": _fmt(report.b),
                        "c": _fmt(2 * report.c), "lo1": _fmt(report.q_lo1), "hi1": _fmt(report.q_hi1),
                        "lo2": _fmt(report.q_lo2), "hi2": _fmt(report.q_hi2), "flags": ", ".join(flags),
                    })
        return ReportData(columns, rows, self._details())

    def _channel_report(self) -> ReportData:
        columns = [
            ("column", "Column", 90), ("mode", "Mode", 55), ("sym", "Sym", 45), ("freq", "freq/meV", 65),
            ("order", "Order", 55), ("channel", "Channel", 75), ("scheme", "Scheme", 65), ("q0", "Q→0", 75),
            ("lo", "q_lo", 65), ("hi", "q_hi", 65), ("flags", "Flags", 140),
        ]
        rows: list[dict[str, str]] = []
        for column in self.columns:
            analysis = self._channels(column)
            for mode in analysis.modes:
                entry = self._mode_entries.get(mode.mode, ModeEntry(mode.mode, mode.symmetry, mode.frequency))
                for order in (1, 2):
                    for channel in CHANNELS:
                        for scheme in self.enabled_schemes():
                            series = mode.get(order, channel, scheme)
                            if series is None:
                                continue
                            window = series.window
                            flags = []
                            if not window.allowed:
                                flags.append("forbidden")
                            if not window.resolved:
                                flags.append("unresolved")
                            if window.weak:
                                flags.append("weak")
                            if not window.upper_known:
                                flags.append("upper bound")
                            rows.append({
                                "column": column.plot_label, "mode": str(mode.mode), "sym": entry.symmetry or "",
                                "freq": _fmt(entry.frequency, 3),
                                "order": "first" if order == 1 else "second", "channel": CHANNEL_NAMES[channel],
                                "scheme": scheme, "q0": _fmt(series.q0), "lo": _fmt(window.q_lo),
                                "hi": _fmt(window.q_hi), "flags": ", ".join(flags),
                            })
        return ReportData(columns, rows, self._details())

    def _mode_report(self) -> ReportData:
        columns = [
            ("mode", "Mode", 50), ("sym", "Sym", 45), ("freq", "freq/meV", 65),
            ("b", "slope b", 75), ("c", "2c", 75), ("lo", "safe q_lo", 75), ("hi", "safe q_hi", 75),
            ("flags", "Flags", 140),
        ]
        rows: list[dict[str, str]] = []
        session = self.active_session
        if session is not None and self.active_mode is not None:
            entry = self._mode_entries.get(self.active_mode, ModeEntry(self.active_mode))
            central = bool(self.central and not self.forward)
            result = self._norm(self.columns[min(self.active_column, len(self.columns) - 1)], central)
            row = next((r for r in result.rows if int(r[0]) == self.active_mode), None)
            if row is not None:
                report = row[4]
                rows.append({
                    "mode": str(self.active_mode), "sym": entry.symmetry or "", "freq": _fmt(entry.frequency, 3),
                    "b": _fmt(report.b), "c": _fmt(2 * report.c), "lo": _fmt(report.q_lo1),
                    "hi": _fmt(report.q_hi1),
                    "flags": ", ".join(
                        flag for flag, on in (("b~0", not report.b_resolved), ("c~0", not report.c_resolved))
                        if on
                    ),
                })
        return ReportData(columns, rows, self._details())

    def save_stem(self) -> str:
        view = "mode%d" % self.active_mode if self.nested.index("current") == 1 else (
            "channels" if self.display == "channels" else "convergence"
        )
        return _safe_name(f"{self.group.title}_{view}")

    def visible_figure(self) -> Figure | None:
        return self.mode_view.figure if self.nested.index("current") == 1 else self.summary_view.figure

    def destroy(self):
        for host in (self.summary_view, self.mode_view):
            if host.figure is not None:
                plt.close(host.figure)
                host.figure = None
        super().destroy()

    def state(self) -> TabState:
        return TabState(
            group_key=self.group.key,
            columns=[{"scheme": col.scheme.id, "date": col.date} for col in self.columns],
            visible_modes=sorted(self.visible_modes),
            active_mode=self.active_mode,
            active_column=self.active_column,
            forward=self.forward,
            central=self.central,
            display=self.display,
            phonon=self.phonon_preference,
            noise=self.noise,
            target=self.target,
            tol=self.tol,
            weak_fraction=self.weak_fraction,
            drop_anchor=self.drop_anchor,
            deviation=self.deviation,
            quad=self.quad,
        )


DATA_KINDS = ("All", "Convergence", "Production")  # the Data tab's kind filter
_MODE_GROUP = "symmetry:"  # iid prefix of the mode list's symmetry groups
_CONV_ROOT, _PROD_ROOT = "__convergence__", "__production__"  # the two groups of the Data list

class ConvergenceApp:
    """Main window and the registry/control/report wiring."""

    def __init__(self, root: tk.Tk, paths: list[Path] | None = None):
        self.root = root
        self.root.title("SpinLabs · Convergence viewer")
        self.state = load_state()
        try:
            self.root.geometry(self.state.geometry)
        except tk.TclError:
            self.root.geometry("1500x950")
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.mode_cache: dict = {}
        self.catalog = Catalog()
        self.tabs: dict[str, PackTab | ComparisonTab | PhononViewerTab] = {}
        self._tab_by_tabid: dict[str, PackTab | ComparisonTab | PhononViewerTab] = {}
        # Production couplings, spectra, rates and T1 are computed in a separate worker process, one job at a
        # time: the window keeps the interpreter to itself and no Tk object is ever touched by another thread
        self.executor = worker_executor()
        self._sessions: dict[str, ProductionSession] = {}
        # Production sidebar: one row per setup (defect, cell, method, step), its versions newest first, and
        # the version chosen in the date dropdown (the latest unless changed)
        self._production_setups: dict[str, list[ProductionPackage]] = {}
        self._production_choice: dict[str, str] = {}
        self._comparison_count = 0
        self._viewer_count = 0
        self._thermal_count = 0
        self._syncing = False
        self._restoring = False
        self._closed = False
        self._tooltips: list[Tooltip] = []
        self._group_by_row: dict[str, Group] = {}

        self._style()
        self._build_vars()
        self._build_menu()
        self._build_header()
        self._build_toolbar()
        self._build_statusbar()
        self._build_layout()
        self._build_data_tab()
        self._build_view_tab()
        self._build_report()
        self.refresh_registry(initial=True)
        self._restore_or_open(paths)

    # -- construction ------------------------------------------------------

    def _style(self) -> None:
        self.palette = theme.apply_theme(self.root)
        self.family = theme.font_family(self.root)
        theme.style_matplotlib()
        # A closed dropdown or a spinbox must not change its value under the mouse wheel: scrolling the sidebar
        # over one changed it by accident. Without the class binding the wheel reaches the sidebar's own scroll
        # (ScrollableFrame binds it for all widgets); an open dropdown's list still scrolls, and a spinbox still
        # steps with its arrows and the Up/Down keys.
        for widget_class in ("TCombobox", "TSpinbox"):
            for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.root.unbind_class(widget_class, event)

    def _tip(self, widget, text: str) -> None:
        self._tooltips.append(Tooltip(widget, text, palette=self.palette, family=self.family))

    def _build_header(self) -> None:
        p = self.palette
        header = tk.Frame(self.root, background=p.header_bg, height=78)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)
        inner = tk.Frame(header, background=p.header_bg)
        inner.pack(fill=tk.BOTH, expand=True, padx=20, pady=12)
        left = tk.Frame(inner, background=p.header_bg)
        left.pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(
            left, text="SpinLabs", background=p.header_bg, foreground=p.header_text,
            font=(self.family, 18, "bold"),
        ).pack(anchor=tk.W)
        tk.Label(
            left, text="Convergence viewer  ·  norm and V\u0394n coupling channels  ·  production comparisons",
            background=p.header_bg, foreground=p.header_muted, font=(self.family, 9),
        ).pack(anchor=tk.W, pady=(2, 0))
        right = tk.Frame(inner, background=p.header_bg)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        tk.Label(
            right, text="REGISTRY-DRIVEN", background=p.header_bg, foreground=p.header_text,
            font=(self.family, 8, "bold"),
        ).pack(anchor=tk.E)
        tk.Label(
            right, text="TK + MATPLOTLIB", background=p.header_bg, foreground=p.header_muted,
            font=(self.family, 8),
        ).pack(anchor=tk.E, pady=(2, 0))

    def _build_vars(self) -> None:
        self.filter_defect = tk.StringVar(value="All")
        self.filter_cell = tk.StringVar(value="All")
        self.filter_method = tk.StringVar(value="All")
        self.filter_displacement = tk.StringVar(value="All")
        self.latest_only = tk.BooleanVar(value=True)
        self.filter_kind = tk.StringVar(value="All")
        self.paper_figures = tk.BooleanVar(value=self.state.paper_figures)  # Save figure: the paper style  # Data tab: All, Convergence or Production (DATA_KINDS)
        self.forward_var = tk.BooleanVar(value=True)
        self.central_var = tk.BooleanVar(value=False)
        self.display_var = tk.StringVar(value="Norm")
        self.active_column_var = tk.StringVar(value="")
        self.phonon_var = tk.StringVar(value="Auto")
        self.mode_filter = tk.StringVar(value="")
        self.noise_auto = tk.BooleanVar(value=True)
        self.noise_var = tk.StringVar(value="")
        self.target_var = tk.StringVar(value=f"{SNR_TARGET:g}")
        self.tol_var = tk.StringVar(value=f"{TRUNC_TOL:g}")
        self.weak_var = tk.StringVar(value=f"{WEAK_FRACTION:g}")
        self.drop_anchor_var = tk.BooleanVar(value=False)
        self.deviation_var = tk.BooleanVar(value=False)
        self.quad_var = tk.BooleanVar(value=False)
        self.report_visible = tk.BooleanVar(value=self.state.report_visible)
        self.status_var = tk.StringVar(value="Ready")
        for var in (self.forward_var, self.central_var, self.display_var, self.active_column_var):
            var.trace_add("write", self._on_view_control)
        self.mode_filter.trace_add("write", lambda *_: self._populate_mode_tree())
        self.noise_auto.trace_add("write", lambda *_: self._update_noise_sensitivity())

    def _build_menu(self) -> None:
        menu = tk.Menu(self.root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open file(s)…", command=self.open_files)
        file_menu.add_command(label="Open decont folder…", command=self.open_folder)
        file_menu.add_command(label="New comparison", command=lambda: self.new_comparison())
        file_menu.add_separator()
        file_menu.add_command(label="Refresh registry", command=self.refresh_registry)
        file_menu.add_separator()
        save_menu = tk.Menu(file_menu, tearoff=False)
        self._fill_save_menu(save_menu)
        file_menu.add_cascade(label="Save figure", menu=save_menu)
        file_menu.add_command(label="Export table CSV…", command=self.export_csv)
        file_menu.add_separator()
        file_menu.add_command(label="Close tab", command=self.close_tab, accelerator="Ctrl+W")
        file_menu.add_command(label="Close other tabs", command=self.close_other_tabs)
        file_menu.add_command(label="Close all tabs", command=self.close_all_tabs)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.quit, accelerator="Ctrl+Q")
        menu.add_cascade(label="File", menu=file_menu)
        view_menu = tk.Menu(menu, tearoff=False)
        view_menu.add_checkbutton(label="Report pane", variable=self.report_visible, command=self._toggle_report)
        view_menu.add_command(label="Summary", command=lambda: self._select_view(0))
        view_menu.add_command(label="Mode detail", command=lambda: self._select_view(1))
        menu.add_cascade(label="View", menu=view_menu)
        help_menu = tk.Menu(menu, tearoff=False)
        help_menu.add_command(label="About", command=self.about)
        menu.add_cascade(label="Help", menu=help_menu)
        self.root.config(menu=menu)
        self.root.bind("<Control-w>", self._close_shortcut)
        self.root.bind("<Control-W>", self._close_shortcut)
        self.root.bind("<Control-q>", self._quit_shortcut)

    def _typing_has_focus(self) -> bool:
        focus = self.root.focus_get()
        return isinstance(focus, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox))

    def _close_shortcut(self, _event=None):
        if not self._typing_has_focus():
            self.close_tab()
        return "break"

    def _quit_shortcut(self, _event=None):
        if not self._typing_has_focus():
            self.quit()
        return "break"

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self.root, style="Toolbar.TFrame", padding=(14, 6))
        bar.pack(side=tk.TOP, fill=tk.X)
        open_button = ttk.Button(bar, text="Open…", command=self.open_files, style="Accent.TButton")
        open_button.pack(side=tk.LEFT, padx=(0, 6))
        self._tip(open_button, "Open an unregistered convergence file or decont folder.")
        refresh_button = ttk.Button(bar, text="Refresh", command=self.refresh_registry)
        refresh_button.pack(side=tk.LEFT, padx=(0, 2))
        self._tip(refresh_button, "Re-read the registry and refresh the defect groups.")
        save_button = ttk.Menubutton(bar, text="Save figure")
        save_menu = tk.Menu(save_button, tearoff=False)
        self._fill_save_menu(save_menu)
        save_button.configure(menu=save_menu)
        self._save_menu = save_menu
        save_button.pack(side=tk.LEFT, padx=(0, 2))
        self._tip(save_button, "Save the current view as a PNG, SVG or PDF figure: in the paper style "
                               "(fonts, line widths, journal column width, panel letters) by default, or in the "
                               "CLI's style with Paper style unticked.")
        csv_button = ttk.Button(bar, text="Export CSV", command=self.export_csv)
        csv_button.pack(side=tk.LEFT, padx=(0, 2))
        self._tip(csv_button, "Export the current report table as a CSV file.")
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=2)
        close_button = ttk.Button(bar, text="Close tab", command=self.close_tab)
        close_button.pack(side=tk.LEFT)
        self._tip(close_button, "Close the active pack tab (Ctrl+W).")
        ttk.Label(
            bar, text="Convergence data, fits and spin–phonon channels", style="CardMuted.TLabel",
        ).pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Separator(self.root, orient=tk.HORIZONTAL).pack(side=tk.TOP, fill=tk.X)

    def _build_statusbar(self) -> None:
        self.statusbar = ttk.Frame(self.root, style="Status.TFrame", padding=(14, 4))
        self.statusbar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(
            self.statusbar, textvariable=self.status_var, style="Status.TLabel", anchor=tk.W,
        ).pack(fill=tk.X)

    def _build_layout(self) -> None:
        p = self.palette
        self.paned = tk.PanedWindow(
            self.root, orient=tk.VERTICAL, sashwidth=8, sashrelief=tk.FLAT, background=p.background,
            borderwidth=0,
        )
        self.paned.pack(fill=tk.BOTH, expand=True)
        self.main_paned = tk.PanedWindow(
            self.paned, orient=tk.HORIZONTAL, sashwidth=8, sashrelief=tk.FLAT, background=p.background,
            borderwidth=0,
        )
        self.paned.add(self.main_paned, stretch="always")
        self.sidebar = ttk.Frame(self.main_paned, width=360, style="Card.TFrame")
        self.main_paned.add(self.sidebar, minsize=300, width=360)
        self.content = ttk.Frame(self.main_paned, style="Card.TFrame")
        self.main_paned.add(self.content, stretch="always")
        self.side_notebook = ttk.Notebook(self.sidebar)
        self.side_notebook.pack(fill=tk.BOTH, expand=True, padx=(8, 4), pady=(4, 4))
        # Data: the registry's convergence packs and the production packages in one list, grouped by kind
        self.data_tab = ttk.Frame(self.side_notebook, style="Card.TFrame", padding=(8, 8))
        self.view_tab = ttk.Frame(self.side_notebook, style="Card.TFrame", padding=0)
        self.side_notebook.add(self.data_tab, text="Data")
        self.side_notebook.add(self.view_tab, text="View")
        self.report_frame = ttk.Frame(self.paned, style="Card.TFrame")
        self.paned.add(self.report_frame, height=_REPORT_HEIGHT, stretch="never")
        self.welcome = ttk.Frame(self.content, style="Card.TFrame")
        self.welcome_label = ttk.Label(
            self.welcome,
            text="No pack open.\nPick a convergence pack in the Data tab, or use File → Open.\n"
                 "Register data with `spinlabs package --conv` to fill the registry.\n\n"
                 "Compare production couplings, spectral functions, rates and T1 of several packages\n"
                 "from the Production group of the Data tab.",
            justify=tk.CENTER, style="CardMuted.TLabel", font=(self.family, 10),
        )
        self.welcome_label.pack(expand=True)
        self.notebook = TabView(
            self.content, palette=self.palette, family=self.family,
            on_change=self._on_tab_changed, on_close=self.close_tab,
        )
        self.welcome.pack(fill=tk.BOTH, expand=True)

    def _build_data_tab(self) -> None:
        """The data available for plotting: the registry's convergence packs (opened as pack tabs) and the
        production packages (compared in comparison tabs), one list grouped by kind; the actions below follow
        the selected row's kind."""
        tab = self.data_tab
        pad = {"padx": 4, "pady": 3}
        # Top row: the search, the button that opens the filter panel, Refresh
        top = ttk.Frame(tab, style="Card.TFrame")
        top.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(0, 4))
        self.data_search = tk.StringVar(value="")
        ttk.Label(top, text="Search", style="CardMuted.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        search = ttk.Entry(top, textvariable=self.data_search, width=6)
        search.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._tip(search, "Search: show only the rows whose defect, cell, method, displacement, step or dates "
                          "contain this text.")
        self.data_search.trace_add("write", lambda *_: self._populate_data())
        self.filters_button = ttk.Button(top, text="Filters", command=self.toggle_filters, width=11)
        self.filters_button.pack(side=tk.LEFT, padx=(4, 0))
        self._tip(self.filters_button, "Open or close the filters: data kind, defect, cell, method, displacement and "
                                       "Latest only. The number in brackets counts the filters set.")
        refresh = ttk.Button(top, text="Refresh", command=self.refresh_registry, width=7)
        refresh.pack(side=tk.LEFT, padx=(4, 0))
        self._tip(refresh, "Re-read the registry database: the convergence packs and the production packages.")

        # The filter panel: a drop-down over the list (place), so opening it never shrinks the list
        box = ttk.LabelFrame(tab, text="Filters", padding=(4, 2))
        self.filters_panel, self._filters_anchor = box, top
        ttk.Label(box, text="Data", style="Card.TLabel").grid(row=0, column=0, sticky="w", **pad)
        kind = ttk.Combobox(box, textvariable=self.filter_kind, values=DATA_KINDS, state="readonly", width=16)
        kind.grid(row=0, column=1, sticky="ew", **pad)
        kind.bind("<<ComboboxSelected>>", lambda _e: self._populate_data())
        self._tip(kind, "Convergence packs (spinlabs package --conv: the convergence of each mode's coupling), "
                        "production packages (spinlabs package: couplings, spectral functions, rates and T1), "
                        "or both.")
        self._filter_row(box, "Defect", self.filter_defect, 1)
        self._filter_row(box, "Cell", self.filter_cell, 2)
        self._filter_row(box, "Method", self.filter_method, 3)
        self._filter_row(box, "Displacement", self.filter_displacement, 4)
        latest = ttk.Checkbutton(box, text="Latest only (convergence)", variable=self.latest_only,
                                 command=self._populate_data)
        latest.grid(row=5, column=0, columnspan=2, sticky="w", **pad)
        self._tip(latest, "Show only the newest registered file of each convergence scheme.")
        done = ttk.Button(box, text="Close", command=self.toggle_filters)
        done.grid(row=6, column=0, columnspan=2, sticky="e", **pad)
        box.bind("<Escape>", lambda _e: self.toggle_filters())
        for var in (self.filter_kind, self.filter_defect, self.filter_cell, self.filter_method,
                    self.filter_displacement, self.latest_only):
            var.trace_add("write", lambda *_: self._update_filters_button())

        # The list above, the actions below, split by a divider the user drags: the list keeps its height when
        # the actions change (a production row's date, note and buttons), and the actions pane scrolls if short.
        p = self.palette
        self.data_split = tk.PanedWindow(tab, orient=tk.VERTICAL, sashwidth=8, sashrelief=tk.FLAT,
                                         background=p.background, borderwidth=0)
        self.data_split.pack(fill=tk.BOTH, expand=True)
        list_pane = ttk.Frame(self.data_split, style="Card.TFrame")
        self.data_tree = ttk.Treeview(list_pane, columns=("cell", "method", "detail", "date"),
                                      show=("tree", "headings"), height=20, selectmode="extended")
        tree_bar = ttk.Scrollbar(list_pane, orient=tk.VERTICAL, command=self.data_tree.yview)
        self.data_tree.configure(yscrollcommand=tree_bar.set)
        self.data_tree.heading("#0", text="Defect")
        self.data_tree.column("#0", width=112, stretch=False, anchor=tk.W)
        for key, title, width in (("cell", "Cell", 40), ("method", "Method", 70), ("detail", "Disp. / step", 72),
                                  ("date", "Date", 90)):
            self.data_tree.heading(key, text=title)
            self.data_tree.column(key, width=width, anchor=tk.W)
        self.data_tree.insert("", tk.END, iid=_CONV_ROOT, text="Convergence", open=True, tags=("group",))
        self.data_tree.insert("", tk.END, iid=_PROD_ROOT, text="Production", open=True, tags=("group",))
        self.data_tree.tag_configure("group", font=(self.family, 9, "bold"))
        self._tip(self.data_tree, "Convergence: one row per defect group (its schemes below; open it as a pack "
                                  "tab). Production: one row per setup (defect, cell, method, step) with its "
                                  "latest data; select one or more (Ctrl/Shift-click) for a comparison. "
                                  "Double-click opens or adds the row.")
        self.data_tree.bind("<<TreeviewSelect>>", lambda _e: self._on_data_select())
        self.data_tree.bind("<Double-1>", self._on_data_double_click)

        self.data_buttons = ttk.Frame(list_pane, style="Card.TFrame")  # the action buttons: one row under the list
        self.data_buttons.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=(2, 4))
        tree_bar.pack(side=tk.RIGHT, fill=tk.Y, pady=4)
        self.data_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0), pady=4)
        self.data_split.add(list_pane, minsize=150, stretch="always")
        actions_pane = ScrollableFrame(self.data_split, palette=p, padding=(0, 0))
        self.data_split.add(actions_pane, minsize=60, stretch="never")
        self.data_actions_pane = actions_pane
        body = actions_pane.content
        # the actions of the selected row's kind (_show_data_actions swaps them in)
        self.data_actions = ttk.Frame(body, style="Card.TFrame")
        self.data_actions.pack(side=tk.TOP, fill=tk.X)
        buttons = ttk.Frame(body)
        buttons.pack(side=tk.TOP, fill=tk.X, padx=6, pady=(4, 6))
        self.data_split.bind("<ButtonRelease-1>", lambda _e: self._data_divider_moved(), add="+")
        self._data_split_height = 0
        # after_idle: a sash placed inside <Configure> is undone by the pane layout that follows it
        self.data_split.bind("<Configure>", lambda _e: self.root.after_idle(self._place_data_divider), add="+")
        self._update_filters_button()

        # The actions: one row of buttons right under the list (its kind's: _show_data_actions swaps them), and
        # in the pane below, the selected production setup's date.
        def action_buttons(parent, specs) -> None:
            for col, (text, command, tip, accent) in enumerate(specs):
                button = ttk.Button(parent, text=text, command=command,
                                    style="Accent.TButton" if accent else "TButton", width=4)
                button.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 3, 0))
                parent.columnconfigure(col, weight=1, uniform="actions")
                self._tip(button, tip)

        new_tip = ("New comparison: open a new comparison tab with the selected production packages (an empty one "
                   "if none is selected).")
        # convergence: open the selected group as a pack tab (its schemes are chosen in the View tab)
        self.conv_buttons = ttk.Frame(self.data_buttons, style="Card.TFrame")
        action_buttons(self.conv_buttons, (
            ("Open tab", self.open_selected_group,
             "Open the selected defect group as a tab with every scheme at its newest date, or go to its tab if it "
             "is open. Choose the schemes and dates in the View tab.", True),
            ("New comparison", self.new_comparison_from_selection, new_tip, False),
        ))
        # production: add to the comparison / a new one, the phonon viewer, the temperature view
        self.prod_buttons = ttk.Frame(self.data_buttons, style="Card.TFrame")
        action_buttons(self.prod_buttons, (
            ("Add", self.add_to_comparison,
             "Add to comparison: add the selected packages to the open comparison tab (a new one if none is open).",
             True),
            ("New", self.new_comparison_from_selection, new_tip, False),
            ("Phonons", self.phonon_viewer_from_selection,
             "Phonon viewer: open the crystal of each selected package in a 3D viewer tab: tick phonon modes to see "
             "the atoms move as they move them together, displaced as the perturbed structures were.", False),
            ("Thermal", self.thermal_from_selection,
             "Temperature view: open the selected packages together in one temperature tab: a T slider shows which "
             "phonons carry the two-phonon rate of each channel at T (J2 times the Bose factors, as the rate "
             "integrates it) for every package, with the rates and T1 against temperature.", False),
        ))

        self.conv_actions = ttk.Frame(self.data_actions, style="Card.TFrame")  # nothing below the row
        self.prod_actions = ttk.Frame(self.data_actions, style="Card.TFrame")
        row = ttk.Frame(self.prod_actions, style="Card.TFrame")
        row.pack(fill=tk.X, padx=6, pady=(4, 2))
        ttk.Label(row, text="Date", style="CardMuted.TLabel").pack(side=tk.LEFT)
        self.production_date = tk.StringVar(value="")
        self.production_date_box = ttk.Combobox(row, textvariable=self.production_date, state="disabled")
        self.production_date_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.production_date_box.bind("<<ComboboxSelected>>", lambda _e: self._choose_production_date())
        self._tip(self.production_date_box, "The data of the selected setup to use: the latest by default; "
                  "earlier packages of the same setup, newest first.")
        self.production_hidden = ttk.Label(self.prod_actions, text="", wraplength=320, style="CardMuted.TLabel")
        self.production_hidden.pack(anchor=tk.W, padx=6)
        self._tip(self.production_hidden, "Production packages without second-order data are not listed: "
                                          "first-order-only *_1d files or empty ones have no two-phonon spectra, "
                                          "rates or T1.")
        self._data_actions: str | None = None
        self._show_data_actions("conv" if self.filter_kind.get() == "Convergence" else "prod")

        open_file = ttk.Button(buttons, text="Open file…", command=self.open_files)
        open_file.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self._tip(open_file, "Open a convergence .npz that is not in the registry (session only).")
        open_folder = ttk.Button(buttons, text="Open folder…", command=self.open_folder)
        open_folder.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
        self._tip(open_folder, "Open a full-decontamination convergence folder (session only).")
        self._reload_production()

    # -- Data tab: the filter panel and the list/actions divider ------------------------------------------------

    def toggle_filters(self) -> None:
        """Open or close the filter panel: a drop-down under the search row, over the list."""
        panel = self.filters_panel
        if panel.winfo_manager():
            panel.place_forget()
        else:
            anchor = self._filters_anchor
            panel.place(in_=anchor, x=0, rely=1.0, y=2, relwidth=1.0)
            panel.lift()
            panel.focus_set()
        self._update_filters_button()

    def _active_filters(self) -> int:
        """How many filters narrow the list: the dropdowns not at All, and Latest only switched off."""
        dropdowns = (self.filter_kind, self.filter_defect, self.filter_cell, self.filter_method,
                     self.filter_displacement)
        return sum(v.get() not in ("", "All") for v in dropdowns) + (not self.latest_only.get())

    def _update_filters_button(self) -> None:
        if not hasattr(self, "filters_button"):
            return
        n = self._active_filters()
        self.filters_button.configure(text=f"Filters ({n})" if n else "Filters")

    def _data_actions_height(self) -> int:
        """The height the actions want with a production row selected (the taller kind): the default divider
        leaves them that much, so they show without scrolling when the sidebar has the room."""
        self.data_split.update_idletasks()
        kinds = max(self.prod_actions.winfo_reqheight(), self.conv_actions.winfo_reqheight())  # date + note
        shown = self.data_actions_pane.content.winfo_reqheight() - self.data_actions.winfo_reqheight()
        return kinds + shown

    def _place_data_divider(self) -> None:
        """Put the divider when the sidebar changes height: the list keeps the height the divider was dragged
        to, else gets the space the actions leave, but at least DATA_LIST_FRACTION of it; the actions pane
        never gets less than its minimum (it scrolls)."""
        total = self.data_split.winfo_height()
        if total <= 1 or total == self._data_split_height:
            return
        self._data_split_height = total
        wanted = self.state.data_list_height or max(int(total * DATA_LIST_FRACTION),
                                                    total - self._data_actions_height() - 8)
        self.data_split.sash_place(0, 0, max(150, min(wanted, total - 60)))

    def _data_divider_moved(self) -> None:
        try:
            self.state.data_list_height = int(self.data_split.sash_coord(0)[1])
        except tk.TclError:
            return
        self._save_state()

    def _show_data_actions(self, kind: str) -> None:
        """The actions under the list: the convergence group's schemes, or the production comparison buttons."""
        if kind == self._data_actions:
            return
        conv = kind == "conv"
        for frame, show in ((self.conv_actions, conv), (self.prod_actions, not conv),
                            (self.conv_buttons, conv), (self.prod_buttons, not conv)):
            if show:
                frame.pack(fill=tk.X)
            else:
                frame.pack_forget()
        self._data_actions = kind
        self.data_actions_pane.refresh()

    def _on_data_select(self) -> None:
        tree = self.data_tree
        selection = tree.selection()
        focus = tree.focus()
        conv = [i for i in selection if i in self._group_by_row]
        prod = [i for i in selection if i in self._production_setups]
        if focus in self._group_by_row or (conv and not prod):
            kind = "conv"
        elif focus in self._production_setups or prod:
            kind = "prod"
        else:
            kind = self._data_actions or ("prod" if self.filter_kind.get() == "Production" else "conv")
        self._show_data_actions(kind)
        if kind == "prod":
            self._sync_production_date()

    def _on_data_double_click(self, event) -> None:
        row = self.data_tree.identify_row(event.y)
        if row in self._group_by_row:
            self.data_tree.selection_set(row)
            self.open_selected_group()
        elif row in self._production_setups:
            self.add_to_comparison()

    def _reload_production(self) -> None:
        """Read the registry's production packages (complete ones only: second-order data for rates and T1)."""
        try:
            every = production_packages(complete_only=False)
        except Exception:  # noqa: BLE001 -- an unreadable registry leaves the list empty
            LOGGER.exception("cannot list the production packages")
            every = []
        packages = [p for p in every if p.complete]
        hidden = len(every) - len(packages)
        self.production_hidden.configure(
            text=f"{hidden} packages hidden: no second-order data" if hidden else "")
        self._production_setups = production_setups(packages)

    def _refresh_production(self) -> None:
        self._reload_production()
        self._populate_data()

    def _production_matches(self, iid: str) -> bool:
        """The shared filters on a production setup: defect, cell, method (the same names as the registry's),
        and the search text; the displacement and Latest only are convergence-only."""
        def chosen(var: tk.StringVar) -> str | None:
            return None if var.get() in ("", "All") else var.get()

        defect, cell, method, _step = self._production_chosen(iid).setup
        if chosen(self.filter_defect) and str(defect) != chosen(self.filter_defect):
            return False
        if chosen(self.filter_cell) and str(cell) != chosen(self.filter_cell):
            return False
        if chosen(self.filter_method) and normalize_calc_method(str(method)) != normalize_calc_method(
                chosen(self.filter_method)):
            return False
        needle = self.data_search.get().strip().lower()
        dates = " ".join(p.date for p in self._production_setups[iid])
        return not needle or needle in f"{self._production_values(iid)} {dates}".lower()

    def _group_matches(self, group: Group) -> bool:
        needle = self.data_search.get().strip().lower()
        if not needle:
            return True
        text = " ".join([group.defect, str(group.cell), group.displacement]
                        + [f"{s.label} {' '.join(d.date for d in s.dates)}" for s in group.schemes])
        return needle in text.lower()

    def _populate_data(self) -> None:
        """Fill both groups of the list from the filters (the registry is read by refresh_registry)."""
        if not hasattr(self, "data_tree") or not hasattr(self, "catalog"):
            return
        tree = self.data_tree
        selected = set(tree.selection())
        kind = self.filter_kind.get()
        for root, wanted, position in ((_CONV_ROOT, kind != "Production", 0), (_PROD_ROOT, kind != "Convergence", 1)):
            tree.delete(*tree.get_children(root))
            if wanted:
                tree.move(root, "", position if kind == "All" else 0)
            else:
                tree.detach(root)
        self._group_by_row = {}
        if kind != "Production":
            for group in self._filtered_groups():
                if not self._group_matches(group):
                    continue
                self._group_by_row[group.key] = group
                latest = max((s.latest.date for s in group.schemes), default="")
                tree.insert(_CONV_ROOT, tk.END, iid=group.key, text=group.defect,
                            values=(group.cell, ", ".join(s.label for s in group.schemes), group.displacement,
                                    latest))
            tree.item(_CONV_ROOT, text=f"Convergence ({len(self._group_by_row)})")
        shown_production = 0
        if kind != "Convergence":
            for iid in self._production_setups:
                if not self._production_matches(iid):
                    continue
                values = self._production_values(iid)
                tree.insert(_PROD_ROOT, tk.END, iid=iid, text=values[0], values=values[1:])
                shown_production += 1
            tree.item(_PROD_ROOT, text=f"Production ({shown_production})")
        keep = [iid for iid in selected if tree.exists(iid) and iid not in (_CONV_ROOT, _PROD_ROOT)]
        if keep:
            tree.selection_set(keep)
        elif self._group_by_row:
            first = next(iter(self._group_by_row))
            tree.selection_set(first)
            tree.focus(first)
            tree.see(first)
        elif shown_production:
            first = tree.get_children(_PROD_ROOT)[0]
            tree.focus(first)
        self._on_data_select()

    def _production_chosen(self, iid: str) -> ProductionPackage:
        """The version of a setup row in use: the one chosen in the date dropdown, else the latest."""
        versions = self._production_setups[iid]
        chosen = self._production_choice.get(iid)
        return next((p for p in versions if p.key == chosen), versions[0])

    def _production_values(self, iid: str) -> tuple:
        versions = self._production_setups[iid]
        package = self._production_chosen(iid)
        defect, cell, method, step = package.setup
        date = version_labels(versions)[versions.index(package)]
        if len(versions) > 1:
            date += f"  [{len(versions)}]"
        if package.sublevel:  # an FD set's AO data (its m_s = S sublevel)
            method = f"{method} (FD)"
        method = f"{method}{package.functional_tag}"
        return (defect, cell or "", method, f"{step:g}" if package.step is not None else "", date)

    def _sync_production_date(self) -> None:
        """The date dropdown follows the selection: one setup selected lists its versions, newest first."""
        selection = [iid for iid in self.data_tree.selection() if iid in self._production_setups]
        if len(selection) != 1:
            self.production_date_box.configure(values=[], state="disabled")
            self.production_date.set("" if not selection else "(several setups selected)")
            return
        versions = self._production_setups[selection[0]]
        labels = version_labels(versions)
        self.production_date_box.configure(values=labels, state="readonly" if len(versions) > 1 else "disabled")
        self.production_date.set(labels[versions.index(self._production_chosen(selection[0]))])

    def _choose_production_date(self) -> None:
        selection = [iid for iid in self.data_tree.selection() if iid in self._production_setups]
        if len(selection) != 1:
            return
        iid = selection[0]
        versions = self._production_setups[iid]
        labels = version_labels(versions)
        if self.production_date.get() in labels:
            self._production_choice[iid] = versions[labels.index(self.production_date.get())].key
            values = self._production_values(iid)
            if self.data_tree.exists(iid):
                self.data_tree.item(iid, text=values[0], values=values[1:])

    def production_versions(self, package: ProductionPackage) -> list[ProductionPackage]:
        """Every registered version of a package's setup, newest first (just the package if unregistered)."""
        versions = self._production_setups.get(package.setup_key, [])
        return versions if any(p.key == package.key for p in versions) else [package]

    def production_package_at(self, path) -> ProductionPackage | None:
        """The registered production package of a path (any version of any setup), or None."""
        key = str(path)
        return next((p for versions in self._production_setups.values() for p in versions if p.key == key), None)

    def production_session(self, package: ProductionPackage) -> ProductionSession:
        """One session per package, shared by every comparison tab (its results and caches)."""
        if package.key not in self._sessions:
            self._sessions[package.key] = ProductionSession(package)
        return self._sessions[package.key]

    def _selected_production(self) -> list[ProductionPackage]:
        return [self._production_chosen(iid) for iid in self.data_tree.selection()
                if iid in self._production_setups]

    def new_comparison(self, packages: list[ProductionPackage] | None = None, state: dict | None = None,
                       *, select: bool = True) -> ComparisonTab:
        if state and state.get("key"):
            key, title = state["key"], state.get("title") or state["key"]
            try:
                self._comparison_count = max(self._comparison_count, int(str(key).rsplit(":", 1)[-1]))
            except ValueError:
                pass
        else:
            self._comparison_count += 1
            key, title = f"comparison:{self._comparison_count}", f"Comparison {self._comparison_count}"
        tab = ComparisonTab(self.notebook.body, self, key, title, state)
        self.tabs[key] = tab
        self._tab_by_tabid[str(tab)] = tab
        self.notebook.add(tab, text=title)
        self._update_empty_state()
        if packages:
            tab.add_packages(packages)
        if select:
            self.notebook.select(tab)
            self._sync_controls_to_tab(tab)
            tab.render_current()
            self._save_state()
        return tab

    def new_phonon_viewer(self, package: ProductionPackage | None = None, state: dict | None = None,
                          *, select: bool = True) -> PhononViewerTab | None:
        """A phonon viewer tab of a production package (or restored from ``state``)."""
        if state is None:
            if package is None:
                return None
            self._viewer_count += 1
            state = {"key": f"phonons:{self._viewer_count}", "title": f"Phonons: {package.label}",
                     "path": str(package.path)}
        else:
            try:
                self._viewer_count = max(self._viewer_count, int(str(state["key"]).rsplit(":", 1)[-1]))
            except ValueError:
                pass
        tab = PhononViewerTab(self.notebook.body, self, state["key"], state.get("title") or state["key"], state)
        self.tabs[tab.key] = tab
        self._tab_by_tabid[str(tab)] = tab
        self.notebook.add(tab, text=tab.title)
        self._update_empty_state()
        if select:
            self.notebook.select(tab)
            self._sync_controls_to_tab(tab)
            tab.render_current()
            self._save_state()
        return tab

    def new_thermal_tab(self, packages: list[ProductionPackage] | None = None, state: dict | None = None,
                        *, select: bool = True) -> ThermalTab | None:
        """A temperature tab of production packages, all in one tab (or restored from ``state``)."""
        if state is None:
            if not packages:
                return None
            self._thermal_count += 1
            names = ", ".join(p.label for p in packages) if len(packages) <= 3 else f"{len(packages)} packages"
            state = {"key": f"thermal:{self._thermal_count}", "title": f"Temperature: {names}",
                     "paths": [str(p.path) for p in packages]}
        else:
            try:
                self._thermal_count = max(self._thermal_count, int(str(state["key"]).rsplit(":", 1)[-1]))
            except ValueError:
                pass
        tab = ThermalTab(self.notebook.body, self, state["key"], state.get("title") or state["key"], state)
        self.tabs[tab.key] = tab
        self._tab_by_tabid[str(tab)] = tab
        self.notebook.add(tab, text=tab.title)
        self._update_empty_state()
        if select:
            self.notebook.select(tab)
            self._sync_controls_to_tab(tab)
            tab.render_current()
            self._save_state()
        return tab

    def thermal_from_selection(self) -> None:
        packages = self._selected_production()
        if not packages:
            messagebox.showinfo("No package", "Select a production package first.")
            return
        self.new_thermal_tab(packages)

    def phonon_viewer_from_selection(self) -> None:
        packages = self._selected_production()
        if not packages:
            messagebox.showinfo("No package", "Select a production package first.")
            return
        for package in packages:
            self.new_phonon_viewer(package)

    def new_comparison_from_selection(self) -> None:
        self.new_comparison(self._selected_production())

    def add_to_comparison(self) -> None:
        packages = self._selected_production()
        if not packages:
            messagebox.showinfo("No package", "Select one or more production packages first.")
            return
        target = self.active_tab if isinstance(self.active_tab, ComparisonTab) else next(
            (tab for tab in reversed(list(self.tabs.values())) if isinstance(tab, ComparisonTab)), None)
        if target is None:
            self.new_comparison(packages)
            return
        self._select_tab(target)
        target.add_packages(packages)
        self._save_state()

    @property
    def _pack_tab(self) -> PackTab | None:
        """The active tab when it is a convergence pack tab (the sidebar's View controls act on it)."""
        tab = self.active_tab
        return tab if isinstance(tab, PackTab) else None

    def _filter_row(self, parent, label: str, var: tk.StringVar, row: int) -> None:
        ttk.Label(parent, text=label, style="Card.TLabel").grid(row=row, column=0, sticky="w", padx=4, pady=2)
        combo = ttk.Combobox(parent, textvariable=var, state="readonly", width=16)
        combo.grid(row=row, column=1, sticky="ew", padx=4, pady=2)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._populate_data())
        filter_tips = {
            "Defect": "Filter registered defect groups by defect name.",
            "Cell": "Filter registered defect groups by supercell size.",
            "Method": "Filter by ZFS calculation method (AO, UO or full decont).",
            "Displacement": "Filter by the perturbation displacement convention.",
        }
        self._tip(combo, filter_tips.get(label, f"Filter by {label.lower()}."))
        setattr(self, f"_combo_{label.lower()}", combo)
        parent.columnconfigure(1, weight=1)

    def _build_view_tab(self) -> None:
        self.view_scroll = ScrollableFrame(self.view_tab, palette=self.palette)
        self.view_scroll.pack(fill=tk.BOTH, expand=True)
        content = self.view_scroll.content

        box = ttk.LabelFrame(content, text="Difference scheme")
        box.pack(fill=tk.X, padx=6, pady=4)
        forward = ttk.Checkbutton(box, text="Forward", variable=self.forward_var)
        forward.pack(anchor=tk.W, padx=6, pady=2)
        self._tip(forward, "Forward differences: (D(Q) − D0)/Q and (D(2Q) − 2D(Q) + D0)/Q². This is the production scheme.")
        self.central_check = ttk.Checkbutton(box, text="Central (−Q runs)", variable=self.central_var)
        self.central_check.pack(anchor=tk.W, padx=6, pady=2)
        self._tip(self.central_check, "Central differences from +Q and −Q runs. Needs −Q data; disabled when none is selected.")

        quality = ttk.LabelFrame(content, text="Summary quantity")
        quality.pack(fill=tk.X, padx=6, pady=4)
        self.display_combo = ttk.Combobox(
            quality, textvariable=self.display_var, values=("Norm", "Coupling channels"), state="readonly"
        )
        self.display_combo.pack(fill=tk.X, padx=6, pady=4)
        self._tip(self.display_combo, "Norm shows the usual norm summary. Coupling channels shows V_Δ0, V_Δ±1 and V_Δ±2 separately for every mode.")

        columns = ttk.LabelFrame(content, text="Schemes")
        columns.pack(fill=tk.X, padx=6, pady=4)
        self.columns_frame = ttk.Frame(columns, style="Card.TFrame")
        self.columns_frame.pack(fill=tk.X, padx=4, pady=4)
        ttk.Label(columns, text="Active column (Mode detail)", style="Card.TLabel").pack(
            anchor=tk.W, padx=6, pady=(4, 0)
        )
        self._column_combo = ttk.Combobox(columns, textvariable=self.active_column_var, state="readonly")
        self._column_combo.pack(fill=tk.X, padx=6, pady=4)
        self._tip(self._column_combo, "Choose which scheme column Mode detail and the Details report use.")

        self._build_modes_section(content)

        self.advanced_toggle = ttk.Button(
            content, text="Advanced settings  >", command=self._toggle_advanced
        )
        self.advanced_toggle.pack(fill=tk.X, padx=6, pady=(12, 4))
        self._tip(self.advanced_toggle, "Open the analysis parameters, Mode-detail flags and phonon-spectrum choice.")
        self.advanced_frame = ttk.Frame(content, style="Card.TFrame")
        self._build_advanced_section(self.advanced_frame)
        self._advanced_visible = False

    def _toggle_advanced(self) -> None:
        if self._advanced_visible:
            self.advanced_frame.pack_forget()
            self.advanced_toggle.configure(text="Advanced settings  >")
        else:
            self.advanced_frame.pack(fill=tk.X, pady=(0, 6))
            self.advanced_toggle.configure(text="Advanced settings  v")
        self._advanced_visible = not self._advanced_visible
        self.view_scroll.refresh()

    def _checkbox_image(self, checked: bool) -> tk.PhotoImage:
        """A small flat checkbox that does not depend on the UI font's glyph coverage."""
        image = tk.PhotoImage(master=self.root, width=16, height=16)
        fill = "#e8f1fb" if checked else "#ffffff"
        border = "#005fb8" if checked else "#8a94a6"
        image.put(fill, to=(0, 0, 16, 16))
        for x in range(2, 14):
            image.put(border, to=(x, 2))
            image.put(border, to=(x, 13))
        for y in range(2, 14):
            image.put(border, to=(2, y))
            image.put(border, to=(13, y))
        if checked:
            for x, y in ((4, 8), (5, 9), (6, 10), (7, 9), (8, 8), (9, 7), (10, 6), (11, 5)):
                image.put("#005fb8", to=(x, y))
        return image

    def _build_modes_section(self, parent) -> None:
        section = ttk.LabelFrame(parent, text="Modes")
        section.pack(fill=tk.X, padx=6, pady=(12, 4))
        filter_box = ttk.Frame(section, style="Card.TFrame")
        filter_box.pack(fill=tk.X, padx=4, pady=(2, 6))
        ttk.Label(filter_box, text="Filter", style="CardMuted.TLabel").pack(side=tk.LEFT)
        mode_filter = ttk.Entry(filter_box, textvariable=self.mode_filter)
        mode_filter.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self._tip(mode_filter, "Filter the mode list by mode number, symmetry or frequency.")
        self._mode_icons = (self._checkbox_image(False), self._checkbox_image(True))
        self.mode_tree = ttk.Treeview(
            section, columns=("mode", "sym", "freq"), show=("tree", "headings"), height=10,
            selectmode="browse",
        )
        self.mode_tree.heading("#0", text="Show")
        self.mode_tree.column("#0", width=110, anchor=tk.W)
        self.mode_tree.tag_configure("group", font=(self.family, 9, "bold"))
        self._mode_groups_open: set[str] = set()  # symmetry groups of the mode list left open
        self.mode_tree.bind("<<TreeviewOpen>>", lambda _e: self.root.after_idle(self._mode_groups_changed))
        self.mode_tree.bind("<<TreeviewClose>>", lambda _e: self.root.after_idle(self._mode_groups_changed))
        for key, title, width in (("mode", "Mode", 55), ("sym", "Sym", 45), ("freq", "freq/meV", 75)):
            self.mode_tree.heading(key, text=title)
            self.mode_tree.column(key, width=width, anchor=tk.W)
        self.mode_tree.pack(fill=tk.X, padx=4, pady=4)
        self._tip(self.mode_tree, "Modes grouped by symmetry. Click a mode's checkbox to include it in Summary, a "
                                  "group's checkbox for all of its (filtered) modes, a group's name to open or close "
                                  "it; click another cell of a mode to open it in Mode detail.")
        self.mode_tree.bind("<ButtonRelease-1>", self._on_mode_click)
        buttons = ttk.Frame(section, style="Card.TFrame")
        buttons.pack(fill=tk.X, padx=4, pady=(0, 4))
        all_button = ttk.Button(buttons, text="All", command=lambda: self._mode_bulk(True))
        all_button.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self._tip(all_button, "Include every mode currently shown by the filter in Summary.")
        none_button = ttk.Button(buttons, text="None", command=lambda: self._mode_bulk(False))
        none_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=4)
        self._tip(none_button, "Exclude every mode currently shown by the filter from Summary.")
        invert_button = ttk.Button(buttons, text="Invert", command=self._mode_invert)
        invert_button.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self._tip(invert_button, "Reverse the Summary visibility of the filtered modes.")
        ttk.Label(
            section, text="Click a row for Mode detail; click Show to toggle Summary visibility.",
            wraplength=300, style="CardMuted.TLabel",
        ).pack(anchor=tk.W, padx=6, pady=(0, 6))

    def _build_advanced_section(self, parent) -> None:
        box = ttk.LabelFrame(parent, text="Analysis parameters")
        box.pack(fill=tk.X, padx=6, pady=4)
        rows = [
            ("Noise σ / MHz", self.noise_var, "auto"),
            ("SNR target", self.target_var, None),
            ("Truncation tol.", self.tol_var, None),
            ("Weak fraction", self.weak_var, None),
        ]
        tips = {
            "Noise σ / MHz": "Tensor-element noise used for the finite-difference error bars and safe windows.",
            "SNR target": "Required signal-to-noise ratio at the lower end of the safe |Q| window.",
            "Truncation tol.": "Largest allowed relative truncation error at the upper end of the safe |Q| window.",
            "Weak fraction": "Channels or modes below this fraction of the strongest coefficient do not narrow the common safe |Q|.",
        }
        for row, (label, var, tag) in enumerate(rows):
            ttk.Label(box, text=label, style="Card.TLabel").grid(row=row, column=0, sticky="w", padx=4, pady=2)
            entry = ttk.Entry(box, textvariable=var, width=10)
            entry.grid(row=row, column=1, sticky="ew", padx=4, pady=2)
            self._tip(entry, tips[label])
            if tag == "auto":
                auto = ttk.Checkbutton(box, text="auto", variable=self.noise_auto)
                auto.grid(row=row, column=2, sticky="w", padx=4, pady=2)
                self._tip(auto, "Estimate σ from the pooled convergence residuals; untick to enter a fixed value.")
                self.noise_entry = entry
        box.columnconfigure(1, weight=1)
        flags = ttk.LabelFrame(parent, text="Mode detail")
        flags.pack(fill=tk.X, padx=6, pady=4)
        drop = ttk.Checkbutton(flags, text="Drop Q=0 anchor from fits", variable=self.drop_anchor_var)
        drop.pack(anchor=tk.W, padx=6, pady=2)
        self._tip(drop, "Leave the Q=0 point out of the Mode-detail fits; the fitted curves still extrapolate to Q=0.")
        deviation = ttk.Checkbutton(flags, text="Plot D(Q) − D(0)", variable=self.deviation_var)
        deviation.pack(anchor=tk.W, padx=6, pady=2)
        self._tip(deviation, "Plot the change from the relaxed tensor so the response fills the y-range.")
        quad = ttk.Checkbutton(flags, text="Quadratic fit", variable=self.quad_var)
        quad.pack(anchor=tk.W, padx=6, pady=2)
        self._tip(quad, "Add the second-order fit values and central d²D/dQ² estimates to Details.")
        phonon = ttk.LabelFrame(parent, text="Phonon symmetry")
        phonon.pack(fill=tk.X, padx=0, pady=(8, 0))
        ttk.Label(
            phonon, text="Full spectrum for labels and frequencies", style="CardMuted.TLabel",
        ).pack(anchor=tk.W, padx=4)
        phonon_combo = ttk.Combobox(
            phonon, textvariable=self.phonon_var, state="readonly",
            values=("Auto", "Aligned full", "Unaligned full"),
        )
        phonon_combo.pack(fill=tk.X, padx=4, pady=(4, 4))
        self._tip(phonon_combo, "Choose the full phonon spectrum used for symmetry labels and frequencies. Auto follows the pack's aligned tag and packaged phonon files.")
        apply_button = ttk.Button(
            parent, text="Apply", command=self.apply_advanced, style="Accent.TButton"
        )
        apply_button.pack(fill=tk.X, pady=(10, 6))
        self._tip(apply_button, "Apply the advanced settings and the selected phonon spectrum.")
        ttk.Label(
            parent, text="Defaults match `spinlabs plot convergence`.",
            wraplength=320, style="CardMuted.TLabel",
        ).pack(anchor=tk.W, padx=6, pady=(0, 6))
        self._update_noise_sensitivity()

    def _build_report(self) -> None:
        self.report_notebook = ttk.Notebook(self.report_frame)
        self.report_notebook.pack(fill=tk.BOTH, expand=True)
        table_tab = ttk.Frame(self.report_notebook, style="Card.TFrame", padding=(8, 8))
        details_tab = ttk.Frame(self.report_notebook, style="Card.TFrame", padding=(8, 8))
        self.report_notebook.add(table_tab, text="Table")
        self.report_notebook.add(details_tab, text="Details")
        self.report_tree = ttk.Treeview(table_tab, show="headings", height=5)
        self.report_tree.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        yscroll = ttk.Scrollbar(table_tab, orient=tk.VERTICAL, command=self.report_tree.yview)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        xscroll = ttk.Scrollbar(table_tab, orient=tk.HORIZONTAL, command=self.report_tree.xview)
        xscroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.report_tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.details_text = tk.Text(
            details_tab, wrap="word", height=8, background="#ffffff", foreground=self.palette.text,
            relief=tk.FLAT, borderwidth=0, highlightthickness=0, padx=10, pady=8,
            insertbackground=self.palette.text, font=("DejaVu Sans Mono", 9),
        )
        self.details_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        dscroll = ttk.Scrollbar(details_tab, orient=tk.VERTICAL, command=self.details_text.yview)
        dscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.details_text.configure(yscrollcommand=dscroll.set, state=tk.DISABLED)
        if not self.report_visible.get():
            self.paned.forget(self.report_frame)

    # -- registry ----------------------------------------------------------

    def _set_choices(self, combo: ttk.Combobox, values: list[str], var: tk.StringVar) -> None:
        current = var.get()
        combo["values"] = ["All", *values]
        if current not in combo["values"]:
            var.set("All")

    def refresh_registry(self, *, initial: bool = False) -> None:
        selected = self.selected_group_key()
        self.catalog = Catalog()
        self._set_choices(self._combo_defect, self.catalog.defects(), self.filter_defect)
        self._set_choices(self._combo_cell, self.catalog.cells(), self.filter_cell)
        self._set_choices(self._combo_method, self.catalog.methods(), self.filter_method)
        self._set_choices(self._combo_displacement, self.catalog.displacements(), self.filter_displacement)
        self._reload_production()
        self._populate_data()
        if selected and selected in self._group_by_row:
            self.data_tree.selection_set(selected)
            self.data_tree.see(selected)
        if initial:
            self._sync_filters_from_state()

    def _filtered_groups(self) -> list[Group]:
        def value(var: tk.StringVar) -> str | None:
            return None if var.get() in ("", "All") else var.get()

        return self.catalog.groups(
            defect=value(self.filter_defect), cell=value(self.filter_cell), method=value(self.filter_method),
            displacement=value(self.filter_displacement), latest_only=self.latest_only.get(),
        )

    def _sync_filters_from_state(self) -> None:
        filters = self.state.filters or {}
        for var, key in (
            (self.filter_defect, "defect"), (self.filter_cell, "cell"),
            (self.filter_method, "method"), (self.filter_displacement, "displacement"),
        ):
            value = filters.get(key)
            if value and value in getattr(self, f"_combo_{key}")["values"]:
                var.set(value)
        if "latest_only" in filters:
            self.latest_only.set(bool(filters["latest_only"]))
        if filters.get("kind") in DATA_KINDS:
            self.filter_kind.set(filters["kind"])
        self.refresh_registry()

    def selected_group_key(self) -> str | None:
        selection = self.data_tree.selection() if hasattr(self, "data_tree") else ()
        conv = [iid for iid in selection if iid in getattr(self, "_group_by_row", {})]
        return conv[0] if conv else None

    def _selected_group(self) -> Group | None:
        key = self.selected_group_key()
        return self._group_by_row.get(key) if key else None

    def open_selected_group(self) -> None:
        group = self._selected_group()
        if group is None:
            messagebox.showinfo("No group", "Select a defect group first.")
            return
        existing = self.tabs.get(group.key)
        if existing is not None:
            self._select_tab(existing)
            return
        self.open_group(group)  # every scheme at its newest date; the View tab's Schemes box changes them

    def open_group(self, group: Group, columns_spec: list[tuple[str, str]] | None = None) -> None:
        # The checked schemes define the opening columns; the tab then knows every date.
        if columns_spec is None:
            columns_spec = [(scheme.id, scheme.latest.date) for scheme in group.schemes]
        if group.source_path is None:
            full = self.catalog.group(group.key, latest_only=False)
            if full is not None:
                group = full
        existing = self.tabs.get(group.key)
        if existing is not None:
            if columns_spec:
                try:
                    existing.set_columns(columns_spec)
                except Exception as exc:
                    LOGGER.exception("cannot update tab %s", group.title)
                    messagebox.showerror("Cannot open pack", f"{group.title}\n\n{exc}")
                    return
            self._select_tab(existing)
            return
        try:
            tab = PackTab(self.notebook.body, self, group, columns_spec)
        except Exception as exc:
            LOGGER.exception("cannot open tab %s", group.title)
            messagebox.showerror("Cannot open pack", f"{group.title}\n\n{exc}")
            return
        self.tabs[group.key] = tab
        self._tab_by_tabid[str(tab)] = tab
        self.notebook.add(tab, text=group.title)
        self._update_empty_state()
        self.notebook.select(tab)
        self._sync_controls_to_tab(tab)
        self._save_state()

    def _select_tab(self, tab: PackTab) -> None:
        self.notebook.select(tab)
        self._sync_controls_to_tab(tab)
        tab.render_current()

    def _on_tab_changed(self, _event=None) -> None:
        if self._restoring:
            return
        tab = self.active_tab
        if tab is not None:
            self._sync_controls_to_tab(tab)
            tab.render_current()
        self._save_state()

    @property
    def active_tab(self) -> PackTab | None:
        if not self.notebook.tabs():
            return None
        current = self.notebook.select()
        return self._tab_by_tabid.get(str(current)) if current else None

    def _update_empty_state(self) -> None:
        if self.notebook.tabs():
            self.welcome.pack_forget()
            self.notebook.pack(fill=tk.BOTH, expand=True)
        else:
            self.notebook.pack_forget()
            self.welcome.pack(fill=tk.BOTH, expand=True)

    def close_tab(self, tab: PackTab | None = None) -> None:
        tab = tab or self.active_tab
        if tab is None:
            return
        self.notebook.forget(tab)
        self.tabs.pop(tab.key, None)
        self._tab_by_tabid.pop(str(tab), None)
        tab.destroy()
        self._update_empty_state()
        self._save_state()
        if self.active_tab is not None:
            self._sync_controls_to_tab(self.active_tab)
            self.active_tab.render_current()
        else:
            self._show_view_panel(None)
            self.set_report(ReportData([], [], "No pack open."))
            self.set_status("No pack open")

    def close_other_tabs(self) -> None:
        active = self.active_tab
        for tab in list(self.tabs.values()):
            if tab is active:
                continue
            self.notebook.forget(tab)
            self.tabs.pop(tab.key, None)
            self._tab_by_tabid.pop(str(tab), None)
            tab.destroy()
        self._update_empty_state()
        self._save_state()

    def close_all_tabs(self) -> None:
        for tab in list(self.tabs.values()):
            self.notebook.forget(tab)
            tab.destroy()
        self.tabs.clear()
        self._tab_by_tabid.clear()
        self._update_empty_state()
        self.set_report(ReportData([], [], "No pack open."))
        self._save_state()

    # -- open paths --------------------------------------------------------

    def open_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Open convergence npz", filetypes=[("Convergence npz", "*.npz"), ("All files", "*.*")],
            initialdir=self.state.last_directory or str(Path.cwd()),
        )
        if paths:
            self.state.last_directory = str(Path(paths[0]).parent)
            self.open_paths([Path(p) for p in paths])

    def open_folder(self) -> None:
        path = filedialog.askdirectory(
            title="Open full-decontamination convergence folder",
            initialdir=self.state.last_directory or str(Path.cwd()),
        )
        if path:
            self.state.last_directory = str(Path(path).parent)
            self.open_paths([Path(path)])

    def _spec_for_path(self, path: Path) -> tuple[Group, list[tuple[str, str]]] | None:
        group = self.catalog.group_for_path(path)
        if group is None:
            group = self.catalog.synthetic_group(path)
            return group, [(group.schemes[0].id, group.schemes[0].latest.date)]
        for scheme in group.schemes:
            for item in scheme.dates:
                if item.path == path:
                    return group, [(scheme.id, item.date)]
        # A folder or a path that only matches the scheme's folder.
        for scheme in group.schemes:
            if scheme.folder == path:
                return group, [(scheme.id, scheme.latest.date)]
        return group, [(scheme.id, scheme.latest.date) for scheme in group.schemes]

    def open_paths(self, paths: list[Path]) -> None:
        """Open one tab per group; several files of one group become its columns."""
        by_group: dict[str, tuple[Group, list[tuple[str, str]]]] = {}
        for path in paths:
            found = self._spec_for_path(path)
            if found is None:
                continue
            group, spec = found
            if group.key in by_group:
                _existing_group, existing_spec = by_group[group.key]
                merged = dict(existing_spec)
                merged.update(spec)  # one column per scheme; the last file wins
                by_group[group.key] = (group, list(merged.items()))
            else:
                by_group[group.key] = (group, spec)
        for group, spec in by_group.values():
            try:
                self.open_group(group, spec)
            except Exception as exc:
                LOGGER.exception("cannot open %s", group.title)
                messagebox.showerror("Cannot open pack", f"{group.title}\n\n{exc}")

    # -- controls ----------------------------------------------------------

    def set_experiment_dir(self, path: str | Path | None) -> None:
        """The experimental-data folder of every comparison (None: found next to the packages); remembered."""
        chosen = str(resolve_path(path)) if path else None
        if chosen == self.state.experiment_dir:
            return
        self.state.experiment_dir = chosen
        for tab in self.tabs.values():
            if isinstance(tab, ComparisonTab):
                tab.reload_experiment()
        self._save_state()

    def _show_view_panel(self, tab: PackTab | ComparisonTab | None) -> None:
        """The View sidebar tab follows the open tab: a comparison's entries, view options and production
        settings (ComparisonTab.controls) while it is open, else the convergence view controls."""
        panel = tab.controls if isinstance(tab, (ComparisonTab, PhononViewerTab, ThermalTab)) else self.view_scroll
        for child in self.view_tab.winfo_children():
            if child is not panel and child.winfo_manager():
                child.pack_forget()
        if not panel.winfo_manager():
            panel.pack(fill=tk.BOTH, expand=True)

    def _sync_controls_to_tab(self, tab: PackTab | ComparisonTab) -> None:
        self._show_view_panel(tab)
        if isinstance(tab, (ComparisonTab, PhononViewerTab, ThermalTab)):  # its controls: its own View panel
            self.mode_tree.delete(*self.mode_tree.get_children())
            self._column_combo["values"] = []
            for child in self.columns_frame.winfo_children():
                child.destroy()
            return
        self._syncing = True
        try:
            self.forward_var.set(tab.forward)
            has_minus = any(col.session.availability().has_minus for col in tab.columns)
            if not has_minus:
                tab.central = False
            self.central_var.set(tab.central)
            self.central_check.configure(
                state=tk.NORMAL if has_minus else tk.DISABLED,
                text="Central (−Q runs)" if has_minus else "Central (no −Q runs in this pack)",
            )
            self.display_var.set("Coupling channels" if tab.display == "channels" else "Norm")
            self.phonon_var.set({
                "aligned": "Aligned full", "unaligned": "Unaligned full",
            }.get(tab.phonon_preference, "Auto"))
            self.noise_auto.set(tab.noise is None)
            self.noise_var.set("" if tab.noise is None else f"{tab.noise:g}")
            self.target_var.set(f"{tab.target:g}")
            self.tol_var.set(f"{tab.tol:g}")
            self.weak_var.set(f"{tab.weak_fraction:g}")
            self.drop_anchor_var.set(tab.drop_anchor)
            self.deviation_var.set(tab.deviation)
            self.quad_var.set(tab.quad)
            labels = [col.label for col in tab.columns]
            self._column_combo["values"] = labels
            self.active_column_var.set(labels[tab.active_column] if labels else "")
            tab.sync_column_combo()
            self._rebuild_column_dates(tab)
            self._populate_mode_tree()
            self._update_noise_sensitivity()
        finally:
            self._syncing = False

    def _rebuild_column_dates(self, tab: PackTab) -> None:
        """The Schemes box: every scheme of the tab's defect group, checked when it is a Summary column, with
        the date (registered file) it uses; a change updates the tab at once."""
        for child in self.columns_frame.winfo_children():
            child.destroy()
        open_columns = {c.scheme.id: c.date for c in tab.columns}
        choices: dict[str, tuple[tk.BooleanVar, tk.StringVar]] = {}
        for row, scheme in enumerate(tab.group.schemes):
            check = tk.BooleanVar(value=scheme.id in open_columns)
            date = tk.StringVar(value=open_columns.get(scheme.id, scheme.latest.date))
            label = scheme.label + ("  ⚠ no Q=0" if scheme.has_q0 is False else "")
            box = ttk.Checkbutton(self.columns_frame, text=label, variable=check,
                                  command=lambda: self._schemes_changed(tab, choices))
            box.grid(row=row, column=0, sticky="w", padx=2, pady=1)
            self._tip(box, "Show this convergence scheme as a Summary column of the tab.")
            combo = ttk.Combobox(self.columns_frame, textvariable=date, state="readonly", width=12,
                                 values=[item.date for item in scheme.dates])
            combo.grid(row=row, column=1, sticky="ew", padx=2, pady=1)
            self._tip(combo, "Which registered file (date) of this scheme the column uses.")
            combo.bind("<<ComboboxSelected>>", lambda _e: self._schemes_changed(tab, choices))
            choices[scheme.id] = (check, date)
        self.columns_frame.columnconfigure(1, weight=1)

    def _schemes_changed(self, tab: PackTab, choices: dict[str, tuple[tk.BooleanVar, tk.StringVar]]) -> None:
        """Apply the Schemes box to its tab: the checked schemes at their chosen dates, in the box's order."""
        spec = [(scheme_id, date.get()) for scheme_id, (check, date) in choices.items() if check.get()]
        if not spec:
            messagebox.showinfo("No schemes", "A tab shows at least one scheme.")
            self._rebuild_column_dates(tab)  # back to the tab's columns
            return
        if spec == [(c.scheme.id, c.date) for c in tab.columns]:
            return
        try:
            tab.set_columns(spec)
        except Exception as exc:  # noqa: BLE001 -- an unreadable pack is reported, the tab stays as it was
            LOGGER.exception("cannot update tab %s", tab.group.title)
            messagebox.showerror("Cannot open pack", f"{tab.group.title}\n\n{exc}")
            self._rebuild_column_dates(tab)
            return
        self._sync_controls_to_tab(tab)
        tab.render_current()
        self._save_state()

    def _on_view_control(self, *_args) -> None:
        if self._syncing:
            return
        tab = self._pack_tab
        if tab is None:
            return
        tab.forward = bool(self.forward_var.get())
        tab.central = bool(self.central_var.get())
        tab.display = "channels" if self.display_var.get() == "Coupling channels" else "norm"
        labels = [col.label for col in tab.columns]
        if self.active_column_var.get() in labels:
            tab.active_column = labels.index(self.active_column_var.get())
        tab.render_current()

    def _on_mode_click(self, event) -> None:
        tab = self._pack_tab
        if tab is None:
            return
        tree = self.mode_tree
        row = tree.identify_row(event.y)
        if not row:
            return
        column = tree.identify_column(event.x)
        if row.startswith(_MODE_GROUP):
            element = tree.identify_element(event.x, event.y)
            if "indicator" in element:
                return  # the tree itself opens or closes the group
            if column == "#0" and "image" in element:  # all of the group's (filtered) modes on, or all off
                modes = {int(iid) for iid in tree.get_children(row)}
                tab.set_visible(modes, not modes <= tab.visible_modes)
                self._populate_mode_tree()
            else:
                tree.item(row, open=not tree.item(row, "open"))
                self._mode_groups_changed()
            return
        mode = int(row)
        if column == "#0":
            visible = mode in tab.visible_modes
            tab.set_visible({mode}, not visible)
            self._populate_mode_tree()
        else:
            tab.active_mode = mode
            if tree.selection():
                tree.selection_set(row)
            tab.nested.select(1)  # selecting a mode opens its Mode-detail view
            tab.render_current()

    def _mode_groups_changed(self) -> None:
        self._mode_groups_open = {g[len(_MODE_GROUP):] for g in self.mode_tree.get_children()
                                  if self.mode_tree.item(g, "open")}

    def _populate_mode_tree(self) -> None:
        """The modes grouped by symmetry: a group row (its checkbox: all of its modes in Summary; "n/N on") and a
        row per mode. Groups stay open or closed as left; the filter text and the active mode open theirs."""
        tab = self._pack_tab
        tree = self.mode_tree
        tree.delete(*tree.get_children())
        if tab is None:
            return
        needle = self.mode_filter.get().strip().lower()
        groups: dict[str, list[int]] = {}
        for mode in sorted(tab.mode_entries):
            entry = tab.mode_entries[mode]
            text = f"{mode} {entry.symmetry or ''} {entry.frequency if entry.frequency is not None else ''}"
            if needle and needle not in text.lower():
                continue
            groups.setdefault(entry.symmetry or "unlabelled", []).append(mode)
        active = tab.active_mode
        for name in sorted(groups, key=lambda g: (g == "unlabelled", g)):
            modes = groups[name]
            on = sum(m in tab.visible_modes for m in modes)
            opened = name in self._mode_groups_open or bool(needle) or active in modes
            group = tree.insert("", tk.END, iid=_MODE_GROUP + name, text=f"{name}  ({on}/{len(modes)} on)",
                                image=self._mode_icons[1 if on == len(modes) else 0], open=opened, tags=("group",))
            for mode in modes:
                entry = tab.mode_entries[mode]
                tree.insert(group, tk.END, iid=str(mode), text="",
                            image=self._mode_icons[1 if mode in tab.visible_modes else 0],
                            values=(str(mode), entry.symmetry or "", _fmt(entry.frequency, 3)))
        if active is not None and tree.exists(str(active)):
            tree.selection_set(str(active))
            tree.see(str(active))

    def _visible_in_tree(self) -> set[int]:
        """The modes the filter keeps, in open and closed groups alike."""
        return {int(iid) for group in self.mode_tree.get_children() for iid in self.mode_tree.get_children(group)}

    def _mode_bulk(self, visible: bool) -> None:
        tab = self._pack_tab
        if tab is None:
            return
        tab.set_visible(self._visible_in_tree(), visible)
        self._populate_mode_tree()

    def _mode_invert(self) -> None:
        tab = self._pack_tab
        if tab is None:
            return
        tab.invert_visible(self._visible_in_tree())
        self._populate_mode_tree()

    def _update_noise_sensitivity(self) -> None:
        if hasattr(self, "noise_entry"):
            self.noise_entry.configure(state=tk.DISABLED if self.noise_auto.get() else tk.NORMAL)

    def apply_advanced(self) -> None:
        tab = self._pack_tab
        if tab is None:
            return
        try:
            target = float(self.target_var.get())
            tol = float(self.tol_var.get())
            weak = float(self.weak_var.get())
            noise = None if self.noise_auto.get() else float(self.noise_var.get())
        except ValueError:
            messagebox.showerror("Invalid value", "SNR target, tolerance, weak fraction and noise must be numbers.")
            return
        if target <= 0 or tol <= 0 or weak < 0:
            messagebox.showerror("Invalid value", "SNR target and tolerance must be positive; weak fraction ≥ 0.")
            return
        tab.target, tab.tol, tab.weak_fraction, tab.noise = target, tol, weak, noise
        tab.drop_anchor = bool(self.drop_anchor_var.get())
        tab.deviation = bool(self.deviation_var.get())
        tab.quad = bool(self.quad_var.get())
        phonon = {
            "Aligned full": "aligned", "Unaligned full": "unaligned",
        }.get(self.phonon_var.get(), "auto")
        tab.set_phonon_preference(phonon)
        tab.render_current()

    def _select_view(self, index: int) -> None:
        tab = self._pack_tab
        if tab is not None:
            tab.nested.select(index)

    # -- report and status -------------------------------------------------

    def set_report(self, data: ReportData) -> None:
        self.report_tree.delete(*self.report_tree.get_children())
        if data.columns:
            self.report_tree["columns"] = [key for key, _h, _w in data.columns]
            for key, heading, width in data.columns:
                self.report_tree.heading(key, text=heading)
                self.report_tree.column(key, width=width, anchor=tk.W)
        for row in data.rows:
            self.report_tree.insert("", tk.END, values=data.row_values(row))
        self.details_text.configure(state=tk.NORMAL)
        self.details_text.delete("1.0", tk.END)
        self.details_text.insert(tk.END, data.details)
        self.details_text.configure(state=tk.DISABLED)

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def set_busy(self, busy: bool) -> None:
        """Show a wait cursor while a new figure is being laid out."""
        try:
            self.root.configure(cursor="watch" if busy else "")
            if busy:
                self.root.update_idletasks()
        except tk.TclError:
            pass

    def _toggle_report(self) -> None:
        if self.report_visible.get():
            try:
                self.paned.add(self.report_frame, height=_REPORT_HEIGHT, stretch="never")
            except tk.TclError:
                pass
        else:
            try:
                self.paned.forget(self.report_frame)
            except tk.TclError:
                pass

    # -- save/export -------------------------------------------------------

    def _default_output(self, tab: PackTab | ComparisonTab, suffix: str) -> Path:
        folder = ("comparison" if isinstance(tab, ComparisonTab) else "phonons" if isinstance(tab, PhononViewerTab)
                  else "thermal" if isinstance(tab, ThermalTab) else "convergence")
        return Path("figures") / folder / f"{tab.save_stem()}{suffix}"

    def _fill_save_menu(self, menu: tk.Menu) -> None:
        for fmt, label in (("png", "PNG"), ("svg", "SVG"), ("pdf", "PDF")):
            menu.add_command(label=f"{label}…", command=lambda f=fmt: self.save_figure(f))
        menu.add_separator()
        menu.add_checkbutton(label="Paper style", variable=self.paper_figures, command=self._save_state)

    def save_figure(self, fmt: str = "png") -> None:
        """Write the figure rebuilt for a file (not the stretched on-screen one) in the chosen format: in the
        paper style (spinlabs.figure_style) unless Paper style is off, then the CLI's."""
        tab = self.active_tab
        if tab is None:
            return
        fmt = fmt.lower() if fmt.lower() in ("png", "svg", "pdf") else "png"
        if isinstance(tab, PhononViewerTab):
            self._save_viewer_image(tab)
            return
        paper = bool(self.paper_figures.get())
        figure = tab.canonical_figure(paper=paper)
        default = self._default_output(tab, f".{fmt}")
        default.parent.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title=f"Save figure ({fmt.upper()})", initialdir=str(default.parent), initialfile=default.name,
            defaultextension=f".{fmt}",
            filetypes=[("PNG", "*.png"), ("SVG", "*.svg"), ("PDF", "*.pdf"), ("All files", "*.*")],
        )
        if not path:
            plt.close(figure)
            return
        path = Path(path)
        if path.suffix.lower() not in (".png", ".svg", ".pdf"):
            path = path.with_suffix(f".{fmt}")
        try:
            figure.savefig(path, dpi=300, **({"bbox_inches": "tight"} if paper else {}))
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        finally:
            plt.close(figure)
        self.set_status(f"Saved figure: {path}")

    def _save_viewer_image(self, tab: PhononViewerTab) -> None:
        """The phonon viewer's 3D view as a PNG (twice the window's resolution, smoothed)."""
        default = self._default_output(tab, ".png")
        default.parent.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Save image (PNG)", initialdir=str(default.parent), initialfile=default.name,
            defaultextension=".png", filetypes=[("PNG", "*.png"), ("All files", "*.*")],
        )
        if not path:
            return
        path = Path(path).with_suffix(".png")
        try:
            tab.save_image(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Save failed", str(exc))
            return
        self.set_status(f"Saved image: {path}")

    def export_csv(self) -> None:
        tab = self.active_tab
        if tab is None:
            return
        data = tab.report()
        if not data.rows:
            messagebox.showinfo("No table", "The current view has no rows to export.")
            return
        default = self._default_output(tab, ".csv")
        default.parent.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Export table", initialdir=str(default.parent), initialfile=default.name,
            defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        with Path(path).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=data.headings)
            writer.writeheader()
            for row in data.rows:
                writer.writerow({heading: row.get(key, "") for key, heading, _w in data.columns})
        self.set_status(f"Saved table: {path}")

    def about(self) -> None:
        from spinlabs import registry  # the database ensure_db opens

        messagebox.showinfo(
            "About",
            "spinlabs convergence viewer\n\n"
            "Norm and V_{Δn} coupling-channel convergence plots.\n"
            f"Registry data: {registry.REGISTRY_PATH}",
        )

    # -- persistence -------------------------------------------------------

    def _save_state(self) -> None:
        if self._restoring:
            return
        try:
            if not self.root.winfo_exists():
                return
            geometry = self.root.geometry()
        except tk.TclError:
            return
        if self.root.winfo_width() <= 1:
            geometry = self.state.geometry
        tabs = [tab.state() for tab in self.tabs.values() if isinstance(tab, PackTab)]
        comparisons = [tab.state() for tab in self.tabs.values() if isinstance(tab, ComparisonTab)]
        viewers = [tab.state() for tab in self.tabs.values() if isinstance(tab, PhononViewerTab)]
        thermal = [tab.state() for tab in self.tabs.values() if isinstance(tab, ThermalTab)]
        self.state = GuiState(
            geometry=geometry,
            filters={
                "defect": self.filter_defect.get(), "cell": self.filter_cell.get(),
                "method": self.filter_method.get(), "displacement": self.filter_displacement.get(),
                "latest_only": self.latest_only.get(), "kind": self.filter_kind.get(),
            },
            report_visible=self.report_visible.get(),
            active_tab=self.active_tab.key if self.active_tab is not None else None,
            tabs=tabs,
            last_directory=self.state.last_directory,
            comparisons=comparisons,
            experiment_dir=self.state.experiment_dir,
            paper_figures=bool(self.paper_figures.get()),
            phonon_viewers=viewers,
            thermal_tabs=thermal,
            data_list_height=self.state.data_list_height,
        )
        try:
            save_state(self.state)
        except OSError as exc:
            LOGGER.warning("cannot save GUI state: %s", exc)

    def _restore_or_open(self, paths: list[Path] | None) -> None:
        if paths:
            self.open_paths(paths)
            return
        self._restoring = True
        try:
            self._restore_tabs()
        finally:
            self._restoring = False
        self._save_state()

    def _restore_tabs(self) -> None:
        restored = False
        seen: set[str] = set()
        for saved in self.state.tabs:
            if saved.group_key in seen:
                continue
            seen.add(saved.group_key)
            group = self.catalog.group(saved.group_key)
            if group is None:
                continue
            spec = [
                (item.get("scheme"), item.get("date"))
                for item in saved.columns
                if item.get("scheme") and group.scheme(item["scheme"])
            ]
            if not spec:
                continue
            try:
                tab = PackTab(self.notebook.body, self, group, spec)
            except Exception:
                LOGGER.exception("cannot restore tab %s", group.title)
                continue
            tab.set_phonon_preference(saved.phonon)
            tab.forward, tab.central, tab.display = saved.forward, saved.central, saved.display
            tab.noise, tab.target, tab.tol = saved.noise, saved.target, saved.tol
            tab.weak_fraction, tab.drop_anchor = saved.weak_fraction, saved.drop_anchor
            tab.deviation, tab.quad = saved.deviation, saved.quad
            if saved.visible_modes is not None:
                tab.visible_modes = set(saved.visible_modes) & set(tab.mode_entries)
            if saved.active_mode in tab.mode_entries:
                tab.active_mode = saved.active_mode
            tab.active_column = min(saved.active_column, max(0, len(tab.columns) - 1))
            self.tabs[group.key] = tab
            self._tab_by_tabid[str(tab)] = tab
            self.notebook.add(tab, text=group.title)
            restored = True
        for saved in self.state.comparisons:
            if saved.get("key") in self.tabs:
                continue
            try:
                self.new_comparison(state=saved, select=False)
            except Exception:  # noqa: BLE001 -- a comparison that cannot be rebuilt is left out
                LOGGER.exception("cannot restore comparison %s", saved.get("key"))
                continue
            restored = True
        for saved in self.state.phonon_viewers:
            if saved.get("key") in self.tabs:
                continue
            try:
                self.new_phonon_viewer(state=saved, select=False)
            except Exception:  # noqa: BLE001 -- a viewer that cannot be rebuilt is left out
                LOGGER.exception("cannot restore phonon viewer %s", saved.get("key"))
                continue
            restored = True
        for saved in self.state.thermal_tabs:
            if saved.get("key") in self.tabs:
                continue
            try:
                self.new_thermal_tab(state=saved, select=False)
            except Exception:  # noqa: BLE001 -- a temperature tab that cannot be rebuilt is left out
                LOGGER.exception("cannot restore temperature tab %s", saved.get("key"))
                continue
            restored = True
        if restored:
            self._update_empty_state()
            active = next(
                (tab for key, tab in self.tabs.items() if key == self.state.active_tab),
                next(iter(self.tabs.values())),
            )
            self.notebook.select(active)
            self._sync_controls_to_tab(active)
            active.render_current()
        else:
            groups = self._filtered_groups() or self.catalog.groups(latest_only=True)
            if groups:
                groups.sort(key=lambda g: max((s.latest.date for s in g.schemes), default=""), reverse=True)
                self.open_group(groups[0])
            else:
                self.set_report(ReportData([], [], "The registry has no convergence packs."))
                self.set_status("Empty registry — use File → Open or `spinlabs package --conv`")

    def quit(self) -> None:
        if self._closed:
            return
        self._closed = True
        stop_worker(self.executor)
        try:
            self._save_state()
        except Exception:
            LOGGER.exception("could not save GUI state")
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main(paths: list[Path] | None = None) -> int:
    """Entry point used by ``spinlabs gui``."""
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"error: cannot open a Tk window ({exc}); a display is required", file=sys.stderr)
        return 1
    # Stays disabled to process exit: the worker may still run after the window closes
    MainThreadCollector(root)
    app = ConvergenceApp(root, paths)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.quit()
    return 0
