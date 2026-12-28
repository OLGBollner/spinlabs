"""The comparison tab: production couplings, spectral functions, 2D maps, rates and T1 of several packages.

Entries are production packages (registry ``packaged_zfs``, full-decontamination sets included); any mix of
defects, cells and methods is drawn in one graph, one colour per entry. The numbers come from
:mod:`spinlabs.gui.production` (the production pipeline); the work runs on the app's worker thread and the
tab polls until it is done, drawing what is ready meanwhile.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

from spinlabs import pipeline
from spinlabs.figure_style import paper_style, to_paper_layout
from spinlabs.gui import production_plots as pplots
from spinlabs.gui.plots import message_figure
from spinlabs.gui.production import (
    CHANNELS,
    DIRECT_MODELS,
    IPR_SLIDER_RANGE,
    PAIR_TREATMENTS,
    PROCESSES,
    T1_STATES,
    ProductionPackage,
    ProductionSession,
    Settings,
    package_for_path,
    experiment_rates,
    experiment_t1,
    experiment_folder,
    experimental_series,
    rate_direction,
    version_labels,
)
from spinlabs.experimental import EXPERIMENT_DIRNAME
from spinlabs.pipeline import T2_COHERENCES
from spinlabs.gui.widgets import FigureHost, LogRangeSlider, ReportData, ScrollableFrame, _fmt, _safe_name

VIEWS = ("Couplings", "Spectral functions", "2D map", "Rates", "T1", "T2")
_POLL_MS = 400
_SCHEME_GROUP = "scheme:"  # iid prefix of the entry list's scheme groups (AO, UO, FD)
_SCHEME_ORDER = ("AO", "UO", "FD")  # the order packages added together are put in


def schemes_together(entries: list, scheme) -> list:
    """``entries`` with each scheme's entries next to each other, the schemes in the order of their first
    entry and the entries of one scheme in their order (stable). ``scheme`` gives an entry's scheme."""
    order = list(dict.fromkeys(scheme(e) for e in entries))
    return sorted(entries, key=lambda e: order.index(scheme(e)))


def move_scheme(entries: list, scheme, name: str, target: str) -> list:
    """``entries`` (schemes together) with the block of scheme ``name`` moved to where the block of
    ``target`` is: before it when moving up, after it when moving down, as a dragged row lands."""
    order = list(dict.fromkeys(scheme(e) for e in entries))
    if name == target or name not in order or target not in order:
        return entries
    index = order.index(target)
    order.remove(name)
    order.insert(index, name)
    return sorted(entries, key=lambda e: order.index(scheme(e)))


def pair_modes_ticked(ticked) -> list[str]:
    """The ticked pair treatments in PAIR_TREATMENTS order (the first is the 2D map's and the T1 ratio's
    reference); unknown names are dropped, and with none left the production treatment."""
    modes = [name for name in PAIR_TREATMENTS if name in set(ticked or ())]
    return modes or [Settings().pairs]


def entry_scheme(package: ProductionPackage) -> str:
    """The scheme label of a package's method: AO, UO or FD (spinlabs.methods), else the method itself."""
    from spinlabs.methods import METHODS, normalize_calc_method

    method = METHODS.get(normalize_calc_method(package.method)) if package.method else None
    return method.label if method is not None else (package.method or "other")


_STYLE_WORDS = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dash-dot", (0, (7, 2)): "long dashes",
                (0, (5, 1, 1, 1, 1, 1)): "dash-dot-dot", (0, (1, 1)): "densely dotted"}
_PLAIN_CHANNELS = {"d0": "Δ0 (V00)", "d1": "Δ1 (V0±)", "d2": "Δ2 (V±)"}
QUOTE_T = (100.0, 300.0)


@dataclass
class Entry:
    package: ProductionPackage
    session: ProductionSession
    color: str
    hidden: bool = False  # left out of every view and the report, keeping its colour and place


class ComparisonTab(ttk.Frame):
    """One comparison: entries, view options and production settings, and the five views."""

    def __init__(self, master, app, key: str, title: str, state: dict | None = None):
        super().__init__(master, style="Card.TFrame")
        self.app = app
        self.key = key
        self.title = title
        self.entries: list[Entry] = []
        self.settings = Settings()  # its pairs: the first of pair_modes
        self.pair_modes = [self.settings.pairs]  # the ticked second-order pair treatments, each drawn
        self.channels = {"d1", "d2"}
        self.log = True
        self.processes = {"total"}
        self.t1_state = T1_STATES[0]
        self.t2_coherence = T2_COHERENCES[0]
        self.ratio = False
        self.t2_relaxation = False  # the T2 view's relaxation-only lines (1 / Gamma_relax)
        self.map_key: str | None = None  # the package the 2D map shows (by key: removals and moves keep it)
        self.show_experiment = True
        self.experiment_off: set[str] = set()  # series (ExperimentSeries.key) unticked by the user: all start ticked
        self._experiment_cache: dict[str, list] = {}  # defect -> its experimental series
        self._experiment_errors: dict[str, str] = {}
        self.experiment_open: set[str] = set()  # defects whose experiment dropdown is open
        self._poll_after: str | None = None
        self._last_keys: dict[int, tuple | None] = {i: None for i in range(len(VIEWS))}
        self._build()
        if state:
            self.apply_state(state)
        self.sync_controls()

    # -- widgets ----------------------------------------------------------------------------------------

    def _build(self) -> None:
        # The entries, view options and production settings live in the app's View sidebar tab, which shows
        # this panel while this comparison is the open tab (ConvergenceApp._show_view_panel)
        self.controls = ttk.Frame(self.app.view_tab, style="Card.TFrame")
        self.nested = ttk.Notebook(self)
        self.nested.pack(fill=tk.BOTH, expand=True)
        self.hosts = []
        for name in VIEWS:
            host = FigureHost(self.nested)
            self.nested.add(host, text=name)
            self.hosts.append(host)
        self.nested.bind("<<NotebookTabChanged>>", lambda _e: self.render_current())

        scroll = self._scroll = ScrollableFrame(self.controls, palette=self.app.palette)
        scroll.pack(fill=tk.BOTH, expand=True)
        body = scroll.content
        tip = self.app._tip

        box = ttk.LabelFrame(body, text="Entries")
        box.pack(fill=tk.X, padx=6, pady=4)
        self._show_icons = (self.app._checkbox_image(False), self.app._checkbox_image(True))
        self.entry_tree = ttk.Treeview(box, columns=("entry", "status"), show=("tree", "headings"), height=6,
                                       selectmode="extended")
        self.entry_tree.heading("#0", text="Show")
        self.entry_tree.column("#0", width=110, stretch=False, anchor=tk.W)
        self.entry_tree.tag_configure("hidden", foreground="#9aa0a6")
        self.entry_tree.tag_configure("group", font=(self.app.family, 9, "bold"))
        self.entry_groups_closed: set[str] = set()  # scheme groups of the entry list left closed
        self.entry_tree.heading("entry", text="Entry")
        self.entry_tree.heading("status", text="Status")
        self.entry_tree.column("entry", width=150, anchor=tk.W)
        self.entry_tree.column("status", width=80, anchor=tk.W)
        self.entry_tree.pack(fill=tk.X, padx=4, pady=4)
        tip(self.entry_tree, "The packages compared in this tab, one colour each. Add them from the Data tab (Production); "
                             "grouped by scheme (AO, UO, FD). Click Show to hide an entry from the views and the "
                             "report (it keeps its colour and place), a scheme's checkbox for all of its entries, its "
                             "name to open or close it. Drag a scheme's row onto another scheme to move all of its "
                             "entries, an entry onto another of its scheme to reorder them. The list's order is the "
                             "legends' order, and its top shown entry is the T1 ratio reference.")
        self._drag: str | None = None
        self._dragged = False
        self.entry_tree.bind("<ButtonPress-1>", self._drag_start, add="+")
        self.entry_tree.bind("<B1-Motion>", self._drag_motion, add="+")
        self.entry_tree.bind("<ButtonRelease-1>", self._drag_end, add="+")
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=4, pady=(0, 4))
        remove = ttk.Button(row, text="Remove", command=self.remove_selected)
        remove.pack(side=tk.LEFT, expand=True, fill=tk.X)
        tip(remove, "Remove the selected entries from this comparison.")
        toggle = ttk.Button(row, text="Hide/show", command=self.toggle_selected)
        toggle.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
        tip(toggle, "Hide the selected entries from the views and the report, or show them again when all of them "
                    "are hidden.")
        add_file = ttk.Button(row, text="Add file…", command=self.add_file)
        add_file.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
        tip(add_file, "Add a packaged ZFS file that is not in the registry.")
        self.entry_tree.bind("<<TreeviewSelect>>", lambda _e: self._sync_entry_date())
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=4, pady=(0, 4))
        ttk.Label(row, text="Date", style="CardMuted.TLabel").pack(side=tk.LEFT)
        self.entry_date = tk.StringVar(value="")
        self.entry_date_box = ttk.Combobox(row, textvariable=self.entry_date, state="disabled")
        self.entry_date_box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.entry_date_box.bind("<<ComboboxSelected>>", lambda _e: self._choose_entry_date())
        tip(self.entry_date_box, "Switch the selected entry to another package of the same setup (defect, cell, "
                                 "method, step), newest first; it keeps its colour and place.")

        box = ttk.LabelFrame(body, text="Channels")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.channel_vars = {}
        for channel in CHANNELS:
            var = tk.BooleanVar(value=channel in self.channels)
            check = ttk.Checkbutton(box, text=_PLAIN_CHANNELS[channel], variable=var, command=self._on_option)
            check.pack(anchor=tk.W, padx=6, pady=1)
            self.channel_vars[channel] = var
        tip(box, "Δ0: V00 (A1 modes, level modulation, no transitions); Δ1: V0± (Δm = ±1); Δ2: V± (Δm = ±2). "
                 "Rates show the spin-flip channels Δ1 and Δ2.")

        box = ttk.LabelFrame(body, text="Mode IPR")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.ipr_label = ttk.Label(box, style="Card.TLabel")
        self.ipr_label.pack(anchor=tk.W, padx=6)
        self.ipr_slider = LogRangeSlider(box, minimum=IPR_SLIDER_RANGE[0], maximum=IPR_SLIDER_RANGE[1],
                                         command=self._ipr_moved, palette=self.app.palette,
                                         low=self.settings.ipr_min, high=self.settings.ipr_max)
        self.ipr_slider.pack(fill=tk.X, padx=6, pady=(0, 2))
        self.ipr_count = ttk.Label(box, style="CardMuted.TLabel", justify=tk.LEFT)
        self.ipr_count.pack(anchor=tk.W, padx=6, pady=(0, 4))
        self._ipr_shown = (self.settings.ipr_min, self.settings.ipr_max)  # the range the slider shows
        self._show_ipr_range(self.settings.ipr_min, self.settings.ipr_max)
        tip(self.ipr_slider, "Keep only the modes whose inverse participation ratio (IPR: 1/N delocalized over N "
                             "atoms, 1 on one atom) lies between the handles, in every view: their first-order "
                             "couplings, and the second-order pairs with at least one of them (a pair of a local "
                             "and a delocalized mode still acts near the defect). The rates and T1 are computed "
                             "from those. A handle at its end: no bound. Applied when a handle is let go; a "
                             "double click resets. The Debye direct rate needs the (delocalized) acoustic modes: "
                             "without them it falls back to the Gaussian.")

        box = ttk.LabelFrame(body, text="Couplings and spectra")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.log_var = tk.BooleanVar(value=self.log)
        ttk.Checkbutton(box, text="Log scale", variable=self.log_var, command=self._on_option).pack(
            anchor=tk.W, padx=6, pady=1)
        ttk.Label(box, text="σ (meV)", style="Card.TLabel").pack(anchor=tk.W, padx=6)
        self.sigma_var = tk.StringVar(value=f"{self.settings.sigma:g}")
        sigma = ttk.Entry(box, textvariable=self.sigma_var, width=8)
        sigma.pack(anchor=tk.W, padx=6, pady=2)
        sigma.bind("<Return>", lambda _e: self.apply_settings())
        tip(sigma, "Gaussian broadening of the spectral functions and the rates (production: 3.5 meV). Enter applies.")
        self.zero_point_var = tk.BooleanVar(value=self.settings.zero_point)
        zero_point = ttk.Checkbutton(box, text="Spectra: couplings scaled by √(ħ/2ω)", variable=self.zero_point_var,
                                     command=self._zero_point_toggled)
        zero_point.pack(anchor=tk.W, padx=6, pady=1)
        tip(zero_point, "On (production, as the rates use them): the spectral functions and the 2D map of the couplings "
                        "per dimensionless phonon coordinate q = Q·√(2ω/ħ), V = ∂D/∂Q · √(ħ/2ω), which weighs the "
                        "low-energy modes up by 1/√ω. Off: that zero-point amplitude taken out of every mode, ∂D/∂Q "
                        "per normal coordinate (Å·√amu; V₂ over both modes' amplitudes). The couplings view, the "
                        "rates and T1 are not affected.")
        ttk.Label(box, text="2D map entry", style="Card.TLabel").pack(anchor=tk.W, padx=6, pady=(4, 0))
        self.map_var = tk.StringVar(value="")
        self.map_combo = ttk.Combobox(box, textvariable=self.map_var, state="readonly")
        self.map_combo.pack(fill=tk.X, padx=6, pady=2)
        self.map_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_option())
        tip(self.map_combo, "The entry whose full two-phonon spectral density the 2D map view shows.")

        box = ttk.LabelFrame(body, text="Rates, T1 and T2")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.process_vars = {}
        for name in PROCESSES:
            var = tk.BooleanVar(value=name in self.processes)
            ttk.Checkbutton(box, text=name, variable=var, command=self._on_option).pack(anchor=tk.W, padx=6, pady=1)
            self.process_vars[name] = var
        tip(box, "Rates: total (direct + two-phonon, the production T1 processes) or each process alone. "
                 "T1 always uses the production processes.")
        ttk.Label(box, text="T1 initial state", style="Card.TLabel").pack(anchor=tk.W, padx=6, pady=(4, 0))
        self.state_var = tk.StringVar(value=self.t1_state)
        state = ttk.Combobox(box, textvariable=self.state_var, state="readonly", values=T1_STATES)
        state.pack(fill=tk.X, padx=6, pady=2)
        state.bind("<<ComboboxSelected>>", lambda _e: self._on_option())
        tip(state, "The state whose T1 the T1 view shows:\n"
                   "lowest |m_s|: m_s = 0 (S = 1) or ±1/2 (S = 3/2), the optically pumped state of NV- and V2\n"
                   "highest |m_s|: m_s = +1 (S = 1) or ±3/2 (S = 3/2)\n"
                   "m_s = -S: m_s = -1 (S = 1; differs from +1 only in a magnetic field); for S = 3/2 the "
                   "±3/2 doublet, as highest |m_s|")
        self.ratio_var = tk.BooleanVar(value=self.ratio)
        ratio = ttk.Checkbutton(box, text="T1 relative to the top shown entry", variable=self.ratio_var,
                                command=self._on_option)
        ratio.pack(anchor=tk.W, padx=6, pady=1)
        ttk.Label(box, text="T2 coherence", style="Card.TLabel").pack(anchor=tk.W, padx=6, pady=(4, 0))
        self.coherence_var = tk.StringVar(value=self.t2_coherence)
        coherence = ttk.Combobox(box, textvariable=self.coherence_var, state="readonly", values=T2_COHERENCES)
        coherence.pack(fill=tk.X, padx=6, pady=2)
        coherence.bind("<<ComboboxSelected>>", lambda _e: self._on_option())
        tip(coherence, "The coherence whose phonon-limited T2 the T2 view shows (spinlabs.pipeline.t2_series):\n"
                       "lowest |m_s| ↔ next: 0 ↔ +1 (S = 1, the NV qubit) or +1/2 ↔ +3/2 (S = 3/2)\n"
                       "+S ↔ −S: the double-quantum +1 ↔ −1 (S = 1), which the Δ0 coupling cannot dephase "
                       "(it moves +m and −m alike): relaxation only\n"
                       "1/T2 = ½(decay out of both levels, the production T1 processes) + pure dephasing (elastic "
                       "two-phonon scattering through V₂ of Δ0). No spin bath: an upper bound on a measured T2.")
        self.t2_relaxation_var = tk.BooleanVar(value=self.t2_relaxation)
        relaxation = ttk.Checkbutton(box, text="T2: relaxation only (1/Γ_relax)", variable=self.t2_relaxation_var,
                                     command=self._on_option)
        relaxation.pack(anchor=tk.W, padx=6, pady=1)
        tip(relaxation, "Add each entry's T2 without pure dephasing, 1/Γ_relax, as a thin dotted line in the T2 view "
                        "(and its ratio to T1 below). It is 2 T1 only when T1 and T2 decay through the same channels: "
                        "for the NV 0 ↔ +1 coherence it is 2/(3Ω + γ) against T1 = 1/(3Ω).")
        self.zero_gap_var = tk.BooleanVar(value=self.settings.keep_zero_gap)
        zero_gap = ttk.Checkbutton(box, text="Keep the zero-gap pairs (T1 and T2)", variable=self.zero_gap_var,
                                   command=self._zero_gap_toggled)
        zero_gap.pack(anchor=tk.W, padx=6, pady=1)
        tip(zero_gap, "Off (production): the two-phonon rates, T2's pure dephasing and the 2D map leave out the pairs "
                      "at zero frequency gap by symmetry, (i, i) and degenerate partners; each adds a term ~ 1/σ, "
                      "σ standing in for the phonon linewidth, which shrinks with the cell for delocalized modes. "
                      "On: kept. The pair treatment diagonal always keeps them (it holds nothing else). The Details "
                      "list their share of the dephasing either way.")
        ttk.Label(box, text="B (mT, axial)", style="Card.TLabel").pack(anchor=tk.W, padx=6, pady=(4, 0))
        self.b_var = tk.StringVar(value=f"{self.settings.b_field_mt:g}")
        b_field = ttk.Entry(box, textvariable=self.b_var, width=8)
        b_field.pack(anchor=tk.W, padx=6, pady=2)
        b_field.bind("<Return>", lambda _e: self.apply_settings())
        tip(b_field, "Axial magnetic field along the defect axis (mT): Zeeman-splits +m_s and −m_s, moves every "
                     "gap and opens the +m ↔ −m direct rate (spinlabs.pipeline.rate_series b_field_mt). With B ≠ 0 "
                     "the Rates view adds the −S transitions. Enter applies; the couplings are reused.")

        box = ttk.LabelFrame(body, text="Experiment")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.show_experiment_var = tk.BooleanVar(value=self.show_experiment)
        show = ttk.Checkbutton(box, text="Show experimental data", variable=self.show_experiment_var,
                               command=self._on_experiment)
        show.pack(anchor=tk.W, padx=6, pady=1)
        tip(show, "Measured points of the compared defects (experimental_data/<defect>/*.csv) in the Rates and T1 "
                  "views. Rates: Ω in the Δ1 panels (m_s 1 → 0), γ in the Δ2 panels (1 → −1). T1: the measured "
                  "T1 / 1/T1 data (an optically pumped polarization: drawn for the lowest |m_s|) and T1 of the "
                  "chosen initial state solved from a source's Ω and γ.")
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=6, pady=(2, 0))
        folder = ttk.Button(row, text="Folder…", command=self.choose_experiment_dir)
        folder.pack(side=tk.LEFT, expand=True, fill=tk.X)
        tip(folder, "Choose the experimental-data folder: one subfolder per defect (NV/, V_Si/, …) with the CSV "
                    "files. Applies to every comparison and is remembered.")
        default = ttk.Button(row, text="Default", command=lambda: self.app.set_experiment_dir(None))
        default.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
        tip(default, "Find experimental_data/<defect> again in the working directory or next to the packages.")
        self.experiment_dir_label = ttk.Label(box, style="CardMuted.TLabel", wraplength=260)
        self.experiment_dir_label.pack(anchor=tk.W, padx=6, pady=(2, 2))
        # one group row per defect (its checkbox: all of its series; "n/N on"), a checkbox row per series
        self.experiment_tree = ttk.Treeview(box, show="tree", selectmode="none", height=2)
        self.experiment_tree.column("#0", width=260, anchor=tk.W)
        self.experiment_tree.tag_configure("group", font=(self.app.family, 9, "bold"))
        self.experiment_tree.tag_configure("off", foreground="#9aa0a6")
        self.experiment_tree.pack(fill=tk.X, padx=6, pady=(0, 4))
        self.experiment_tree.bind("<ButtonRelease-1>", self._on_experiment_click)
        self.experiment_tree.bind("<<TreeviewOpen>>", lambda _e: self.after_idle(self._experiment_opened))
        self.experiment_tree.bind("<<TreeviewClose>>", lambda _e: self.after_idle(self._experiment_opened))
        tip(self.experiment_tree, "One group per defect: click a series to draw it or not, a defect's checkbox for "
                                  "all of its series, its name to open or close it.")
        self._experiment_items: dict[str, list] = {}  # defect -> its series

        box = ttk.LabelFrame(body, text="Temperatures (K)")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.t_vars = {}
        for col, (name, value) in enumerate((("min", self.settings.t_min), ("max", self.settings.t_max),
                                             ("step", self.settings.t_step))):
            ttk.Label(box, text=name, style="Card.TLabel").grid(row=0, column=col, padx=4, sticky="w")
            var = tk.StringVar(value=f"{value:g}")
            ttk.Entry(box, textvariable=var, width=6).grid(row=1, column=col, padx=4, pady=2, sticky="ew")
            self.t_vars[name] = var

        box = ttk.LabelFrame(body, text="Production settings")
        box.pack(fill=tk.X, padx=6, pady=4)
        ttk.Label(box, text="Second-order pairs", style="Card.TLabel").pack(anchor=tk.W, padx=6)
        pairs_box = ttk.Frame(box, style="Card.TFrame")
        pairs_box.pack(fill=tk.X, padx=6, pady=2)
        self.pair_vars = {}
        for index, name in enumerate(PAIR_TREATMENTS):
            var = tk.BooleanVar(value=name in self.pair_modes)
            check = ttk.Checkbutton(pairs_box, text=name, variable=var, command=self._pairs_toggled)
            check.grid(row=index // 2, column=index % 2, sticky="w", padx=(0, 8))
            tip(check, f"{name}: {pipeline.PAIR_MODES[name]}.\nTick several to draw each, in the entry's colour: "
                       f"line style {_STYLE_WORDS.get(pplots.pair_style(name), 'own')}, in the Rates (line style: "
                       f"process) marker {pplots.pair_marker(name)}. The couplings (the same under every treatment), the 2D map "
                       f"and the T1 ratio's reference use the first ticked. Applied at once.")
            self.pair_vars[name] = var
        ttk.Label(box, text="Direct (one-phonon) rate", style="Card.TLabel").pack(anchor=tk.W, padx=6)
        self.direct_var = tk.StringVar(value=self.settings.direct)
        direct = ttk.Combobox(box, textvariable=self.direct_var, state="readonly", values=DIRECT_MODELS)
        direct.pack(fill=tk.X, padx=6, pady=2)
        tip(direct, "The one-phonon (direct) rate at the spin gap, far below the supercell's phonons:\n"
                    "debye: J(E) = C E^3, C fitted to the folded acoustic modes (production)\n"
                    "gaussian: the Gaussian-smeared one-phonon spectral function at the gap (depends on σ)")
        self.mirror_var = tk.BooleanVar(value=self.settings.mirror_projection)
        mirror = ttk.Checkbutton(box, text="Mirror projection", variable=self.mirror_var)
        mirror.pack(anchor=tk.W, padx=6, pady=1)
        tip(mirror, "The mirror projection of the diagonal second differences, as `spinlabs run` (production: on).")
        apply = ttk.Button(body, text="Apply", command=self.apply_settings, style="Accent.TButton")
        apply.pack(fill=tk.X, padx=6, pady=(8, 4))
        tip(apply, "Apply σ, the temperatures and the production settings. New couplings or rates are computed "
                   "in the background and cached on disk.")
        ttk.Label(body, text="Defaults are the production settings of `spinlabs run`.", wraplength=260,
                  style="CardMuted.TLabel").pack(anchor=tk.W, padx=8, pady=(0, 8))

    # -- entries ----------------------------------------------------------------------------------------

    def add_packages(self, packages: list[ProductionPackage]) -> None:
        known = {e.package.key for e in self.entries}
        def scheme_rank(package: ProductionPackage) -> int:  # packages added together: AO, UO, FD, others
            name = entry_scheme(package)
            return _SCHEME_ORDER.index(name) if name in _SCHEME_ORDER else len(_SCHEME_ORDER)

        for package in sorted(packages, key=scheme_rank):
            if package.key in known:
                continue
            session = self.app.production_session(package)
            self.entries.append(Entry(package, session, self._free_color()))
            known.add(package.key)
        self.entries = schemes_together(self.entries, lambda e: entry_scheme(e.package))
        self.sync_controls()
        self.invalidate()
        self.render_current()

    def add_file(self) -> None:
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            title="Add a packaged ZFS file", filetypes=[("ZFS package", "*.npz"), ("All files", "*.*")],
            initialdir=self.app.state.last_directory or str(Path.cwd()),
        )
        if not path:
            return
        try:
            self.add_packages([package_for_path(Path(path))])
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot add package", f"{path}\n\n{exc}")

    def remove_selected(self) -> None:
        selected = set(self.entry_tree.selection())
        self.entries = [e for e in self.entries if e.package.key not in selected]
        self.sync_controls()
        self.invalidate()
        self.render_current()

    @property
    def shown(self) -> list[Entry]:
        """The entries the views and the report draw, in entry order."""
        return [e for e in self.entries if not e.hidden]

    def set_hidden(self, keys, hidden: bool) -> None:
        keys = set(keys)
        changed = False
        for entry in self.entries:
            if entry.package.key in keys and entry.hidden != hidden:
                entry.hidden, changed = hidden, True
        if changed:
            self.update_entry_tree()
            self.invalidate()
            self.render_current()
            self.app._save_state()

    def toggle_selected(self) -> None:
        """Hide the selected entries, or show them if all of them are hidden."""
        chosen = set(self.entry_tree.selection())
        groups = {iid[len(_SCHEME_GROUP):] for iid in chosen if iid.startswith(_SCHEME_GROUP)}
        selected = [e for e in self.entries if e.package.key in chosen or entry_scheme(e.package) in groups]
        if selected:
            self.set_hidden([e.package.key for e in selected], not all(e.hidden for e in selected))

    def _selected_entry(self) -> Entry | None:
        selection = self.entry_tree.selection()
        if len(selection) != 1:
            return None
        return next((e for e in self.entries if e.package.key == selection[0]), None)

    def _sync_entry_date(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            self.entry_date_box.configure(values=[], state="disabled")
            self.entry_date.set("")
            return
        versions = self.app.production_versions(entry.package)
        labels = version_labels(versions)
        self.entry_date_box.configure(values=labels, state="readonly" if len(versions) > 1 else "disabled")
        index = next(i for i, p in enumerate(versions) if p.key == entry.package.key)
        self.entry_date.set(labels[index])

    def _choose_entry_date(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        versions = self.app.production_versions(entry.package)
        labels = version_labels(versions)
        if self.entry_date.get() not in labels:
            return
        package = versions[labels.index(self.entry_date.get())]
        if package.key == entry.package.key:
            return
        if any(e.package.key == package.key for e in self.entries):
            messagebox.showinfo("Already compared", f"{package.long_label} is already an entry of this comparison.")
            self._sync_entry_date()
            return
        self.switch_entry(entry, package)

    def switch_entry(self, entry: Entry, package: ProductionPackage) -> None:
        """Replace an entry's package by another version in place (same colour and position)."""
        if self.map_key == entry.package.key:
            self.map_key = package.key
        entry.package = package
        entry.session = self.app.production_session(package)
        self.sync_controls()
        self.entry_tree.selection_set([package.key])
        self.invalidate()
        self.render_current()
        self.app._save_state()

    def _free_color(self) -> str:
        """The first palette colour no entry uses: an entry keeps its colour when others are removed or moved."""
        used = {e.color for e in self.entries}
        index = 0
        while pplots.entry_color(index) in used and index < len(pplots.ENTRY_COLORS):
            index += 1
        return pplots.entry_color(index if index < len(pplots.ENTRY_COLORS) else len(self.entries))

    # -- drag to reorder --------------------------------------------------------------------------------

    def _drag_start(self, event):
        tree = self.entry_tree
        row = tree.identify_row(event.y)
        if row.startswith(_SCHEME_GROUP):
            self._drag, self._dragged = None, False
            element = tree.identify_element(event.x, event.y)
            if "indicator" in element:
                self.after_idle(self._entry_groups_changed)
                return None  # the tree itself opens or closes the group
            if tree.identify_column(event.x) == "#0" and "image" in element:  # Show for the whole scheme
                members = [e for e in self.entries if entry_scheme(e.package) == row[len(_SCHEME_GROUP):]]
                self.set_hidden([e.package.key for e in members], not any(e.hidden for e in members))
            else:  # its name: a drag moves the scheme, a click opens or closes it (_drag_end)
                self._drag = row
            return "break"
        if row and tree.identify_column(event.x) == "#0":  # the Show checkbox: toggle, no drag
            entry = next((e for e in self.entries if e.package.key == row), None)
            if entry is not None:
                self.set_hidden([row], not entry.hidden)
            self._drag, self._dragged = None, False
            return "break"
        self._drag = row or None
        self._dragged = False
        return None

    def _drag_motion(self, event) -> None:
        if self._drag is None:
            return
        tree = self.entry_tree
        target = tree.identify_row(event.y)
        if not target or target == self._drag:
            return
        target_group = target if target.startswith(_SCHEME_GROUP) else tree.parent(target)
        if self._drag.startswith(_SCHEME_GROUP):  # a whole scheme, onto another scheme's row or entries
            if target_group and target_group != self._drag:
                self.move_scheme(self._drag[len(_SCHEME_GROUP):], target_group[len(_SCHEME_GROUP):], redraw=False)
                self._dragged = True
            return
        if target.startswith(_SCHEME_GROUP) or target_group != tree.parent(self._drag):
            return  # an entry stays in its scheme
        index = next((i for i, e in enumerate(self.entries) if e.package.key == target), None)
        if index is not None:  # to the target's place in the entry order (legends follow it)
            self.move_entry(self._drag, index, redraw=False)
            self._dragged = True

    def _drag_end(self, _event) -> None:
        row, dragged, self._drag, self._dragged = self._drag, self._dragged, None, False
        if row and row.startswith(_SCHEME_GROUP) and not dragged:  # a click on a scheme's name
            self.entry_tree.item(row, open=not self.entry_tree.item(row, "open"))
            self._entry_groups_changed()
            return
        if dragged:
            self.invalidate()
            self.render_current()
            self.app._save_state()

    @property
    def map_entry(self) -> int:
        """Index of the entry the 2D map shows: the chosen package, else the first entry."""
        keys = [e.package.key for e in self.entries]
        return keys.index(self.map_key) if self.map_key in keys else 0

    def move_scheme(self, name: str, target: str, *, redraw: bool = True) -> None:
        """Move every entry of scheme ``name`` to the place of scheme ``target``'s entries."""
        self.entries = move_scheme(self.entries, lambda e: entry_scheme(e.package), name, target)
        self._entries_moved(redraw)

    def move_entry(self, key: str, index: int, *, redraw: bool = True) -> None:
        """Move an entry to ``index`` (its colour stays; the 2D-map choice follows its entry)."""
        position = next((i for i, e in enumerate(self.entries) if e.package.key == key), None)
        if position is None:
            return
        index = max(0, min(index, len(self.entries) - 1))
        entry = self.entries.pop(position)
        self.entries.insert(index, entry)
        self._entries_moved(redraw)

    def _entries_moved(self, redraw: bool) -> None:
        self.update_entry_tree()
        labels = [e.package.long_label for e in self.entries]
        self.map_combo["values"] = labels
        self.map_var.set(labels[self.map_entry] if labels else "")
        if redraw:
            self.invalidate()
            self.render_current()

    # -- options and settings ---------------------------------------------------------------------------

    def _on_option(self) -> None:
        self.channels = {c for c, var in self.channel_vars.items() if var.get()}
        self.log = bool(self.log_var.get())
        self.processes = {name for name, var in self.process_vars.items() if var.get()}
        self.t1_state = self.state_var.get() or T1_STATES[0]
        self.t2_coherence = self.coherence_var.get() or T2_COHERENCES[0]
        self.ratio = bool(self.ratio_var.get())
        self.t2_relaxation = bool(self.t2_relaxation_var.get())
        chosen = self.map_combo.current()  # by position: identical labels stay distinct
        if 0 <= chosen < len(self.entries):
            self.map_key = self.entries[chosen].package.key
        self.render_current()

    # -- experiment -------------------------------------------------------------------------------------

    def experiment_series(self) -> list:
        """Every experimental series of the compared defects, in a stable order (markers follow it)."""
        out = []
        for entry in self.entries:
            defect = entry.package.defect
            if defect not in self._experiment_cache:
                try:
                    self._experiment_cache[defect] = experimental_series(defect, near=entry.package.path,
                                                                         root=self.app.state.experiment_dir)
                except Exception as exc:  # noqa: BLE001 -- an unreadable CSV: reported in Details
                    self._experiment_cache[defect] = []
                    self._experiment_errors[defect] = f"{type(exc).__name__}: {exc}"
        for defect in dict.fromkeys(e.package.defect for e in self.entries):
            out.extend(self._experiment_cache.get(defect, []))
        return out

    def _experiment_markers(self) -> dict[str, str]:
        return {s.key: pplots.experiment_marker(i) for i, s in enumerate(self.experiment_series())}

    def _shown_experiment(self) -> list:
        if not self.show_experiment:
            return []
        return [s for s in self.experiment_series() if s.key not in self.experiment_off]

    def _experiment_style(self, s) -> tuple[str, str | None]:
        """Legend and colour of a series: with several defects compared, the defect's first entry's colour
        and the defect in the legend; else dark grey."""
        defects = list(dict.fromkeys(e.package.defect for e in self.entries))
        if len(defects) < 2:
            return s.legend, None
        color = next((e.color for e in self.entries if e.package.defect == s.defect), None)
        return f"{s.defect}: {s.legend}", color

    def _experiment_rates(self, channels) -> dict:
        markers, shown = self._experiment_markers(), self._shown_experiment()
        return {c: [(*self._experiment_style(s)[:1], markers[s.key], self._experiment_style(s)[1], s.x, s.y)
                    for s in experiment_rates(shown, c)] for c in channels}

    def _experiment_t1(self) -> list:
        markers, shown = self._experiment_markers(), self._shown_experiment()
        out = []
        for s, x, y in experiment_t1(shown, self.t1_state):
            omega_key = f"{s.defect}/{s.source}/omega"
            marker = markers.get(s.key) or next((m for k, m in markers.items() if k.lower() == omega_key.lower()), "o")
            legend, color = self._experiment_style(s)
            out.append((legend, marker, color, x, y))
        return out

    def choose_experiment_dir(self) -> None:
        from tkinter import filedialog

        path = filedialog.askdirectory(title="Experimental-data folder (one subfolder per defect)",
                                       initialdir=self.app.state.experiment_dir or str(Path.cwd()), mustexist=True)
        if path:
            self.app.set_experiment_dir(path)

    def reload_experiment(self) -> None:
        """Read the experimental data again (another folder chosen) and redraw."""
        self._experiment_cache.clear()
        self._experiment_errors.clear()
        self._rebuild_experiment_list()
        self.invalidate()
        self.render_current()

    def _rebuild_experiment_list(self) -> None:
        """The experiment tree: a group row per defect, a checkbox row per series (iid: the series key)."""
        tree = self.experiment_tree
        tree.delete(*tree.get_children())
        chosen = self.app.state.experiment_dir
        # the folders the series are read from (production.experiment_folder, as experiment_series uses it)
        found = dict.fromkeys(str(f) for e in self.entries
                              if (f := experiment_folder(e.package.defect, near=e.package.path, root=chosen)) is not None)
        if found:
            text = "Folder: " + ", ".join(found)
        elif chosen:
            text = f"Folder: {chosen} (no folder for these defects)"
        else:
            text = f"Folder: none found ({EXPERIMENT_DIRNAME}/<defect> in {Path.cwd()} or above the packages)"
        self.experiment_dir_label.configure(text=text)
        series = self.experiment_series()
        markers = self._experiment_markers()
        self._experiment_items = {}
        if not series:
            text = "No experimental data for these defects." if self.entries else "Add entries first."
            tree.insert("", tk.END, text=text, tags=("off",))
            tree.configure(height=1)
            return
        for s in series:
            self._experiment_items.setdefault(s.defect, []).append(s)
        for defect, items in self._experiment_items.items():
            tree.insert("", tk.END, iid=f"defect:{defect}", open=defect in self.experiment_open, tags=("group",))
            for s in items:
                kind = {"omega": "rate, Δ1", "gamma": "rate, Δ2"}.get(s.kind, "T1")
                tree.insert(f"defect:{defect}", tk.END, iid=s.key, text=f"{markers[s.key]}  {s.legend} ({kind})")
        self._refresh_experiment_controls()

    def _refresh_experiment_controls(self) -> None:
        """Checkboxes, counts and the greyed-out look (Show experimental data off) of the experiment tree."""
        tree = self.experiment_tree
        on_icon, off_icon = self._show_icons[1], self._show_icons[0]
        dim = () if self.show_experiment else ("off",)
        for defect, items in self._experiment_items.items():
            on = sum(s.key not in self.experiment_off for s in items)
            tree.item(f"defect:{defect}", text=f"{defect}  ({on}/{len(items)} on)",
                      image=on_icon if on == len(items) else off_icon, tags=("group", *dim))
            for s in items:
                tree.item(s.key, image=off_icon if s.key in self.experiment_off else on_icon, tags=dim)
        self._fit_experiment_tree()

    def _fit_experiment_tree(self) -> None:
        """As many rows as are shown (no inner scrollbar; the panel scrolls)."""
        tree = self.experiment_tree
        rows = sum(1 + (len(tree.get_children(g)) if tree.item(g, "open") else 0) for g in tree.get_children())
        tree.configure(height=max(1, min(rows, 16)))
        self._scroll.refresh()

    def _experiment_opened(self) -> None:
        self.experiment_open = {g.split(":", 1)[1] for g in self.experiment_tree.get_children()
                                if g.startswith("defect:") and self.experiment_tree.item(g, "open")}
        self._fit_experiment_tree()
        self.app._save_state()

    def _on_experiment_click(self, event) -> None:
        tree = self.experiment_tree
        row = tree.identify_row(event.y)
        if not row or not self.show_experiment or not self._experiment_items:
            return
        element = tree.identify_element(event.x, event.y)
        if row.startswith("defect:"):
            if "indicator" in element:
                return  # the tree itself opens or closes the group
            if "image" in element:  # the defect's checkbox: all of its series on, or all off when they are
                keys = {s.key for s in self._experiment_items[row.split(":", 1)[1]]}
                if keys & self.experiment_off:
                    self.experiment_off -= keys
                else:
                    self.experiment_off |= keys
            else:
                tree.item(row, open=not tree.item(row, "open"))
                self._experiment_opened()
                return
        else:
            self.experiment_off ^= {row}
        self._refresh_experiment_controls()
        self.render_current()

    def _on_experiment(self) -> None:
        self.show_experiment = bool(self.show_experiment_var.get())
        self._refresh_experiment_controls()
        self.render_current()

    def apply_settings(self) -> None:
        try:
            settings = Settings(
                pairs=self.pair_modes[0], mirror_projection=bool(self.mirror_var.get()),
                direct=self.direct_var.get(), sigma=float(self.sigma_var.get()),
                t_min=float(self.t_vars["min"].get()), t_max=float(self.t_vars["max"].get()),
                t_step=float(self.t_vars["step"].get()), b_field_mt=float(self.b_var.get() or 0),
                ipr_min=self.settings.ipr_min, ipr_max=self.settings.ipr_max, zero_point=self.settings.zero_point,
                keep_zero_gap=self.settings.keep_zero_gap,
            )
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc) or "σ, B and the temperatures must be numbers.")
            return
        self.settings = settings
        self.invalidate()
        self.render_current()

    def _show_ipr_range(self, low, high) -> None:
        if low is None and high is None:
            text = "every mode"
        else:
            text = f"{'' if low is None else f'{low:g} ≤ '}IPR{'' if high is None else f' ≤ {high:g}'}"
        self.ipr_label.configure(text=text)
        self._ipr_shown = (low, high)
        self._show_ipr_count()

    def _show_ipr_count(self) -> None:
        """How many modes the slider's range keeps, per shown entry (live while a handle is dragged), from the
        IPR of its couplings once they are computed."""
        low, high = self._ipr_shown
        # any couplings of the entry hold every mode's IPR (a filtered result too: only its couplings are zeroed);
        # with a range set the worker computes the unfiltered ones itself and sends back only the filtered
        candidates = []
        for _name, settings in self._variants():
            candidates += [settings, replace(settings, ipr_min=None, ipr_max=None)]
        lines, waiting = [], False
        for entry in self.shown:
            c = next((r for r in (entry.session.peek("couplings", s) for s in candidates) if r is not None), None)
            if c is None:
                waiting = True
                continue
            if c.iprs is None:
                lines.append((entry.package.label, "no IPR"))
                continue
            keep = np.ones(len(c.iprs), bool)
            if low is not None:
                keep &= c.iprs >= low
            if high is not None:
                keep &= c.iprs <= high
            lines.append((entry.package.label, f"{int(keep.sum())} of {len(c.iprs)} modes kept"))
        if len(lines) == 1 and not waiting:
            text = lines[0][1]
        else:
            text = "\n".join(f"{label}: {count}" for label, count in lines)
            if waiting:
                text += ("\n" if text else "") + "Mode counts once the couplings are computed."
        self.ipr_count.configure(text=text)

    def _ipr_moved(self, low, high, final: bool) -> None:
        self._show_ipr_range(low, high)
        if not final or (low, high) == (self.settings.ipr_min, self.settings.ipr_max):
            return
        self.settings = replace(self.settings, ipr_min=low, ipr_max=high)
        self.invalidate()
        self.render_current()
        self.app._save_state()

    def _zero_point_toggled(self) -> None:
        self.settings = replace(self.settings, zero_point=bool(self.zero_point_var.get()))
        self.invalidate()
        self.render_current()
        self.app._save_state()

    def _zero_gap_toggled(self) -> None:
        self.settings = replace(self.settings, keep_zero_gap=bool(self.zero_gap_var.get()))
        self.invalidate()
        self.render_current()
        self.app._save_state()

    def _pairs_toggled(self) -> None:
        ticked = [name for name, var in self.pair_vars.items() if var.get()]
        if not ticked:  # at least one: the last one stays ticked
            for name, var in self.pair_vars.items():
                var.set(name in self.pair_modes)
            return
        self.pair_modes = pair_modes_ticked(ticked)
        self.settings = replace(self.settings, pairs=self.pair_modes[0])
        self.invalidate()
        self.render_current()
        self.app._save_state()

    def _variants(self) -> list[tuple[str | None, Settings]]:
        """(treatment, settings) per ticked pair treatment; the treatment is None when only one is ticked (the
        views then draw as before, without naming it)."""
        if len(self.pair_modes) == 1:
            return [(None, self.settings)]
        return [(name, replace(self.settings, pairs=name)) for name in self.pair_modes]

    def _errors(self, entry: Entry) -> list[str]:
        """The entry's failures under every ticked pair treatment."""
        errors = []
        for _name, settings in self._variants():
            errors.extend(e for e in entry.session.errors(settings) if e not in errors)
        return errors

    def sync_controls(self) -> None:
        """Write the tab's state into its widgets (after a restore or an entry change)."""
        for channel, var in self.channel_vars.items():
            var.set(channel in self.channels)
        self.log_var.set(self.log)
        for name, var in self.process_vars.items():
            var.set(name in self.processes)
        self.state_var.set(self.t1_state)
        self.ratio_var.set(self.ratio)
        self.t2_relaxation_var.set(self.t2_relaxation)
        s = self.settings
        self.sigma_var.set(f"{s.sigma:g}")
        self.b_var.set(f"{s.b_field_mt:g}")
        self.ipr_slider.set(s.ipr_min, s.ipr_max)
        self._show_ipr_range(s.ipr_min, s.ipr_max)
        for name, value in (("min", s.t_min), ("max", s.t_max), ("step", s.t_step)):
            self.t_vars[name].set(f"{value:g}")
        for name, var in self.pair_vars.items():
            var.set(name in self.pair_modes)
        self.direct_var.set(s.direct)
        self.mirror_var.set(s.mirror_projection)
        self.zero_point_var.set(s.zero_point)
        self.zero_gap_var.set(s.keep_zero_gap)
        self.coherence_var.set(self.t2_coherence)
        labels = [e.package.long_label for e in self.entries]
        self.map_combo["values"] = labels
        self.map_var.set(labels[self.map_entry] if labels else "")
        self.show_experiment_var.set(self.show_experiment)
        self._rebuild_experiment_list()
        self.update_entry_tree()

    def _entry_groups_changed(self) -> None:
        self.entry_groups_closed = {g[len(_SCHEME_GROUP):] for g in self.entry_tree.get_children()
                                    if not self.entry_tree.item(g, "open")}
        self.app._save_state()

    def update_entry_tree(self) -> None:
        """A group row per scheme (AO, UO, FD: Show for all of its entries, "n/N shown"), its entries in entry
        order below; updated in place (no rebuild: the selection and a drag survive the polls)."""
        tree = self.entry_tree
        keys = {e.package.key for e in self.entries}
        members: dict[str, list[Entry]] = {}
        for entry in self.entries:
            members.setdefault(entry_scheme(entry.package), []).append(entry)
        order = list(members)  # in entry order: the list shows the order the legends and the T1 ratio use
        for group in tree.get_children():
            for iid in tree.get_children(group):
                if iid not in keys:
                    tree.delete(iid)
            if group[len(_SCHEME_GROUP):] not in members:
                tree.delete(group)
        for position, name in enumerate(order):
            group = _SCHEME_GROUP + name
            shown = sum(not e.hidden for e in members[name])
            text = f"{name}  ({shown}/{len(members[name])} shown)"
            image = self._show_icons[1 if shown == len(members[name]) else 0]
            if not tree.exists(group):
                tree.insert("", position, iid=group, open=name not in self.entry_groups_closed, tags=("group",))
            elif tree.index(group) != position:
                tree.move(group, "", position)
            tree.item(group, text=text, image=image)
        for entry in self.entries:
            group = _SCHEME_GROUP + entry_scheme(entry.package)
            index = members[entry_scheme(entry.package)].index(entry)
            tag = f"c{entry.color}"
            tree.tag_configure(tag, foreground=entry.color)
            tags = ("hidden",) if entry.hidden else (tag,)
            image = self._show_icons[0 if entry.hidden else 1]
            if entry.hidden:
                status = "hidden"
            elif self._errors(entry):
                status = "failed"
            elif entry.session.busy():
                status = "computing…"
            else:
                status = "ready"
            values = (entry.package.long_label, status)
            if tree.exists(entry.package.key):
                if tuple(tree.item(entry.package.key, "values")) != values or \
                        tuple(tree.item(entry.package.key, "tags")) != tags:
                    tree.item(entry.package.key, values=values, tags=tags, image=image)
                if tree.parent(entry.package.key) != group or tree.index(entry.package.key) != index:
                    tree.move(entry.package.key, group, index)
            else:
                tree.insert(group, index, iid=entry.package.key, text="", image=image, values=values, tags=tags)

    # -- data -------------------------------------------------------------------------------------------

    def _fetch(self, kind: str, *args, variants=None):
        """[(entry, treatment, result)] of the entries whose result is ready, each entry under every ticked pair
        treatment (``variants``, default _variants: None when one is ticked); queues the others. Failures are
        skipped (listed in the report)."""
        ready = []
        for entry in self.shown:
            for treatment, settings in variants or self._variants():
                try:
                    result = entry.session.get(kind, settings, *args, executor=self.app.executor)
                except RuntimeError:
                    continue
                if result is not None:
                    ready.append((entry, treatment, result))
        return ready

    def _drawn(self, kind: str, *args):
        """_fetch as the plot builders take it: (label, colour, result, treatment)."""
        return [(e.package.long_label, e.color, result, treatment) for e, treatment, result in self._fetch(kind, *args)]

    def _pending(self) -> bool:
        return any(entry.session.busy() for entry in self.shown)

    # -- rendering --------------------------------------------------------------------------------------

    def invalidate(self) -> None:
        self._last_keys = {i: None for i in range(len(VIEWS))}
        self._last_report = None

    def _view_key(self, view: int) -> tuple:
        return (view, tuple(e.package.key for e in self.shown), tuple(sorted(self.channels)),
                self.log, tuple(sorted(self.processes)), self.t1_state, self.t2_coherence, self.t2_relaxation, self.ratio,
                self.map_entry,
                self.settings.rate_key(), self.settings.zero_point, tuple(self.pair_modes), self.show_experiment,
                tuple(sorted(self.experiment_off)))

    def _figure(self, view: int, *, canonical: bool = False) -> Figure:
        host = self.hosts[view]
        figsize = None if canonical else host.target_figsize()
        if not self.entries:
            return message_figure("No entries: add production packages from the Data tab", figsize=figsize or (8, 5))
        if not self.shown:
            return message_figure("Every entry is hidden: tick Show in the entry list", figsize=figsize or (8, 5))
        channels = [c for c in CHANNELS if c in self.channels]
        if view == 0:
            # one treatment: the first order and the diagonal V(ll) drawn are the same under every one
            data = [(e.package.long_label, e.color, c) for e, _t, c in self._fetch("couplings", variants=[(None, self.settings)])]
            return pplots.build_coupling_figure(data, channels, log=self.log, figsize=figsize)
        if view == 1:
            return pplots.build_spectral_figure(self._drawn("spectral"), channels, self.settings.sigma, log=self.log,
                                                zero_point=self.settings.zero_point, figsize=figsize)
        if view == 2:
            entry = self._map_entry()
            try:
                maps = entry.session.get("spectral_map", self.settings, executor=self.app.executor)
            except RuntimeError as exc:
                return message_figure(f"{entry.package.long_label}: {exc}", figsize=figsize or (8, 5))
            if maps is None:
                return message_figure(f"Computing the 2D spectral density of {entry.package.long_label}…",
                                      figsize=figsize or (8, 5))
            label = entry.package.long_label + (f", {self.settings.pairs}" if len(self.pair_modes) > 1 else "")
            return pplots.build_map_figure(label, maps, channels, self.settings.sigma,
                                           zero_point=self.settings.zero_point, figsize=figsize)
        if view == 3:
            processes = {name: PROCESSES[name] for name in PROCESSES if name in self.processes}
            return pplots.build_rates_figure(self._drawn("rates"), channels, processes, figsize=figsize,
                                             mirror=bool(self.settings.b_field_mt),
                                             experiment=self._experiment_rates(channels))
        if view == 4:
            return pplots.build_t1_figure(self._drawn("t1", self.t1_state), ratio=self.ratio,
                                          experiment=self._experiment_t1(), figsize=figsize)
        t1 = {(e.package.key, treatment): result for e, treatment, result in self._fetch("t1", self.t1_state)}
        return pplots.build_t2_figure(
            [(e.package.long_label, e.color, (t2[0], t1.get((e.package.key, treatment))), treatment)
             for e, treatment, t2 in self._fetch("t2", self.t2_coherence)], relaxation=self.t2_relaxation,
            figsize=figsize)

    def _needs(self, view: int) -> list[tuple]:
        """(session, settings, kind, args) of the results a view draws."""
        if not self.shown:
            return []
        if view == 2:
            return [(self._map_entry().session, self.settings, "spectral_map", ())]
        kind, args = {0: ("couplings", ()), 1: ("spectral", ()), 3: ("rates", ()), 4: ("t1", (self.t1_state,)),
                      5: ("t2", (self.t2_coherence,))}[view]
        variants = [(None, self.settings)] if view == 0 else self._variants()  # couplings: one treatment (_figure)
        needs = [(e.session, settings, kind, args) for e in self.shown for _name, settings in variants]
        if view == 5:  # T1 for T2 / T1; the rates for D(T) in the report and Details (T2 reads them in the worker)
            needs += [(e.session, settings, k, a) for e in self.shown for _name, settings in variants
                      for k, a in (("t1", (self.t1_state,)), ("rates", ()))]
        return needs

    def _map_entry(self) -> Entry:
        """The entry the 2D map draws: the chosen one, else (it is hidden) the first shown entry."""
        entry = self.entries[min(self.map_entry, len(self.entries) - 1)]
        return self.shown[0] if entry.hidden and self.shown else entry

    def _signature(self, needs) -> tuple:
        return tuple(session.status(kind, settings, *args) for session, settings, kind, args in needs)

    def _report_signature(self) -> tuple:
        needs = [(e.session, settings, k, a) for e in self.shown for _name, settings in self._variants()
                 for k, a in (("couplings", ()), ("rates", ()), ("t1", (self.t1_state,)), ("t2", (self.t2_coherence,)))]
        return (self._signature(needs), tuple(len(self._errors(e)) for e in self.shown),
                tuple(e.package.key for e in self.shown), self.settings.rate_key(), tuple(self.pair_modes),
                self.t1_state, self.t2_coherence)

    def render_current(self) -> None:
        """Draw the current view when what it shows changed: new inputs, or one of its results became ready
        or failed. Polls while results are computed redraw nothing until one arrives (no flicker)."""
        view = self.nested.index("current")
        needs = self._needs(view)
        for session, settings, kind, args in needs:  # queue what is missing (the worker process computes it)
            if session.status(kind, settings, *args) == "missing":
                try:
                    session.get(kind, settings, *args, executor=self.app.executor)
                except RuntimeError:
                    pass
        key = (self._view_key(view), self._signature(needs))
        if key != self._last_keys[view]:
            self.app.set_busy(True)
            try:
                self.hosts[view].set_figure(self._figure(view))
            finally:
                self.app.set_busy(False)
            self._last_keys[view] = key
        self.update_entry_tree()
        self._show_ipr_count()  # results may have arrived
        report_key = self._report_signature()
        if report_key != getattr(self, "_last_report", None):
            self._last_report = report_key
            self.update_report()
        self.app.set_status(self.status_text())
        # What was drawn still waits for a result (pending, or 'missing' again after the worker died): poll
        # even when the job finished meanwhile (while the figure was built), else nothing redraws it.
        unsettled = any(status in ("pending", "missing") for status in key[1]) or "pending" in report_key[0]
        self._schedule_poll(force=unsettled)

    def _schedule_poll(self, *, force: bool = False) -> None:
        if self._poll_after is not None:
            try:
                self.after_cancel(self._poll_after)
            except tk.TclError:
                pass
            self._poll_after = None
        if force or self._pending():
            self._poll_after = self.after(_POLL_MS, self._poll)

    def _poll(self) -> None:
        self._poll_after = None
        if not self.winfo_exists():
            return
        if self.app.active_tab is self:
            self.render_current()
        elif self._pending():
            self._schedule_poll()

    def status_text(self) -> str:
        busy = [e.package.label for e in self.entries if e.session.busy()]
        failed = [e.package.label for e in self.entries if self._errors(e)]
        bits = [self.title, f"{len(self.entries)} entr{'y' if len(self.entries) == 1 else 'ies'}",
                VIEWS[self.nested.index("current")]]
        if busy:
            bits.append("computing: " + ", ".join(busy))
        if failed:
            bits.append(f"{len(failed)} failed (see Details)")
        return "  |  ".join(bits)

    def canonical_figure(self, paper: bool = False) -> Figure:
        """The current view rebuilt for a file: Matplotlib's defaults (the CLI's look), or with ``paper`` the
        paper style and width (spinlabs.figure_style)."""
        if paper:
            with paper_style():
                figure = self._figure(self.nested.index("current"), canonical=True)
                to_paper_layout(figure)
                return figure
        with matplotlib.rc_context(matplotlib.rcParamsDefault):
            return self._figure(self.nested.index("current"), canonical=True)

    def visible_figure(self) -> Figure | None:
        return self.hosts[self.nested.index("current")].figure

    def save_stem(self) -> str:
        return _safe_name(f"{self.title}_{VIEWS[self.nested.index('current')]}")

    # -- report -----------------------------------------------------------------------------------------

    def report(self) -> ReportData:
        columns = [("entry", "Entry", 190), ("spin", "S", 40), ("modes", "Modes", 55), ("direct", "Direct", 70)]
        columns += [(f"t1_{t:g}", f"T1 {t:g} K (s)", 90) for t in QUOTE_T]
        columns += [(f"t2_{t:g}", f"T2 {t:g} K (s)", 90) for t in QUOTE_T]
        columns += [(f"dD_{t:g}", f"D({t:g} K) − D(0) (MHz)", 125) for t in QUOTE_T]
        columns += [(f"{c}_{t:g}", f"Δ{c[1]} rate {t:g} K (1/s)", 115) for c in ("d1", "d2") for t in QUOTE_T]
        # only what is already computed: the report never queues work of other views. One row per entry and
        # ticked pair treatment, keyed (package key, treatment)
        peek = lambda kind, *args: {  # noqa: E731
            (e.package.key, name): v for e in self.shown for name, settings in self._variants()
            if (v := e.session.peek(kind, settings, *args)) is not None
        }
        couplings, rates, t1 = peek("couplings"), peek("rates"), peek("t1", self.t1_state)
        t2 = peek("t2", self.t2_coherence)
        rows = []
        for entry, name in [(e, name) for e in self.shown for name, _settings in self._variants()]:
            key = (entry.package.key, name)
            row = {"entry": entry.package.long_label + (f", {name}" if name else "")}
            c, r = couplings.get(key), rates.get(key)
            if c is not None:
                row["spin"] = f"{c.spin:g}"
                row["modes"] = str(len(c.frequencies))
            if r is not None:
                row["direct"] = r.direct
                total = r.total(PROCESSES["total"])
                for channel in ("d1", "d2"):
                    series = total[rate_direction(r.spin, channel)]
                    for t in QUOTE_T:
                        row[f"{channel}_{t:g}"] = _at(r.temperatures, series, t)
            if key in t1:
                temps, values, _state = t1[key]
                for t in QUOTE_T:
                    row[f"t1_{t:g}"] = _at(temps, values, t)
            if key in t2:
                series, _shift = t2[key]
                for t in QUOTE_T:
                    row[f"t2_{t:g}"] = _at(series.temperatures, series.t2, t)
            if r is not None and r.d_shift_mhz is not None:
                for t in QUOTE_T:
                    row[f"dD_{t:g}"] = _at(r.temperatures, r.d_shift_mhz, t)
            rows.append(row)
        return ReportData(columns, rows, self._details(couplings, rates, t2))

    def _details(self, couplings, rates, t2=None) -> str:
        s = self.settings
        hidden = len(self.entries) - len(self.shown)
        lines = [f"{self.title}: {len(self.entries)} entries" + (f" ({hidden} hidden)" if hidden else "")
                 + f"; view {VIEWS[self.nested.index('current')]}",
                 f"settings: pairs {', '.join(self.pair_modes)}, mirror projection {'on' if s.mirror_projection else 'off'}, direct "
                 f"{s.direct}, σ {s.sigma:g} meV, T {s.t_min:g}-{s.t_max:g} K step {s.t_step:g}, "
                 f"B {s.b_field_mt:g} mT (axial)"
                 + ("" if s.zero_point else "; spectra per normal coordinate (√(ħ/2ω) taken out)"),
                 "rates: Δ1 = m_s S → S−1, Δ2 = S → S−2 (equal to their reverse transitions at these "
                 "temperatures, and without a field to their −S mirrors); T1 from direct + two-phonon (production)"]
        for entry in self.shown:
            key = entry.package.key
            lines.append("")
            lines.append(f"{entry.package.long_label}: {entry.package.path}")
            names = [name for name, _settings in self._variants()]
            c = next((couplings[(key, n)] for n in names if (key, n) in couplings), None)
            if c is not None:
                lines.append(f"  {c.convention}; phonon {c.phonon_file}")
            for name in names:
                r = rates.get((key, name))
                if r is not None:
                    lines.append(f"  {name + ': ' if name else ''}D = {r.zfs_mev * 241798.9242:.1f} MHz, S = {r.spin:g}")
                    lines.extend(f"  warning: {w}" for w in r.warnings)
                    lines.extend(f"  {line}" for line in _t2_details(r, (t2 or {}).get((key, name))))
            if entry.session.busy():
                lines.append("  computing…")
            lines.extend(f"  error: {e}" for e in self._errors(entry))
        series = self.experiment_series()
        if series:
            shown = {s.key for s in self._shown_experiment()}
            lines += ["", "experiment (Rates: Ω = m_s 1 → 0 with Δ1, γ = 1 → −1 with Δ2; T1: measured T1 / 1/T1 for "
                      "the lowest |m_s|, and T1 of the chosen state solved from each source's Ω and γ):"]
            for s in series:
                span = f"{s.x.min():g}-{s.x.max():g} K" if len(s.x) else "no points"
                lines.append(f"  {'on ' if s.key in shown else 'off'} {s.defect}: {s.legend} ({s.kind}, "
                             f"{len(s.x)} points, {span})")
        for defect, error in self._experiment_errors.items():
            lines.append(f"  experiment of {defect} not read: {error}")
        return "\n".join(lines)

    def update_report(self) -> None:
        self.app.set_report(self.report())

    # -- persistence ------------------------------------------------------------------------------------

    def state(self) -> dict:
        return {
            "key": self.key, "title": self.title, "entries": [str(e.package.path) for e in self.entries],
            "colors": [e.color for e in self.entries], "hidden": [str(e.package.path) for e in self.entries if e.hidden],
            "settings": self.settings.to_dict(), "pair_modes": list(self.pair_modes), "channels": sorted(self.channels),
            "log": self.log, "processes": sorted(self.processes), "t1_state": self.t1_state,
            "t2_coherence": self.t2_coherence, "t2_relaxation": self.t2_relaxation, "ratio": self.ratio,
            "map_entry": self.map_entry, "map_key": self.map_key, "show_experiment": self.show_experiment,
            "experiment_off": sorted(self.experiment_off), "experiment_open": sorted(self.experiment_open),
            "entry_groups_closed": sorted(self.entry_groups_closed),
            "view": self.nested.index("current"),
        }

    def apply_state(self, state: dict) -> None:
        self.settings = Settings.from_dict(state.get("settings"))
        self.pair_modes = pair_modes_ticked(state.get("pair_modes") or [self.settings.pairs])
        self.settings = replace(self.settings, pairs=self.pair_modes[0])
        self.channels = set(state.get("channels") or self.channels) & set(CHANNELS)
        self.log = bool(state.get("log", True))
        self.processes = set(state.get("processes") or self.processes) & set(PROCESSES)
        self.t1_state = state.get("t1_state") if state.get("t1_state") in T1_STATES else T1_STATES[0]
        self.t2_coherence = (state.get("t2_coherence") if state.get("t2_coherence") in T2_COHERENCES
                             else T2_COHERENCES[0])
        self.ratio = bool(state.get("ratio", False))
        self.t2_relaxation = bool(state.get("t2_relaxation", False))
        self.map_key = state.get("map_key")  # older sessions saved an index: resolved below
        saved_index = int(state.get("map_entry") or 0)
        self.show_experiment = bool(state.get("show_experiment", True))
        if "experiment_off" in state:
            self.experiment_off = {str(k) for k in state.get("experiment_off") or []}
        self.experiment_open = {str(d) for d in state.get("experiment_open") or []}
        self.entry_groups_closed = {str(g) for g in state.get("entry_groups_closed") or []}
        packages = []
        colors = list(state.get("colors") or [])
        for index, path in enumerate(state.get("entries") or []):
            try:
                packages.append((package_for_path(Path(path)), colors[index] if index < len(colors) else None))
            except Exception:  # noqa: BLE001 -- a package that is gone is left out
                continue
        known = {e.package.key for e in self.entries}
        for package, color in packages:
            if package.key not in known:
                used = {e.color for e in self.entries}
                color = color if isinstance(color, str) and color not in used else self._free_color()
                self.entries.append(Entry(package, self.app.production_session(package), color))
                known.add(package.key)
        self.entries = schemes_together(self.entries, lambda e: entry_scheme(e.package))
        hidden = {str(p) for p in state.get("hidden") or []}
        for entry in self.entries:
            entry.hidden = str(entry.package.path) in hidden
        if self.map_key not in known and self.entries:
            self.map_key = self.entries[min(saved_index, len(self.entries) - 1)].package.key
        view = int(state.get("view") or 0)
        if 0 <= view < len(VIEWS):
            self.nested.select(view)

    def destroy(self):
        if self._poll_after is not None:
            try:
                self.after_cancel(self._poll_after)
            except tk.TclError:
                pass
        for host in self.hosts:
            if host.figure is not None:
                plt.close(host.figure)
                host.figure = None
        self.controls.destroy()
        super().destroy()


def _t2_details(rates, t2) -> list[str]:
    """Details lines of T2 (when computed): its relaxation and pure dephasing at the quoted temperatures with the
    zero-gap pairs' share, and D(T) - D(0) with its zero-point part and the modes it leaves out."""
    lines = []
    if t2 is not None:
        lines.append(_t2_line(rates.spin, t2[0]))
    if rates.d_shift_mhz is not None:
        unsigned = f"; {rates.d_unsigned} modes without a sign left out" if rates.d_unsigned else ""
        lines.append("D(T) − D(0) from the diagonal V₂ of Δ0 (signed from the second-derivative tensors): "
                     + ", ".join(f"{t:g} K {_at(rates.temperatures, rates.d_shift_mhz, t)} MHz" for t in QUOTE_T)
                     + f"; zero-point part {rates.d_zero_point_mhz:.3g} MHz (in D(0)){unsigned}")
    return lines


def _t2_line(spin: float, series) -> str:
    import numpy as np

    from spinlabs.spin import fz

    hi, lo = series.levels
    head = f"T2 of m_s {hi:g} ↔ {lo:g}: "
    if fz(spin, hi) == fz(spin, lo):
        return head + "relaxation only (the Δ0 coupling moves both levels alike: no pure dephasing); " + "; ".join(
            f"{t:g} K {_at(series.temperatures, series.relaxation, t)}/s" for t in QUOTE_T)
    parts = []
    for t in QUOTE_T:
        found = np.flatnonzero(np.isclose(series.temperatures, t))
        if not len(found):
            continue
        i = found[0]
        phi, zero_gap, relax = series.dephasing[i], series.dephasing_zero_gap[i], series.relaxation[i]
        if series.zero_gap_kept:
            share = f"zero-gap pairs {zero_gap / phi:.0%} of it" if phi > 0 else "none"
        else:
            share = f"zero-gap pairs left out: would add {zero_gap:.3g}/s"
        parts.append(f"{t:g} K: relaxation {relax:.3g}/s, pure dephasing {phi:.3g}/s ({share})")
    return head + "; ".join(parts)


def _at(temps, values, t: float) -> str:
    import numpy as np

    idx = np.flatnonzero(np.isclose(temps, t))
    return _fmt(float(values[idx[0]])) if len(idx) else "—"
