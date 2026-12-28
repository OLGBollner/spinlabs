"""Temperature tab: which phonons drive the two-phonon spin relaxation of production packages at a temperature.

One tab holds one or more packages (entries, one colour each: the comparisons' entry colours), so schemes (AO, UO,
FD) or cells can be compared at the same temperature. A slider sets T. The top panels show, per spin-flip channel
(Delta1, Delta2: the transitions of rate_direction), each entry's two-phonon rate integrand at T,
4 pi / hbar F J2(w, w - gap) n(w) (n(w - gap) + 1) (TransitionRate.two_phonon_integrand on the line of
TransitionRate.get_line_spectral_density, the production input of the rate), with its cumulative share of the rate
from the phonons below each energy (dashed) and, optionally, J2 itself (dotted). The integrand summed over the
grid is the production two-phonon rate at T exactly. Every entry is drawn on one scale, so the panels compare
magnitudes as well as shapes. The bottom panels show the rates of the two channels (direct + two-phonon, the
production processes) and T1 (or T1 relative to the first entry, or its local power-law exponent
-d ln T1 / d ln T) against temperature, with T marked.

Everything is computed by the app's ProductionSession of each package (cached with the comparisons'), with the
production settings and the pair treatment chosen here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import tkinter as tk
from tkinter import ttk

import matplotlib
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from spinlabs import pipeline
from spinlabs.figure_style import paper_style, to_paper_layout
from spinlabs.gui.production import PAIR_TREATMENTS, T1_STATES, Settings
from spinlabs.gui.production_plots import entry_color
from spinlabs.gui.widgets import FigureHost, ReportData, ScrollableFrame, _safe_name
from spinlabs.transition_rate import TransitionRate

CHANNELS = {"d1": r"$\Delta 1$", "d2": r"$\Delta 2$"}
CHANNEL_STYLE = {"d1": "-", "d2": "--"}  # the rate panel: Delta1 solid, Delta2 dashed
POLL_MS = 400
SLIDE_MS = 30  # redraw at most this often while the slider moves
ONSET = 1e-3  # the energy axis starts where J2 first exceeds this fraction of its peak
SCALES = {"each": "Each T: the largest integrand at T", "fixed": "Fixed: the largest at the hottest T"}
T_MAX = 1000.0  # K: the default upper end of the slider and of the rates (beyond the comparisons' 600 K)
T1_VIEWS = {"t1": "T1", "ratio": "T1 / T1 of the first entry", "exponent": "Local exponent −d ln T1 / d ln T"}


def _cumulative_share(integrand: np.ndarray) -> np.ndarray:
    total = float(integrand.sum())
    return np.cumsum(integrand) / total if total > 0 else np.zeros_like(integrand)


def _energy_below(share: np.ndarray, omega: np.ndarray, fraction: float) -> float:
    """The energy below which ``fraction`` of the rate comes (NaN for a zero rate)."""
    if not share.size or share[-1] <= 0:
        return float("nan")
    return float(np.interp(fraction, share, omega))


def local_exponent(temperatures: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """-d ln T1 / d ln T: n where T1 ~ T^-n locally (NaN where T1 is not positive)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(t1 > 0, np.log(t1), np.nan)
        return -np.gradient(y, np.log(temperatures))


@dataclass
class Entry:
    path: str
    label: str
    color: str
    data: dict | None = None  # {"lines", "rates", "t1"} once computed
    problem: str | None = None


class ThermalTab(ttk.Frame):
    """Production packages' two-phonon integrands against temperature (state: the packages, T and the options)."""

    def __init__(self, master, app, key: str, title: str, state: dict):
        super().__init__(master, style="Card.TFrame")
        self.app, self.key, self.title = app, key, title
        pairs = state.get("pairs")
        self.settings = Settings(pairs=pairs) if pairs in PAIR_TREATMENTS else Settings()
        try:
            self.settings = replace(self.settings, t_max=float(state.get("t_max", T_MAX)))
        except (TypeError, ValueError):
            self.settings = replace(self.settings, t_max=T_MAX)
        temps = self.settings.temperatures
        self.temperature = float(np.clip(float(state.get("temperature", 300.0)), temps[0], temps[-1]))
        self.scale = state.get("scale") if state.get("scale") in SCALES else "each"
        self.t1_state = state.get("t1_state") if state.get("t1_state") in T1_STATES else T1_STATES[0]
        self.t1_view = state.get("t1_view") if state.get("t1_view") in T1_VIEWS else "t1"
        self.show_j2 = bool(state.get("show_j2", True))
        paths = state.get("paths") or ([state["path"]] if state.get("path") else [])
        self.entries: list[Entry] = []
        self._poll: str | None = None
        self._slide: str | None = None
        self._artists: dict = {}
        self._build()
        for path in paths:
            self._add_path(str(path))
        self._refresh_entries()
        self._load()

    # -- widgets ----------------------------------------------------------------------------------------

    def _build(self) -> None:
        self.host = FigureHost(self)
        self.host.pack(fill=tk.BOTH, expand=True)
        self.controls = ttk.Frame(self.app.view_tab, style="Card.TFrame")
        scroll = ScrollableFrame(self.controls, palette=self.app.palette)
        scroll.pack(fill=tk.BOTH, expand=True)
        body, tip = scroll.content, self.app._tip

        box = ttk.LabelFrame(body, text="Packages")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.entry_tree = ttk.Treeview(box, columns=("status",), show=("tree", "headings"), height=5,
                                       selectmode="extended")
        self.entry_tree.heading("#0", text="Package")
        self.entry_tree.heading("status", text="Status")
        self.entry_tree.column("#0", width=190, anchor=tk.W)
        self.entry_tree.column("status", width=80, anchor=tk.W)
        self.entry_tree.pack(fill=tk.X, padx=4, pady=4)
        tip(self.entry_tree, "The packages of this tab, one colour each; the first is the reference of the T1 ratio.")
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=4, pady=(0, 4))
        add = ttk.Button(row, text="Add selected", command=self.add_selected)
        add.pack(side=tk.LEFT, expand=True, fill=tk.X)
        tip(add, "Add the production packages selected in the Data tab.")
        remove = ttk.Button(row, text="Remove", command=self.remove_selected)
        remove.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
        tip(remove, "Remove the packages selected in the list above.")

        box = ttk.LabelFrame(body, text="Temperature")
        box.pack(fill=tk.X, padx=6, pady=4)
        temps = self.settings.temperatures
        self.t_var = tk.DoubleVar(value=self.temperature)
        self.slider = ttk.Scale(box, from_=float(temps[0]), to=float(temps[-1]), variable=self.t_var,
                                orient=tk.HORIZONTAL, command=lambda _v: self._slid())
        self.slider.pack(fill=tk.X, padx=4, pady=(6, 2))
        tip(self.slider, "The temperature of the top panels and of the marks below. It moves in the rates' "
                         f"temperature steps ({self.settings.t_step:g} K).")
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=4, pady=(0, 6))
        ttk.Label(row, text="T (K)", style="CardMuted.TLabel").pack(side=tk.LEFT)
        self.t_text = tk.StringVar(value=f"{self.temperature:g}")
        entry = ttk.Entry(row, textvariable=self.t_text, width=8)
        entry.pack(side=tk.LEFT, padx=4)
        entry.bind("<Return>", lambda _e: self._typed())
        entry.bind("<FocusOut>", lambda _e: self._typed())
        tip(entry, "Type a temperature and press Enter (rounded to the rates' temperature steps).")
        ttk.Label(row, text="up to (K)", style="CardMuted.TLabel").pack(side=tk.LEFT, padx=(8, 0))
        self.t_max_text = tk.StringVar(value=f"{self.settings.t_max:g}")
        top = ttk.Entry(row, textvariable=self.t_max_text, width=7)
        top.pack(side=tk.LEFT, padx=4)
        top.bind("<Return>", lambda _e: self._t_max_typed())
        tip(top, "The highest temperature of the slider and of the rates and T1 (press Enter: computed again up "
                 "to it, then cached).")

        box = ttk.LabelFrame(body, text="Display")
        box.pack(fill=tk.X, padx=6, pady=4)
        ttk.Label(box, text="Integrand scale", style="CardMuted.TLabel").pack(anchor=tk.W, padx=4, pady=(4, 0))
        self.scale_var = tk.StringVar(value=self.scale)
        for value, text in SCALES.items():
            ttk.Radiobutton(box, text=text, value=value, variable=self.scale_var,
                            command=self._display_changed).pack(anchor=tk.W, padx=8)
        tip(box, "Every package on one scale. Each T: the largest integrand at T, to see which phonons carry the "
                 "rate at T and how the packages differ there. Fixed: the largest at the hottest temperature, so "
                 "the peaks grow in as T rises.")
        self.j2_var = tk.BooleanVar(value=self.show_j2)
        check = ttk.Checkbutton(box, text="J2 on the line (dotted)", variable=self.j2_var,
                                command=self._display_changed)
        check.pack(anchor=tk.W, padx=8, pady=(4, 0))
        tip(check, "J2 itself, the temperature-independent spectral function the integrand weighs, on one scale "
                   "for every package.")
        ttk.Label(box, text="Lower right panel", style="CardMuted.TLabel").pack(anchor=tk.W, padx=4, pady=(6, 0))
        self.view_var = tk.StringVar(value=T1_VIEWS[self.t1_view])
        combo = ttk.Combobox(box, textvariable=self.view_var, values=list(T1_VIEWS.values()), state="readonly")
        combo.pack(fill=tk.X, padx=4)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._display_changed())
        tip(combo, "T1; T1 over that of the first package; or the local exponent n of T1 ~ T^-n (2 for a "
                   "Raman rate in its high-temperature limit, larger while phonons are freezing out).")
        ttk.Label(box, text="T1 initial state", style="CardMuted.TLabel").pack(anchor=tk.W, padx=4, pady=(6, 0))
        self.t1_var = tk.StringVar(value=self.t1_state)
        combo = ttk.Combobox(box, textvariable=self.t1_var, values=T1_STATES, state="readonly", width=18)
        combo.pack(fill=tk.X, padx=4, pady=(0, 6))
        combo.bind("<<ComboboxSelected>>", lambda _e: self._t1_state_changed())
        tip(combo, "The level T1 starts from (as in the comparisons' T1 view).")

        box = ttk.LabelFrame(body, text="Couplings")
        box.pack(fill=tk.X, padx=6, pady=4)
        ttk.Label(box, text="Pair treatment", style="CardMuted.TLabel").pack(anchor=tk.W, padx=4, pady=(4, 0))
        self.pairs_var = tk.StringVar(value=self.settings.pairs)
        combo = ttk.Combobox(box, textvariable=self.pairs_var, values=PAIR_TREATMENTS, state="readonly", width=18)
        combo.pack(fill=tk.X, padx=4, pady=(0, 6))
        combo.bind("<<ComboboxSelected>>", lambda _e: self._pairs_changed())
        tip(combo, "The second-order pair treatment of the couplings (the comparisons' setting); the other "
                   "settings are the production ones.")
        self.info_label = ttk.Label(body, text="", wraplength=300, style="CardMuted.TLabel", justify=tk.LEFT)
        self.info_label.pack(fill=tk.X, padx=8, pady=6)

    # -- entries ----------------------------------------------------------------------------------------

    def _add_path(self, path: str) -> bool:
        if any(e.path == path for e in self.entries):
            return False
        package = self.app.production_package_at(path)
        used = {e.color for e in self.entries}
        index = 0
        while entry_color(index) in used and index < 10:
            index += 1
        label = package.label if package is not None and hasattr(package, "label") else path.rsplit("/", 1)[-1]
        self.entries.append(Entry(path, label, entry_color(index)))
        return True

    def add_packages(self, packages) -> None:
        added = [self._add_path(str(p.path)) for p in packages]
        if any(added):
            self._refresh_entries()
            self._load()
            self.app._save_state()

    def add_selected(self) -> None:
        self.add_packages(self.app._selected_production())

    def remove_selected(self) -> None:
        chosen = {int(i) for i in self.entry_tree.selection()}
        if not chosen:
            return
        self.entries = [e for k, e in enumerate(self.entries) if k not in chosen]
        self._refresh_entries()
        self._artists = {}
        self._load()
        self.app._save_state()

    def _refresh_entries(self) -> None:
        tree = self.entry_tree
        tree.delete(*tree.get_children())
        for k, e in enumerate(self.entries):
            status = "ready" if e.data is not None else ("failed" if e.problem else "computing")
            tree.tag_configure(f"c{k}", foreground=e.color)
            tree.insert("", tk.END, iid=str(k), text=f"■ {e.label}", values=(status,), tags=(f"c{k}",))

    # -- data -------------------------------------------------------------------------------------------

    def _load(self) -> None:
        """Fetch each entry's lines, rates and T1 from its session (queued on the app's worker, then polled)."""
        self._poll = None
        executor = getattr(self.app, "executor", None)
        waiting = False
        for e in self.entries:
            if e.data is not None or e.problem:
                continue
            try:
                package = self.app.production_package_at(e.path)
                session = None if package is None else self.app.production_session(package)
            except Exception as exc:  # noqa: BLE001 -- shown in the list
                e.problem = f"{type(exc).__name__}: {exc}"
                continue
            if session is None:
                e.problem = "not a registered production package"
                continue
            try:
                got = {kind: session.get(kind, self.settings, *args, executor=executor)
                       for kind, args in (("lines", ()), ("rates", ()), ("t1", (self.t1_state,)))}
            except RuntimeError as exc:
                e.problem = str(exc)
                continue
            if any(v is None for v in got.values()):
                waiting = True
            elif not got["lines"]:
                e.problem = "no second-order couplings: no two-phonon rate"
            else:
                e.data = got
        self._refresh_entries()
        if waiting:
            self._poll = self.after(POLL_MS, self._load)
        ready = self._ready()
        if not ready:
            problems = "; ".join(f"{e.label}: {e.problem}" for e in self.entries if e.problem)
            text = ("Computing the couplings, rates and spectral lines (cached once done)…" if waiting else
                    problems or "Add production packages: select them in the Data tab and press Add selected.")
            self._show_message(text)
            return
        if not waiting or not self._artists:
            self._draw_full()

    def _ready(self) -> list[Entry]:
        return [e for e in self.entries if e.data is not None]

    # -- events -----------------------------------------------------------------------------------------

    def _snap(self, value: float) -> float:
        temps = self.settings.temperatures
        return float(temps[int(np.argmin(np.abs(temps - value)))])

    def _slid(self) -> None:
        value = self._snap(float(self.t_var.get()))
        if value == self.temperature:
            return
        self.temperature = value
        self.t_text.set(f"{value:g}")
        if self._slide is None:
            self._slide = self.after(SLIDE_MS, self._slide_done)

    def _slide_done(self) -> None:
        self._slide = None
        self._update()

    def _typed(self) -> None:
        try:
            value = float(self.t_text.get())
        except ValueError:
            self.t_text.set(f"{self.temperature:g}")
            return
        temps = self.settings.temperatures
        self.temperature = self._snap(float(np.clip(value, temps[0], temps[-1])))
        self.t_text.set(f"{self.temperature:g}")
        self.t_var.set(self.temperature)
        self._update()
        self.app._save_state()

    def _t_max_typed(self) -> None:
        try:
            value = float(self.t_max_text.get())
            settings = replace(self.settings, t_max=value)
        except ValueError:
            self.t_max_text.set(f"{self.settings.t_max:g}")
            return
        if value == self.settings.t_max:
            return
        self.settings = settings
        temps = settings.temperatures
        self.slider.configure(to=float(temps[-1]))
        self.temperature = self._snap(min(self.temperature, float(temps[-1])))
        self.t_var.set(self.temperature)
        self.t_text.set(f"{self.temperature:g}")
        self._recompute()

    def _display_changed(self) -> None:
        self.scale = self.scale_var.get()
        self.show_j2 = bool(self.j2_var.get())
        names = {text: key for key, text in T1_VIEWS.items()}
        self.t1_view = names.get(self.view_var.get(), "t1")
        if self._ready():
            self._draw_full()
        self.app._save_state()

    def _recompute(self) -> None:
        for e in self.entries:
            e.data, e.problem = None, None
        self._artists = {}
        self._load()
        self.app._save_state()

    def _t1_state_changed(self) -> None:
        if self.t1_var.get() != self.t1_state:
            self.t1_state = self.t1_var.get()
            self._recompute()

    def _pairs_changed(self) -> None:
        pairs = self.pairs_var.get()
        if pairs != self.settings.pairs:
            self.settings = replace(self.settings, pairs=pairs)
            self._recompute()

    # -- drawing ----------------------------------------------------------------------------------------

    def _show_message(self, text: str | None) -> None:
        figure = Figure()
        figure.text(0.5, 0.5, text or "", ha="center", va="center", wrap=True, color="#666666")
        self._artists = {}
        self.host.set_figure(figure)
        self.info_label.configure(text=text or "")
        self._report()

    def _at(self, entry: Entry, T: float) -> dict:
        """Per channel at T: (omega, integrand, cumulative share, two-phonon rate, direction)."""
        out = {}
        for ch, (om, J, gap, F, direction) in entry.data["lines"].items():
            integrand = TransitionRate.two_phonon_integrand(om, J, gap, T, F)
            out[ch] = (om, integrand, _cumulative_share(integrand), float(integrand.sum() * (om[1] - om[0])),
                       direction)
        return out

    def _t1_panel(self, entry: Entry, reference: Entry) -> tuple[np.ndarray, np.ndarray]:
        temps, t1, _state = entry.data["t1"]
        if self.t1_view == "ratio":
            ref_t, ref = reference.data["t1"][:2]
            return temps, t1 / np.interp(temps, ref_t, ref)
        if self.t1_view == "exponent":
            return temps, local_exponent(temps, t1)
        return temps, t1

    def _figure(self, figure: Figure) -> dict:
        """Draw the four panels at the current T on ``figure``; returns the artists that move with T."""
        ready, T = self._ready(), self.temperature
        grid = figure.add_gridspec(2, 2, hspace=0.45, wspace=0.28, top=0.86, bottom=0.08, left=0.08, right=0.97)
        top = {"d1": figure.add_subplot(grid[0, 0]), "d2": figure.add_subplot(grid[0, 1])}
        ax_rate, ax_t1 = figure.add_subplot(grid[1, 0]), figure.add_subplot(grid[1, 1])
        a = {"top": top, "fills": {}, "lines": {}, "share": {}, "rate_marks": {}, "t1_marks": {}}
        hottest = float(self.settings.temperatures[-1])
        a["peak"] = {}  # per channel: the largest integrand of any entry at the hottest temperature ("fixed" scale)
        for ch in CHANNELS:
            peaks = [float(np.max(TransitionRate.two_phonon_integrand(om, J, gap, hottest, F)))
                     for e in ready if ch in e.data["lines"] for om, J, gap, F, _d in [e.data["lines"][ch]]]
            if peaks:
                a["peak"][ch] = max(peaks)
        for ch, ax in top.items():
            have = [e for e in ready if ch in e.data["lines"]]
            if not have:
                ax.set_axis_off()
                continue
            j2_max = max(float(e.data["lines"][ch][1].max()) for e in have)
            lo, hi = np.inf, 0.0
            for e in have:
                om, J, *_rest = e.data["lines"][ch]
                on = np.flatnonzero(J > ONSET * J.max())
                if on.size:
                    lo, hi = min(lo, float(om[on[0]])), max(hi, float(om[on[-1]]))
                if self.show_j2:
                    ax.plot(om, J / j2_max, color=e.color, lw=0.8, ls=":", alpha=0.8)
                a["lines"][(e.path, ch)], = ax.plot(om, np.zeros_like(om), color=e.color, lw=1.5)
                a["share"][(e.path, ch)], = ax.plot(om, np.zeros_like(om), color=e.color, lw=1.0, ls="--")
            ax.set_xlim(max(0.0, 10.0 * np.floor((lo - 5.0) / 10.0)) if np.isfinite(lo) else 0.0, hi + 5.0)
            ax.set_ylim(0, 1.08)
            ax.set_xlabel(r"$\hbar\omega$ (meV)")
        top["d1"].set_ylabel("share of the largest / of the rate")
        handles = [Patch(color=e.color, label=e.label) for e in ready]
        handles += [Line2D([], [], color="#444444", lw=1.5, label=r"integrand at $T$"),
                    Line2D([], [], color="#444444", lw=1.0, ls="--", label="cumulative share")]
        if self.show_j2:
            handles.append(Line2D([], [], color="#444444", lw=0.8, ls=":", label=r"$J^{(2)}$ on the line"))
        figure.legend(handles=handles, loc="upper center", ncol=min(len(handles), 6), fontsize="small",
                      frameon=False, bbox_to_anchor=(0.5, 1.0))

        processes = pipeline.PRODUCTION_PROCESSES
        for e in ready:
            r = e.data["rates"]
            total = r.total(processes)
            for ch, (*_line, direction) in e.data["lines"].items():
                ax_rate.plot(r.temperatures, total[direction], color=e.color, lw=1.3, ls=CHANNEL_STYLE[ch])
                a["rate_marks"][(e.path, ch)], = ax_rate.plot([], [], "o", ms=4.5, color=e.color)
        ax_rate.legend(handles=[Line2D([], [], color="#444444", ls=CHANNEL_STYLE[ch], label=rf"$\Gamma_{{{lab[1:-1]}}}$")
                                for ch, lab in CHANNELS.items()], loc="lower right", fontsize="small")
        ax_rate.set_yscale("log")
        ax_rate.set_xlabel("Temperature (K)")
        ax_rate.set_ylabel("Rate (1/s)")
        peak_rate = max(float(np.nanmax(v)) for e in ready for v in e.data["rates"].total(processes).values())
        ax_rate.set_ylim(bottom=max(peak_rate * 1e-8, 1e-12))

        state = ready[0].data["t1"][2]
        state_text = state.replace("ms_", "m_s=").replace("pm", "±").replace("_2", "/2")
        for e in ready:
            temps, y = self._t1_panel(e, ready[0])
            ax_t1.plot(temps, y, color=e.color, lw=1.3)
            a["t1_marks"][e.path], = ax_t1.plot([], [], "o", ms=4.5, color=e.color)
        ax_t1.set_xlabel("Temperature (K)")
        if self.t1_view == "t1":
            ax_t1.set_yscale("log")
            ax_t1.set_ylabel(f"$T_1$ (${state_text}$) (s)")
            finite = np.concatenate([e.data["t1"][1] for e in ready])
            finite = finite[np.isfinite(finite) & (finite > 0)]
            if finite.size:
                ax_t1.set_ylim(finite.min() / 2, min(finite.max() * 2, finite.min() * 1e12))
        elif self.t1_view == "ratio":
            ax_t1.set_ylabel(f"$T_1$ / $T_1$ of {ready[0].label}")
            ax_t1.axhline(1.0, color="#888888", lw=0.6, ls=":")
        else:
            ax_t1.set_ylabel(rf"$-\mathrm{{d}}\ln T_1/\mathrm{{d}}\ln T$ (${state_text}$)")
            ax_t1.axhline(2.0, color="#888888", lw=0.6, ls=":")
            values = np.concatenate([self._t1_panel(e, ready[0])[1][self._t1_panel(e, ready[0])[0] >= 50]
                                     for e in ready])
            values = values[np.isfinite(values)]
            if values.size:
                ax_t1.set_ylim(0, float(np.percentile(values, 99)) * 1.1)
        a["vlines"] = [ax.axvline(T, color="#888888", lw=0.8, ls=":") for ax in (ax_rate, ax_t1)]
        a["t1_text"] = ax_t1.text(0.98, 0.97, "", transform=ax_t1.transAxes, ha="right", va="top", fontsize="small")
        for k, ax in enumerate((top["d1"], top["d2"], ax_rate, ax_t1)):
            ax.text(-0.02, 1.03, f"({'abcd'[k]})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
        self._move(a)
        return a

    def _move(self, a: dict) -> None:
        """Put the T-dependent parts at the current temperature."""
        ready, T = self._ready(), self.temperature
        now = {e.path: self._at(e, T) for e in ready}
        for ch, ax in a["top"].items():
            have = [e for e in ready if ch in now[e.path]]
            if not have:
                continue
            scale = a["peak"][ch] if self.scale == "fixed" else max(float(now[e.path][ch][1].max()) for e in have)
            for e in have:
                om, integrand, share, _rate, _d = now[e.path][ch]
                y = integrand / scale if scale > 0 else integrand
                a["lines"][(e.path, ch)].set_ydata(y)
                a["share"][(e.path, ch)].set_ydata(share)
                old = a["fills"].pop((e.path, ch), None)
                if old is not None:
                    old.remove()
                a["fills"][(e.path, ch)] = ax.fill_between(om, 0, y, color=e.color, alpha=0.12, lw=0)
            direction = now[have[0].path][ch][4].replace("_to_", " → ")
            ax.set_title(f"{CHANNELS[ch]}, {direction}, two-phonon integrand at {T:g} K", fontsize="medium")
        texts = []
        for e in ready:
            r = e.data["rates"]
            i = int(np.argmin(np.abs(r.temperatures - T)))
            total = r.total(pipeline.PRODUCTION_PROCESSES)
            for ch, (*_rest, direction) in now[e.path].items():
                a["rate_marks"][(e.path, ch)].set_data([T], [total[direction][i]])
            temps, y = self._t1_panel(e, ready[0])
            j = int(np.argmin(np.abs(temps - T)))
            a["t1_marks"][e.path].set_data([T], [y[j]])
            texts.append(f"{e.label}: {y[j]:.3g}")
        for line in a["vlines"]:
            line.set_xdata([T, T])
        a["t1_text"].set_text(f"at {T:g} K\n" + "\n".join(texts))

    def _draw_full(self) -> None:
        figure = Figure()
        self._artists = self._figure(figure)
        self.host.set_figure(figure)
        self._after_draw()

    def _update(self) -> None:
        if not self._ready() or not self._artists:
            return
        self._move(self._artists)
        figure = self.host.figure
        if figure is not None and figure.canvas is not None:
            figure.canvas.draw_idle()
        self._after_draw()

    def _after_draw(self) -> None:
        directs = sorted({e.data["rates"].direct for e in self._ready()})
        self.info_label.configure(text=f"σ = {self.settings.sigma:g} meV, pairs {self.settings.pairs}; rates: "
                                       f"{'/'.join(directs)} direct + two-phonon. Each integrand summed over ħω is "
                                       "that package's two-phonon rate at T.")
        self._report()

    # -- app interface ----------------------------------------------------------------------------------

    def render_current(self) -> None:
        if self._ready() and not self._artists:
            self._draw_full()
        self._report()

    def status_text(self) -> str:
        n = len(self._ready())
        if not self.entries:
            return f"{self.title}: no packages"
        if n < len(self.entries):
            return f"{self.title}: {n} of {len(self.entries)} packages ready"
        return f"{self.title}: T = {self.temperature:g} K"

    def report(self) -> ReportData:
        columns = [("package", "Package", 170), ("channel", "Channel", 60), ("transition", "Transition", 80),
                   ("two", "Two-phonon (1/s)", 115), ("direct", "Direct (1/s)", 100), ("total", "Total (1/s)", 100),
                   ("half", "Half below (meV)", 110), ("most", "90% below (meV)", 110), ("t1", "T1 (s)", 90)]
        rows = []
        for e in self.entries:
            if e.data is None:
                rows.append({"package": e.label, "channel": e.problem or "computing…"})
                continue
            r = e.data["rates"]
            i = int(np.argmin(np.abs(r.temperatures - self.temperature)))
            t1_temps, t1, _state = e.data["t1"]
            t1_now = float(t1[int(np.argmin(np.abs(t1_temps - self.temperature)))])
            for k, (ch, (om, _integrand, share, rate, direction)) in enumerate(self._at(e, self.temperature).items()):
                direct = float(r.rates["first_order"][direction][i])
                rows.append({"package": e.label if k == 0 else "", "channel": {"d1": "Δ1", "d2": "Δ2"}[ch],
                             "transition": direction.replace("_to_", " → "), "two": f"{rate:.4g}",
                             "direct": f"{direct:.4g}", "total": f"{rate + direct:.4g}",
                             "half": f"{_energy_below(share, om, 0.5):.1f}",
                             "most": f"{_energy_below(share, om, 0.9):.1f}",
                             "t1": f"{t1_now:.4g}" if k == 0 else ""})
        details = (f"{self.title} at T = {self.temperature:g} K, pairs {self.settings.pairs}. Two-phonon: the "
                   "integrand of each channel's transition summed over its energy line (the production rate); "
                   "direct: the one-phonon rate at the level splitting; T1 from both.")
        return ReportData(columns, rows, details)

    def _report(self) -> None:
        if self.app.active_tab is self:
            self.app.set_report(self.report())
            self.app.set_status(self.status_text())

    def canonical_figure(self, paper: bool = False) -> Figure:
        """The current view rebuilt for a file (the paper style with ``paper``)."""
        if not self._ready():
            figure = Figure()
            figure.text(0.5, 0.5, "nothing computed yet", ha="center")
            return figure
        if paper:
            with paper_style():
                figure = Figure(figsize=(7.0, 5.2))
                self._figure(figure)
                to_paper_layout(figure, letters=False)  # _figure draws (a)-(d)
                return figure
        with matplotlib.rc_context(matplotlib.rcParamsDefault):
            figure = Figure(figsize=(10.0, 7.0))
            self._figure(figure)
            return figure

    def save_stem(self) -> str:
        return _safe_name(f"{self.title}_{self.temperature:g}K")

    def sync_controls(self) -> None:
        self.t_var.set(self.temperature)
        self.t_text.set(f"{self.temperature:g}")
        self.scale_var.set(self.scale)
        self.j2_var.set(self.show_j2)
        self.view_var.set(T1_VIEWS[self.t1_view])
        self.t1_var.set(self.t1_state)
        self.pairs_var.set(self.settings.pairs)
        self.t_max_text.set(f"{self.settings.t_max:g}")

    def state(self) -> dict:
        return {"key": self.key, "title": self.title, "paths": [e.path for e in self.entries],
                "temperature": self.temperature, "scale": self.scale, "t1_state": self.t1_state,
                "t1_view": self.t1_view, "show_j2": self.show_j2, "pairs": self.settings.pairs,
                "t_max": self.settings.t_max}

    def destroy(self):
        for job in (self._poll, self._slide):
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
        try:
            self.controls.destroy()
        except tk.TclError:
            pass
        super().destroy()
