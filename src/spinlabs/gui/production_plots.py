"""Figure builders of the comparison views: couplings, spectral functions, 2D maps, rates and T1.

Every builder takes the entries to draw as ``(label, colour, data)`` and returns a Matplotlib Figure; one
colour per entry, so several defects, cells or methods compare in one graph. An entry may carry a fourth
item, the second-order pair treatment its data was computed with (pipeline.PAIR_MODES): then it is drawn in
the treatment's line style (PAIR_STYLES; in the rates, whose line style is the process, with the treatment's
marker, PAIR_MARKERS) and its label names the treatment, so several treatments of one entry share its colour
(the couplings view takes no treatment: the first order and the diagonal second order it draws are the same
under every one). The couplings and the spectral functions have an IPR strip below each column: a row per entry
coloured by the inverse participation ratio, each mode a tick at its energy in the couplings and the IPR with the
spectral functions' smearing below those (:func:`_ipr_strips`). No Tk here (headless tests).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
from matplotlib.figure import Figure

from spinlabs.gui.plots import message_figure
from spinlabs.gui.production import CHANNEL_LABELS, SPIN_FLIP, rate_direction

ENTRY_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2",
                "#7f7f7f", "#bcbd22")
# Experimental points: dark grey, one marker per series (the entries keep the colours)
EXPERIMENT_COLOR = "#333333"
EXPERIMENT_MARKERS = ("o", "s", "^", "v", "D", "P", "X", "*", "<", ">", "h", "p")


def experiment_marker(index: int) -> str:
    return EXPERIMENT_MARKERS[index % len(EXPERIMENT_MARKERS)]


def _draw_experiment(ax, points) -> None:
    """``points``: (legend, marker, colour, x, y) drawn as open markers (colour None: dark grey)."""
    for legend, marker, color, x, y in points:
        ax.plot(x, y, ls="none", marker=marker, ms=4.5, mfc="none", mec=color or EXPERIMENT_COLOR, mew=0.9,
                label=f"exp.: {legend}", zorder=3)


PROCESS_STYLES = {"total": "-", "direct": "--", "two-phonon": ":", "Raman (1st order)": "-."}
# One per second-order pair treatment (pipeline.PAIR_MODES), used when several treatments are drawn together
# (the default treatment, Settings.pairs = sqrt-bg, solid)
PAIR_STYLES = {"sqrt-bg": "-", "computed": "--", "diagonal": ":", "diagonal-sqrt": "-.", "no_axe": (0, (7, 2)),
               "sqrt": (0, (5, 1, 1, 1, 1, 1)), "diagonal-sqrt-bg": (0, (1, 1))}
PAIR_MARKERS = {"sqrt-bg": "o", "computed": "s", "diagonal": "^", "diagonal-sqrt": "D", "no_axe": "v",
                "sqrt": "P", "diagonal-sqrt-bg": "X"}
RATE_MARKERS_PER_LINE = 12  # about this many treatment markers along a rate line
MAP_DYNAMIC_RANGE = 1e-6
IPR_CMAP = "magma_r"  # light: delocalized (IPR ~ 1/N), dark: localized
IPR_ROW_HEIGHT = 0.07  # height of one entry's IPR row, relative to a panel
# with an IPR range: the modes outside it faded, a bar in a lane at the bottom of each row where it keeps them
KEPT_LANE = 0.22  # the lane's share of a row
KEPT_COLOR = "#1a1a1a"
FADED_ALPHA = 0.15  # a mode outside the range (per mode)
FADE = LinearSegmentedColormap.from_list("ipr_fade", [(1, 1, 1, 0.82), (1, 1, 1, 0.0)])  # kept share 0 -> 1


def entry_color(index: int) -> str:
    return ENTRY_COLORS[index % len(ENTRY_COLORS)]


def pair_style(treatment: str | None):
    """The line style of a pair treatment's series: solid without one (a single treatment shown)."""
    return PAIR_STYLES.get(treatment, "-") if treatment else "-"


def pair_marker(treatment: str | None) -> str | None:
    """The rate lines' marker of a pair treatment: none without one (a single treatment shown)."""
    return PAIR_MARKERS.get(treatment, "x") if treatment else None


def _series(entries):
    """``entries`` as (label, colour, data, treatment): the label names the treatment when there is one."""
    out = []
    for item in entries:
        label, color, data, *rest = item
        treatment = rest[0] if rest else None
        out.append((f"{label}, {treatment}" if treatment else label, color, data, treatment))
    return out


def _layout(n: int, figsize, *, rows: int = 1, strip: float = 0.0, dpi: int = 100):
    """``rows`` panels per column; with ``strip`` > 0 one more row of that height (relative to a panel) below
    them, sharing each column's energy axis (the IPR strips)."""
    ratios = [1.0] * rows + ([strip] if strip > 0 else [])
    fig, axes = plt.subplots(len(ratios), max(1, n), figsize=figsize or (4.2 * max(1, n), 3.6 * sum(ratios)),
                             dpi=dpi, squeeze=False, layout="constrained", height_ratios=ratios,
                             sharex="col" if strip > 0 else False)
    return fig, axes


def _ipr_series(entries):
    """(colour, energies, IPR, kept, kept mode energies) of each entry that has the IPR, once per entry: the pair
    treatments of an entry share its phonons. ``entries``: (label, colour, energies, IPR or None, kept or None,
    kept mode energies or None); kept: what the IPR range keeps (per mode: bool; smeared: the kept share), None
    without a range."""
    out, seen = [], set()
    for label, color, energies, iprs, kept, kept_modes in entries:
        if iprs is None or (label, color) in seen:
            continue
        seen.add((label, color))
        out.append((color, np.asarray(energies, float), np.asarray(iprs, float),
                    None if kept is None else np.asarray(kept),
                    None if kept_modes is None else np.asarray(kept_modes, float)))
    return out


def _ipr_strip_height(series) -> float:
    return IPR_ROW_HEIGHT * (len(series) + 2) if series else 0.0  # room for the colour bar's ticks


def _ipr_strips(fig: Figure, axes, series, *, smeared: bool = False) -> None:
    """The IPR strip below each column (``axes``: the strip row): one row per entry (in entry order, marked at
    the left in its colour) coloured by the IPR on one log scale for every entry, so the cells compare. Per mode
    (``series``: mode energies, IPR, kept), each mode a tick at its energy, the most localized drawn last so they
    show where modes crowd; ``smeared`` (``series``: energy grid, smeared IPR, kept share; NaN left blank), a
    continuous band. Every mode is drawn whatever the IPR range; with one (kept not None) the modes outside it are
    faded and a dark tick per kept mode (at its energy) in a lane at the bottom of the row marks the ones it
    keeps."""
    values = np.concatenate([ipr[np.isfinite(ipr) & (ipr > 0)] for _c, _e, ipr, _k, _m in series])
    norm = LogNorm(vmin=float(values.min()), vmax=float(values.max())) if values.size else None
    mappable = None
    n = len(series)
    filtered = any(kept is not None for _c, _e, _i, kept, _m in series)
    for ax in axes:
        for k, (color, energies, ipr, kept, kept_modes) in enumerate(series):
            row = n - 1 - k  # the first entry on top
            base = row + (KEPT_LANE if kept is not None else 0.0)  # the IPR above the lane
            lane_top = row + 0.8 * KEPT_LANE
            if smeared:
                band = np.ma.masked_invalid(np.clip(ipr, norm.vmin, None) if norm else ipr)[None, :]
                mid = 0.5 * (energies[1:] + energies[:-1])  # cell edges: halfway between grid points
                edges = np.concatenate([[2 * energies[0] - mid[0]], mid, [2 * energies[-1] - mid[-1]]])
                mappable = ax.pcolormesh(edges, [base, row + 1], band, cmap=IPR_CMAP, norm=norm, shading="flat",
                                         rasterized=True)
                if kept is not None:
                    share = np.asarray(kept, float)
                    ax.pcolormesh(edges, [base, row + 1], np.ma.masked_invalid(share)[None, :], cmap=FADE,
                                  vmin=0.0, vmax=1.0, shading="flat", rasterized=True)
                    if kept_modes is not None and kept_modes.size:
                        ax.vlines(kept_modes, row, lane_top, lw=1.0, color=KEPT_COLOR)
            else:
                order = np.argsort(ipr)
                keep = np.ones(len(ipr), bool) if kept is None else np.asarray(kept, bool)
                if not keep.all():
                    out = order[~keep[order]]
                    faded = ax.vlines(energies[out], base, row + 1, lw=1.0, cmap=IPR_CMAP, norm=norm,
                                      alpha=FADED_ALPHA)
                    faded.set_array(np.clip(ipr[out], norm.vmin, None) if norm else ipr[out])
                    mappable = faded
                inside = order[keep[order]]
                if inside.size:
                    mappable = ax.vlines(energies[inside], base, row + 1, lw=1.0, cmap=IPR_CMAP, norm=norm)
                    mappable.set_array(np.clip(ipr[inside], norm.vmin, None) if norm else ipr[inside])
                if kept is not None and inside.size:
                    ax.vlines(energies[inside], row, lane_top, lw=1.0, color=KEPT_COLOR)
            ax.add_patch(Rectangle((-0.025, row / n), 0.015, 1 / n, transform=ax.transAxes, color=color,
                                   clip_on=False))
        ax.set_ylim(0, n)
        ax.set_yticks([])
        ax.set_xlabel(r"$\hbar\omega$ (meV)")
    axes[0].set_ylabel("IPR", fontsize=8, labelpad=10)
    if filtered:
        axes[0].set_title("IPR range: faded outside, kept marked below", fontsize=7, loc="left")
    if mappable is not None:
        bar = fig.colorbar(mappable, ax=list(axes), pad=0.01, aspect=8 if n > 2 else 5)
        # three ticks: the bottom, the (log) middle and the top of the scale
        lo, hi = mappable.norm.vmin, mappable.norm.vmax
        bar.set_ticks([lo, float(np.sqrt(lo * hi)), hi], labels=[f"{v:.2g}" for v in (lo, np.sqrt(lo * hi), hi)])
        bar.ax.yaxis.set_minor_locator(NullLocator())
        bar.ax.tick_params(labelsize=6)


def _legend(fig: Figure, axes) -> None:
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        axes.flat[0].legend(handles, labels, fontsize=7, loc="best", frameon=False)


COUPLING_LOG_RANGE = 1e-6  # on the log scale, the lines start at most this far below a panel's largest |V|
OUTSIDE_ALPHA = 0.18  # a mode outside the IPR range: its line faded


def _coupling_lines(ax, series, log: bool) -> None:
    """Each mode as a vertical line from the baseline to |V| at its phonon energy, as the older coupling
    plots (plotter.plot_vlines_sorted_by_magnitude). ``series``: (label, colour, frequencies, values[, outside]),
    ``outside`` (with an IPR range) the couplings of the modes outside it (0 for the kept ones), drawn faded behind
    and counted in the axis range, so moving the range leaves the scale where it is.

    The entry with the larger mean coupling goes behind, so a smaller set drawn over it stays visible;
    the legend keeps the entry order. On the log scale the lines start just below the smallest coupling
    shown (at most COUPLING_LOG_RANGE below the largest), as there is no zero to start from."""
    def visible(x, v):
        return (x[v > 0], v[v > 0]) if log else (x, v)

    shown = [(label, color, *visible(x, v)) for label, color, x, v, *_ in series]
    outside = [(item[1], *visible(item[2], np.asarray(item[4], float)))
               for item in series if len(item) > 4 and item[4] is not None]
    values = np.concatenate([v for *_, v in shown] + [v for *_, v in outside]) if shown else np.empty(0)
    if log and values.size:
        top = float(values.max())
        base = max(float(values.min()), top * COUPLING_LOG_RANGE) / 1.5
        ax.set_ylim(base, top * 1.5)
    else:
        base = 0.0
        ax.set_ylim(0, 1.05 * float(values.max()) if values.size and values.max() > 0 else 1.0)
    behind = np.argsort([-float(np.mean(v)) if v.size else 0.0 for *_, v in shown])  # largest first
    zorder = {int(i): 2 + 0.01 * rank for rank, i in enumerate(behind)}
    for color, x, v in outside:
        ax.vlines(x[v > 0], base, v[v > 0], color=color, lw=1.0, alpha=OUTSIDE_ALPHA, zorder=1.5)
    for k, (label, color, x, v) in enumerate(shown):
        ax.vlines(x, base, v, color=color, lw=1.0, alpha=0.75, label=label, zorder=zorder[k])


def _mode_couplings(c, channel: str, row: int, unfiltered: bool = False) -> np.ndarray:
    """|V| per mode (row 0: first order) or the diagonal |V^(ll)| (row 1), of the kept modes or, ``unfiltered``,
    of every mode."""
    first = c.unfiltered_first if unfiltered else c.first
    second = c.unfiltered_second if unfiltered else c.second
    return np.abs(np.asarray(first[channel] if row == 0 else np.diag(second[channel]), float))


def _outside_couplings(c, channel: str, row: int) -> np.ndarray | None:
    """With an IPR range, the couplings of the modes outside it (0 for the kept ones), else None."""
    if c.kept is None or c.unfiltered_first is None or c.unfiltered_second is None:
        return None
    return np.where(c.kept, 0.0, _mode_couplings(c, channel, row, unfiltered=True))


def build_coupling_figure(entries, channels, *, log: bool = True, figsize=None, dpi: int = 100) -> Figure:
    """The couplings against the phonon energy, laid out as the spectral functions: one column per channel
    (transition), first order |V| per mode on top and the diagonal second order |V^(ll)| below. Each mode
    is a vertical line at its energy (:func:`_coupling_lines`). ``entries``: (label, colour, Couplings)."""
    channels = [c for c in channels if c in CHANNEL_LABELS]
    if not entries or not channels:
        return message_figure("Add entries and select a channel", dpi=dpi)
    ipr = _ipr_series([(label, color, c.frequencies, c.iprs, c.kept, None) for label, color, c in entries])
    fig, axes = _layout(len(channels), figsize, rows=2, strip=_ipr_strip_height(ipr), dpi=dpi)
    for col, channel in enumerate(channels):
        for row, ylabel in enumerate((r"$|V|$ (MHz)", r"$|V^{(ll)}|$ (MHz)")):
            ax = axes[row, col]
            series = [(label, color, np.asarray(c.frequencies, float), _mode_couplings(c, channel, row),
                       _outside_couplings(c, channel, row)) for label, color, c in entries]
            if log:
                ax.set_yscale("log")
            _coupling_lines(ax, series, log)
            ax.set_xlim(left=0)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(f"{CHANNEL_LABELS[channel]}, first order", fontsize=9)
            else:
                ax.set_title(r"second order, diagonal $V^{(ll)}$", fontsize=9)
                if not ipr:
                    ax.set_xlabel(r"$\hbar\omega$ (meV)")
    if ipr:
        _ipr_strips(fig, axes[2], ipr)
    _legend(fig, axes)
    return fig


# the spectral functions' units: of the couplings per phonon coordinate q (zero_point) or per normal coordinate Q
SPECTRAL_UNITS = {True: (r"MHz$^2$/meV", r"MHz$^2$/meV$^2$"),
                  False: (r"MHz$^2$/(Å$^2$ amu meV)", r"MHz$^2$/(Å$^4$ amu$^2$ meV$^2$)")}


def build_spectral_figure(entries, channels, sigma: float, *, log: bool = True, zero_point: bool = True,
                          figsize=None, dpi: int = 100) -> Figure:
    """One-phonon J1(w) (top) and two-phonon J2(w, w) (bottom), one column per channel.
    ``entries``: (label, colour, compute_spectral result[, treatment]); ``zero_point`` off: the results are of the
    couplings per normal coordinate (Settings.zero_point), labelled in their units."""
    channels = [c for c in channels if c in CHANNEL_LABELS]
    if not entries or not channels:
        return message_figure("Add entries and select a channel", dpi=dpi)
    # the entries' own labels: a pair treatment's series shares the entry's phonons (one IPR row)
    ipr = _ipr_series([(item[0], item[1], *(item[2].get("ipr") or (None, None)), item[2].get("kept"),
                        item[2].get("kept_modes")) for item in entries])
    fig, axes = _layout(len(channels), figsize, rows=2, strip=_ipr_strip_height(ipr), dpi=dpi)
    for col, channel in enumerate(channels):
        one, two = SPECTRAL_UNITS[bool(zero_point)]
        for row, (kind, ylabel) in enumerate((("one", rf"$J^{{(1)}}$ ({one})"),
                                              ("two", rf"$J^{{(2)}}(\omega,\omega)$ ({two})"))):
            ax = axes[row, col]
            top = 0.0
            for label, color, spec, treatment in _series(entries):
                omega, density = spec[kind][channel]
                ax.plot(omega, density, color=color, ls=pair_style(treatment), lw=1.1, label=label)
                top = max(top, float(np.max(density)) if len(density) else 0.0)
            if log and top > 0:
                ax.set_yscale("log")
                ax.set_ylim(top * 1e-5, top * 3)
            ax.set_xlim(left=0)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(f"{CHANNEL_LABELS[channel]}, $\\sigma$ = {sigma:g} meV", fontsize=9)
            elif not ipr:
                ax.set_xlabel(r"$\hbar\omega$ (meV)")
    if ipr:
        _ipr_strips(fig, axes[2], ipr, smeared=True)
    _legend(fig, axes)
    return fig


def build_map_figure(label: str, maps, channels, sigma: float, *, zero_point: bool = True, figsize=None,
                     dpi: int = 100) -> Figure:
    """The full two-phonon density J2(w_x, w_y) of one entry, one panel per channel (log colour scale over
    MAP_DYNAMIC_RANGE). ``maps``: compute_spectral_map result."""
    channels = [c for c in channels if c in CHANNEL_LABELS]
    if maps is None or not channels:
        return message_figure("Select an entry and a channel", dpi=dpi)
    fig, axes = _layout(len(channels), figsize, dpi=dpi)
    for ax, channel in zip(axes[0], channels):
        omega, omega_y, density = maps[channel]
        top = float(np.max(density))
        if top <= 0:
            ax.text(0.5, 0.5, "zero for this channel", ha="center", va="center", transform=ax.transAxes)
        else:
            norm = LogNorm(vmin=top * MAP_DYNAMIC_RANGE, vmax=top)
            mesh = ax.pcolormesh(omega, omega_y, np.clip(density, top * MAP_DYNAMIC_RANGE, None), norm=norm,
                                 cmap="viridis", shading="auto", rasterized=True)
            fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03).set_label(SPECTRAL_UNITS[bool(zero_point)][1],
                                                                            fontsize=8)
            hi = float(max(omega.max(), omega_y.max()))
            ax.plot([0, hi], [0, hi], color="white", lw=0.6, ls="--")
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_aspect("equal")
        ax.set_xlabel(r"$\hbar\omega_x$ (meV)")
        ax.set_ylabel(r"$\hbar\omega_y$ (meV)")
        ax.set_title(f"{label}: {CHANNEL_LABELS[channel]}, $\\sigma$ = {sigma:g} meV", fontsize=9)
    return fig


def _direction_text(key: str) -> str:
    return key.replace("_to_", "→").replace("0.5", "½").replace("1.5", "3⁄2")


def build_rates_figure(entries, channels, processes, *, mirror: bool = False, experiment=None, figsize=None,
                       dpi: int = 100) -> Figure:
    """Rates against temperature, one panel per spin-flip channel (the transition of rate_direction), line style
    per process and (several pair treatments) a marker per treatment. ``entries``: (label, colour, Rates[,
    treatment]); ``processes``: {name: tuple of rate processes}. With
    ``mirror`` (a magnetic field: +m and -m differ) a second row shows the transitions from m = -S.
    ``experiment``: {channel: [(legend, marker, colour, temperatures, rate)]}, measured points drawn in the +S row (the
    measurements are at zero or small field)."""
    channels = [c for c in channels if c in SPIN_FLIP]
    if not entries or not channels or not processes:
        return message_figure("Add entries, and select a spin-flip channel (Δ1, Δ2) and a process", dpi=dpi)
    signs = (1, -1) if mirror else (1,)
    fig, axes = _layout(len(channels), figsize, rows=len(signs), dpi=dpi)
    for row, sign in enumerate(signs):
        for ax, channel in zip(axes[row], channels):
            directions = set()
            for label, color, r, treatment in _series(entries):
                key = rate_direction(r.spin, channel, sign)
                total_by_direction = {name: r.total(members) for name, members in processes.items()}
                if any(key not in by_direction for by_direction in total_by_direction.values()):
                    continue
                directions.add(_direction_text(key))
                for name, by_direction in total_by_direction.items():
                    y = by_direction[key]
                    ok = np.isfinite(y) & (y > 0)
                    ax.plot(r.temperatures[ok], y[ok], color=color, ls=PROCESS_STYLES.get(name, "-"), lw=1.2,
                            marker=pair_marker(treatment), ms=3.5,
                            markevery=max(1, int(ok.sum()) // RATE_MARKERS_PER_LINE),
                            label=f"{label}, {name}" if len(processes) > 1 else label)
            ax.set_yscale("log")
            ax.set_xlabel("Temperature (K)")
            field = ""
            if mirror:
                fields = sorted({item[2].b_field_mt for item in entries})
                field = f", B = {', '.join(f'{b:g}' for b in fields)} mT"
            if row == 0 and experiment:
                _draw_experiment(ax, experiment.get(channel, []))
            ax.set_title(f"{CHANNEL_LABELS[channel]} rate (m$_s$ {', '.join(sorted(directions))}{field})", fontsize=9)
            ax.grid(True, ls=":", lw=0.5, alpha=0.6)
        axes[row, 0].set_ylabel(r"rate (s$^{-1}$)")
    _legend(fig, axes)
    for ax in axes[0, 1:]:  # another channel's measured points are not in the first panel's legend
        pairs = [(h, lab) for h, lab in zip(*ax.get_legend_handles_labels()) if lab.startswith("exp.:")]
        if pairs:
            ax.legend(*zip(*pairs), fontsize=7, loc="best", frameon=False)
    return fig


def build_t2_figure(entries, *, relaxation: bool = False, figsize=None, dpi: int = 100) -> Figure:
    """Phonon-limited T2 against temperature (top) and T2 / T1 (bottom), one colour per entry. ``entries``: (label,
    colour, (pipeline.T2Series, (temperatures, T1, initial state) or None)[, treatment]). With ``relaxation`` both
    panels add each entry's relaxation-only T2, 1 / Gamma_relax (thin, dotted: T2 without pure dephasing). The
    bottom panel's grey dotted line is the bound T2 = 2 T1."""
    if not entries:
        return message_figure("Add entries", dpi=dpi)
    fig, axes = plt.subplots(2, 1, figsize=figsize or (6.4, 6.0), dpi=dpi, squeeze=False, sharex=True,
                             layout="constrained", height_ratios=[2.2, 1])
    ax, bx = axes[0, 0], axes[1, 0]
    states = set()
    for label, color, (t2, t1), treatment in _series(entries):
        hi, lo = t2.levels
        style = pair_style(treatment)
        values = t2.t2
        ok = np.isfinite(values) & (values > 0)
        ax.plot(t2.temperatures[ok], values[ok], color=color, ls=style, lw=1.6,
                label=f"{label} ({_m_text(hi)} ↔ {_m_text(lo)})")
        with np.errstate(divide="ignore"):
            relax = 1.0 / t2.relaxation
        if relaxation:
            ok = np.isfinite(relax) & (relax > 0)
            ax.plot(t2.temperatures[ok], relax[ok], color=color, ls=":", lw=0.9)
        if t1 is not None:
            temps, t1_values, state = t1
            states.add(state)
            common, i, j = np.intersect1d(temps, t2.temperatures, return_indices=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = values[j] / np.asarray(t1_values)[i]
            ok = np.isfinite(ratio) & (ratio > 0)
            bx.plot(common[ok], ratio[ok], color=color, ls=style, lw=1.3)
            if relaxation:
                with np.errstate(divide="ignore", invalid="ignore"):
                    relax_ratio = relax[j] / np.asarray(t1_values)[i]
                ok = np.isfinite(relax_ratio) & (relax_ratio > 0)
                bx.plot(common[ok], relax_ratio[ok], color=color, ls=":", lw=0.9)
    if relaxation:
        ax.plot([], [], color="0.4", ls=":", lw=0.9, label="relaxation only (1/Γ_relax)")
    ax.set_yscale("log")
    ax.set_ylabel(r"$T_2$ (s), phonons only")
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=7, frameon=False)
    bx.axhline(2.0, color="0.4", lw=0.8, ls=":", label="$T_2 = 2T_1$")
    bx.set_ylim(bottom=0)
    state = f" ({', '.join(sorted(states))})" if states else ""
    bx.set_ylabel(f"$T_2$ / $T_1${state}", fontsize=8)
    bx.grid(True, ls=":", lw=0.5, alpha=0.6)
    bx.legend(fontsize=7, frameon=False)
    bx.set_xlabel("Temperature (K)")
    return fig


def _m_text(m: float) -> str:
    """m_s for a legend: 0, +1, -1, +3/2, ..."""
    if float(m).is_integer():
        return f"{int(m):+d}".replace("-", "−") if m else "0"
    return f"{'+' if m > 0 else '−'}{int(round(abs(2 * m)))}/2"


def build_t1_figure(entries, *, ratio: bool = False, experiment=None, figsize=None, dpi: int = 100) -> Figure:
    """T1 against temperature, one line per entry; with ``ratio`` a second panel of T1 / T1(first entry: the reference, the comparison list's top shown entry).
    ``entries``: (label, colour, (temperatures, T1, initial state)[, treatment]); ``experiment``: [(legend, marker,
    colour, temperatures, T1)] drawn as points in the T1 panel."""
    if not entries:
        return message_figure("Add entries", dpi=dpi)
    rows = 2 if ratio and len(entries) > 1 else 1
    fig, axes = plt.subplots(rows, 1, figsize=figsize or (6.4, 3.4 * rows), dpi=dpi, squeeze=False,
                             sharex=True, layout="constrained", height_ratios=[2.2, 1][:rows])
    ax = axes[0, 0]
    entries = _series(entries)
    for label, color, (temps, t1, state), treatment in entries:
        ok = np.isfinite(t1) & (t1 > 0)
        ax.plot(temps[ok], t1[ok], color=color, ls=pair_style(treatment), lw=1.4, label=f"{label} ({state})")
    if experiment:
        _draw_experiment(ax, experiment)
    ax.set_yscale("log")
    ax.set_ylabel(r"$T_1$ (s)")
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=7, frameon=False)
    if rows == 2:
        bx = axes[1, 0]
        ref_label, _c, (ref_t, ref_t1, _s), _treatment = entries[0]
        for label, color, (temps, t1, _state), treatment in entries[1:]:
            common, i, j = np.intersect1d(temps, ref_t, return_indices=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio_values = t1[i] / ref_t1[j]
            ok = np.isfinite(ratio_values) & (ratio_values > 0)
            bx.plot(common[ok], ratio_values[ok], color=color, ls=pair_style(treatment), lw=1.2)
        bx.axhline(1.0, color="0.4", lw=0.6, ls=":")
        bx.set_ylabel(f"T$_1$ / T$_1$({ref_label})", fontsize=8)
        bx.grid(True, ls=":", lw=0.5, alpha=0.6)
    axes[-1, 0].set_xlabel("Temperature (K)")
    return fig
