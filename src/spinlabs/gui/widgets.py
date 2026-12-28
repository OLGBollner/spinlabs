"""Small reusable Tk widgets for the convergence GUI: the scrollable sidebar frame, the figure host and the
report table data shared by the pack and comparison tabs."""

from __future__ import annotations

from dataclasses import dataclass
import re
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from spinlabs.gui import theme
from spinlabs.gui.theme import Palette


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        if value != value or value in (float("inf"), float("-inf")):
            return "—"
    except TypeError:
        return "—"
    return f"{value:.{digits}g}"


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


@dataclass
class ReportData:
    columns: list[tuple[str, str, int]]  # key, heading, width
    rows: list[dict[str, str]]
    details: str

    @property
    def headings(self) -> list[str]:
        return [heading for _key, heading, _width in self.columns]

    def row_values(self, row: dict[str, str]) -> list[str]:
        return [row.get(key, "") for key, _heading, _width in self.columns]


class FigureHost(ttk.Frame):
    """A Matplotlib canvas that fills its page and rescales with the window."""

    def __init__(self, master):
        super().__init__(master, style="Card.TFrame")
        self.figure: Figure | None = None
        self._canvas_widget = None
        self._toolbar = None
        self._fit_after: str | None = None
        self.toolbar_frame = ttk.Frame(self, style="Card.TFrame")
        self.toolbar_frame.grid(row=0, column=0, sticky="ew")
        self.view = ttk.Frame(self, style="Card.TFrame")
        self.view.grid(row=1, column=0, sticky="nsew")
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)
        self.view.bind("<Configure>", lambda _e: self._schedule_fit())

    def _schedule_fit(self) -> None:
        if self._fit_after is not None:
            try:
                self.after_cancel(self._fit_after)
            except tk.TclError:
                pass
        self._fit_after = self.after(60, self._fit_figure)

    def target_figsize(self, dpi: float = 100.0) -> tuple[float, float] | None:
        """The figure size that fills this page now, or None while it is hidden."""
        if not self.view.winfo_exists():
            return None
        width = self.view.winfo_width()
        height = self.view.winfo_height()
        if width < 80 or height < 80:
            return None
        return (max(2.4, (width - 2) / dpi), max(2.0, (height - 2) / dpi))

    def _apply_figure_size(self, figure: Figure, *, forward: bool = True) -> bool:
        target = self.target_figsize(figure.dpi or 100.0)
        if target is None:
            return False
        dpi = figure.dpi or 100
        current = figure.get_size_inches()
        if abs(target[0] - current[0]) * dpi < 2 and abs(target[1] - current[1]) * dpi < 2:
            return False
        figure.set_size_inches(*target, forward=forward)
        return True

    def _fit_figure(self) -> None:
        self._fit_after = None
        if self.figure is None or self._canvas_widget is None:
            return
        if self._apply_figure_size(self.figure, forward=True):
            self._canvas_widget.draw_idle()

    def set_figure(self, figure: Figure) -> None:
        old_figure = self.figure
        old_canvas = self._canvas_widget
        old_toolbar = self._toolbar

        # Prepare the replacement before touching the visible canvas: the old
        # plot stays on screen until the new FigureCanvas has been drawn.
        self._apply_figure_size(figure, forward=False)
        canvas = FigureCanvasTkAgg(figure, master=self.view)
        widget = canvas.get_tk_widget()
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, self.toolbar_frame, pack_toolbar=False)
        toolbar.update()
        theme.style_navigation_toolbar(toolbar)

        if old_canvas is not None:
            old_canvas.get_tk_widget().destroy()
        if old_toolbar is not None:
            old_toolbar.destroy()
        widget.pack(fill=tk.BOTH, expand=True)
        toolbar.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.figure = figure
        self._canvas_widget = canvas
        self._toolbar = toolbar
        self._schedule_fit()
        if old_figure is not None and old_figure is not figure:
            plt.close(old_figure)


class ScrollableFrame(ttk.Frame):
    """A vertically scrollable frame with a themed scrollbar."""

    def __init__(self, master, *, palette: Palette, padding: tuple[int, int] = (8, 8)):
        super().__init__(master, style="Card.TFrame")
        self.palette = palette
        self.canvas = tk.Canvas(
            self, background=palette.background, highlightthickness=0, borderwidth=0,
        )
        self.vbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.vbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.content = ttk.Frame(self.canvas, style="Card.TFrame", padding=padding)
        self._window = self.canvas.create_window((0, 0), anchor="nw", window=self.content)
        self.content.bind("<Configure>", self._update_region)
        self.canvas.bind("<Configure>", self._resize_content)
        # Wheel over any part of this pane scrolls the pane, not the whole app.
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")
        self.bind_all("<Button-4>", self._on_wheel, add="+")
        self.bind_all("<Button-5>", self._on_wheel, add="+")

    def refresh(self) -> None:
        self.content.update_idletasks()
        self._update_region()

    def _update_region(self, _event=None) -> None:
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        except tk.TclError:
            pass

    def _resize_content(self, event) -> None:
        try:
            self.canvas.itemconfigure(self._window, width=event.width)
        except tk.TclError:
            pass

    def _scrolls_itself(self, widget) -> bool:
        """Whether ``widget`` is a list or text inside this pane with more content than it shows: the wheel
        over it is its own (Tk has already scrolled it by its class binding when the pane sees the event). A widget
        with ``owns_wheel`` set (a view that zooms with the wheel, e.g. ModeBands) always keeps the wheel."""
        if getattr(widget, "owns_wheel", False):
            return True
        if not isinstance(widget, (ttk.Treeview, tk.Listbox, tk.Text)):
            return False  # also a widget name Tkinter does not know (a file dialog's internals: a str)
        if not str(widget).startswith(str(self.content)):
            return False
        try:
            top, bottom = (float(v) for v in widget.yview())
        except (tk.TclError, ValueError):
            return False
        return top > 0.0 or bottom < 1.0

    def _on_wheel(self, event) -> None:
        # A bounds test avoids winfo_containing(): Tk's file dialogs are
        # internal toplevels whose widget names are not in Tkinter's cache and
        # nametowidget() raises KeyError when the wheel is used over them.
        try:
            left, top = self.winfo_rootx(), self.winfo_rooty()
            right, bottom = left + self.winfo_width(), top + self.winfo_height()
        except tk.TclError:
            return
        if not (left <= event.x_root < right and top <= event.y_root < bottom):
            return
        if self._scrolls_itself(event.widget):
            return  # a list with more rows than it shows scrolls itself (its class binding), not the pane
        if getattr(event, "num", None) == 4:
            self.canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self.canvas.yview_scroll(1, "units")
        elif getattr(event, "delta", 0):
            self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")


def round_significant(value: float, digits: int = 2) -> float:
    """``value`` to ``digits`` significant figures (the range slider's values: 0.0123 -> 0.012)."""
    return float(f"{value:.{digits - 1}e}")


class LogRangeSlider(tk.Canvas):
    """Two handles on a log axis, ``|____o------o_|``: the range [low, high] between them is highlighted.

    A handle at its end of the track means no bound there (None), so the full track keeps everything.
    ``command(low, high, final)`` is called while a handle is dragged (``final`` False) and once when it is
    let go (``final`` True); a double click resets the range to the full track (final). Values are rounded to
    two significant figures.
    """

    PAD = 10  # px between the canvas edge and a track end
    RADIUS = 6
    TRACK_Y = 12
    SNAP = 3  # px: a handle this close to its end of the track is no bound

    def __init__(self, master, *, minimum: float, maximum: float, command, palette: Palette,
                 low: float | None = None, high: float | None = None, height: int = 34):
        super().__init__(master, height=height, background=palette.card, highlightthickness=0, borderwidth=0)
        if not 0 < minimum < maximum:
            raise ValueError("the log range slider needs 0 < minimum < maximum")
        self.minimum, self.maximum, self.command, self.palette = minimum, maximum, command, palette
        self.low, self.high = low, high
        self._drag: str | None = None
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Double-Button-1>", self._reset)

    # -- positions --------------------------------------------------------------------------------------

    def _span(self) -> tuple[float, float]:
        width = max(self.winfo_width(), 2 * self.PAD + 20)
        return self.PAD, width - self.PAD

    def fraction(self, value: float | None, end: str) -> float:
        """The track position (0 at the left end, 1 at the right) of a value; None sits at its ``end``."""
        if value is None:
            return 0.0 if end == "low" else 1.0
        lo, hi = np.log10(self.minimum), np.log10(self.maximum)
        return float(np.clip((np.log10(value) - lo) / (hi - lo), 0.0, 1.0))

    def value_at(self, fraction: float, end: str) -> float | None:
        """The value at a track position: None at (or within SNAP px of) the handle's own end."""
        left, right = self._span()
        snap = self.SNAP / max(right - left, 1.0)
        if (end == "low" and fraction <= snap) or (end == "high" and fraction >= 1.0 - snap):
            return None
        lo, hi = np.log10(self.minimum), np.log10(self.maximum)
        return round_significant(10 ** (lo + float(np.clip(fraction, 0.0, 1.0)) * (hi - lo)))

    def _x(self, fraction: float) -> float:
        left, right = self._span()
        return left + fraction * (right - left)

    # -- drawing ----------------------------------------------------------------------------------------

    def set(self, low: float | None, high: float | None) -> None:
        self.low, self.high = low, high
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        p, y = self.palette, self.TRACK_Y
        left, right = self._span()
        self.create_line(left, y, right, y, fill=p.border, width=4, capstyle=tk.ROUND)
        a, b = self._x(self.fraction(self.low, "low")), self._x(self.fraction(self.high, "high"))
        self.create_line(a, y, b, y, fill=p.accent, width=4, capstyle=tk.ROUND)
        decade = int(np.ceil(np.log10(self.minimum)))
        while 10.0**decade <= self.maximum * (1 + 1e-9):
            x = self._x(self.fraction(10.0**decade, "low"))
            self.create_line(x, y + 6, x, y + 9, fill=p.muted)
            self.create_text(x, y + 10, text=f"{10.0 ** decade:g}", anchor="n", fill=p.muted, font=("TkDefaultFont", 7))
            decade += 1
        r = self.RADIUS
        for x in (a, b):
            self.create_oval(x - r, y - r, x + r, y + r, fill=p.card, outline=p.accent, width=2)

    # -- dragging ---------------------------------------------------------------------------------------

    def _press(self, event) -> None:
        a, b = self._x(self.fraction(self.low, "low")), self._x(self.fraction(self.high, "high"))
        if abs(event.x - a) == abs(event.x - b):  # stacked handles: the side the pointer is on moves
            self._drag = "low" if event.x <= a else "high"
        else:
            self._drag = "low" if abs(event.x - a) < abs(event.x - b) else "high"
        self._motion(event)

    def _motion(self, event) -> None:
        if self._drag is None:
            return
        left, right = self._span()
        fraction = (event.x - left) / max(right - left, 1.0)
        if self._drag == "low":
            fraction = min(fraction, self.fraction(self.high, "high"))
        else:
            fraction = max(fraction, self.fraction(self.low, "low"))
        value = self.value_at(fraction, self._drag)
        other = self.high if self._drag == "low" else self.low
        if value is not None and other is not None and value == other:
            return  # an empty range: the handle stays where it was
        setattr(self, self._drag, value)
        self.redraw()
        self.command(self.low, self.high, False)

    def _release(self, _event) -> None:
        if self._drag is not None:
            self._drag = None
            self.command(self.low, self.high, True)

    def _reset(self, _event) -> None:
        self._drag = None
        self.set(None, None)
        self.command(None, None, True)


class ModeBands(tk.Canvas):
    """Phonon modes as bands along an energy axis (meV, up): one column per irrep, the components of a degenerate
    irrep (Ex, Ey) side by side in theirs, each band coloured by how localized its mode is (light: delocalized,
    dark: localized), by default the IPR on a log scale (:meth:`set_values` for another measure). Ticked modes are drawn thick in the accent colour, the selected one with a marker.

    Click: ``on_toggle(row)`` for the band under the pointer; right click: ``on_select(row)`` only; wheel: zoom
    the energy axis about the pointer; drag: pan it; double click: the whole range. ``on_hover(row or None)``
    follows the pointer. :meth:`set_spectra` adds a strip on the right with curves along the same energy axis
    (the spectral functions), zoomed and panned with the bands.
    """

    LEFT, RIGHT, TOP, BOTTOM = 40, 6, 20, 8  # px margins: the axis labels on the left, the column names on top
    owns_wheel = True  # the wheel zooms the energy axis: the scrollable sidebar leaves it alone
    PICK_PX = 5  # a click this close (px) to a band picks it
    STRIP_PX, STRIP_GAP = 84, 6  # the curves' strip on the right (with a gap to the bands), when it is shown
    CORNER_PX = 20  # the top right corner the strip's legend leaves free
    CURVE_PX = 2  # the curves' line width
    STICK_PX = 1  # the coupling sticks' line width

    def __init__(self, master, *, palette: Palette, on_toggle, on_select, on_hover, height: int = 440):
        super().__init__(master, height=height, background=palette.card, highlightthickness=0, borderwidth=0)
        self.palette = palette
        self.on_toggle, self.on_select, self.on_hover = on_toggle, on_select, on_hover
        self.energies = np.zeros(0)
        self.values = np.zeros(0)  # the localization measure per mode (the colours)
        self.localized_high = True  # a high value is localized (dark)
        self.columns: list[str] = []
        self.column_of = np.zeros(0, int)
        self.half_of = np.zeros(0, int)
        self.ticked: set[int] = set()
        self.selected: int | None = None
        self.hovered: int | None = None
        self.view = (0.0, 1.0)
        self.spectra: list[tuple[str, str, np.ndarray, np.ndarray]] = []
        self.spectra_note: str | None = None
        self.sticks: list[tuple[str, np.ndarray, np.ndarray]] = []
        from spinlabs.gui.theme import label_family

        self.family = label_family(self)
        self._colors: list[str] = []
        self._press = None
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<ButtonPress-1>", self._press_at)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<ButtonPress-3>", lambda e: self._pick_and(e, self.on_select))
        self.bind("<Double-Button-1>", lambda _e: self.reset_view())
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda _e: self._set_hover(None))
        self.bind("<MouseWheel>", lambda e: self._zoom(e, 0.8 if e.delta > 0 else 1.25))
        self.bind("<Button-4>", lambda e: self._zoom(e, 0.8))
        self.bind("<Button-5>", lambda e: self._zoom(e, 1.25))

    def set_modes(self, energies, values, symmetries, *, localized_high: bool = True, log: bool = True) -> None:
        """The modes: energies (meV), the localization measure per mode (``values``, e.g. the IPR) and the irrep
        labels; ``localized_high``: a high value is localized; ``log``: a log colour scale."""
        from spinlabs.gui.phonon_motion import band_columns

        self.energies = np.asarray(energies, float)
        self.columns, self.column_of, self.half_of = band_columns(symmetries)
        self._color_values(values, localized_high, log)
        self.reset_view()

    def set_values(self, values, *, localized_high: bool = True, log: bool = True) -> None:
        """Colour the same modes by another localization measure (the view kept)."""
        self._color_values(values, localized_high, log)
        self.redraw()

    def _color_values(self, values, localized_high: bool, log: bool) -> None:
        from matplotlib import colormaps
        from matplotlib.colors import LogNorm, Normalize, to_hex

        self.values = np.asarray(values, float)
        self.localized_high = bool(localized_high)
        finite = self.values[np.isfinite(self.values)]
        usable = finite[finite > 0] if log else finite
        norm = None
        if usable.size and usable.min() < usable.max():
            norm = (LogNorm if log else Normalize)(vmin=usable.min(), vmax=usable.max())
        cmap = colormaps["magma_r"]

        # the light end of the map is near white: start a little into it, so the delocalized bands show on white
        def shade(v: float) -> float:
            if norm is None or not np.isfinite(v):
                return 0.6
            t = float(np.clip(norm(max(v, 1e-12) if log else v), 0.0, 1.0))
            return 0.15 + 0.85 * (t if self.localized_high else 1.0 - t)

        self._colors = [to_hex(cmap(shade(v))) for v in self.values]

    def set_spectra(self, curves, note: str | None = None, sticks=None) -> None:
        """Curves on the right of the bands along the same energy axis: ``curves`` [(label, colour, energies in
        meV, values)], each scaled to its own maximum (their shapes beside the modes; the sizes are the comparison
        tab's); ``note`` written in the strip instead (computing, failed). Neither: no strip. ``sticks`` [(colour,
        mode energies in meV, weights)]: a horizontal stick per mode under the curves, each set scaled to its own
        maximum (the couplings the curves are smeared from)."""
        self.spectra = [(str(label), color, np.asarray(w, float), np.asarray(v, float))
                        for label, color, w, v in (curves or [])]
        self.sticks = [(color, np.asarray(w, float), np.asarray(v, float)) for color, w, v in (sticks or [])]
        self.spectra_note = note
        self.redraw()

    def _has_strip(self) -> bool:
        return bool(self.spectra) or self.spectra_note is not None

    def reset_view(self) -> None:
        top = float(self.energies.max()) if self.energies.size else 1.0
        self.view = (0.0, top * 1.03 if top > 0 else 1.0)
        self.redraw()

    # -- geometry ---------------------------------------------------------------------------------------

    def _plot_box(self) -> tuple[float, float, float, float]:
        """The bands' box (left of the curves' strip, when there is one)."""
        w, h = max(self.winfo_width(), 80), max(self.winfo_height(), 60)
        right = w - self.RIGHT - (self.STRIP_PX + self.STRIP_GAP if self._has_strip() else 0)
        return self.LEFT, self.TOP, max(right, self.LEFT + 20), h - self.BOTTOM

    def _strip_box(self) -> tuple[float, float, float, float]:
        w = max(self.winfo_width(), 80)
        _x0, y0, _x1, y1 = self._plot_box()
        return w - self.RIGHT - self.STRIP_PX, y0, w - self.RIGHT, y1

    def y_of(self, energy):
        _x0, y0, _x1, y1 = self._plot_box()
        lo, hi = self.view
        return y1 - (np.asarray(energy, float) - lo) / (hi - lo) * (y1 - y0)

    def energy_at(self, y: float) -> float:
        _x0, y0, _x1, y1 = self._plot_box()
        lo, hi = self.view
        return lo + (y1 - y) / (y1 - y0) * (hi - lo)

    def _column_span(self, column: int, half: int) -> tuple[float, float]:
        x0, _y0, x1, _y1 = self._plot_box()
        width = (x1 - x0) / max(len(self.columns), 1)
        left, right = x0 + column * width + 3, x0 + (column + 1) * width - 3
        if half == 0:
            return left, 0.5 * (left + right) - 1
        if half == 1:
            return 0.5 * (left + right) + 1, right
        return left, right

    def mode_at(self, x: float, y: float) -> int | None:
        """The band under (or within PICK_PX of) the pointer."""
        from spinlabs.gui.phonon_motion import nearest_band

        x0, y0, x1, y1 = self._plot_box()
        if not self.columns or not (x0 <= x <= x1 and y0 - self.PICK_PX <= y <= y1 + self.PICK_PX):
            return None
        width = (x1 - x0) / len(self.columns)
        column = int(min((x - x0) // width, len(self.columns) - 1))
        half = 0 if (x - x0) - column * width < width / 2 else 1
        per_px = (self.view[1] - self.view[0]) / max(y1 - y0, 1)
        return nearest_band(self.energies, self.column_of, column, self.energy_at(y), self.PICK_PX * per_px,
                            self.half_of, half)

    # -- drawing ----------------------------------------------------------------------------------------

    def redraw(self) -> None:
        self.delete("all")
        p = self.palette
        x0, y0, x1, y1 = self._plot_box()
        lo, hi = self.view
        self.create_rectangle(x0, y0, x1, y1, outline=p.border)
        for value in _nice_ticks(lo, hi, max(2, int((y1 - y0) // 45))):
            y = float(self.y_of(value))
            self.create_line(x0 - 4, y, x0, y, fill=p.muted)
            self.create_text(x0 - 6, y, text=f"{value:g}", anchor="e", fill=p.muted, font=(self.family, 8))
        self.create_text(4, y0 - 12, text="meV", anchor="w", fill=p.muted, font=(self.family, 8))
        for c, name in enumerate(self.columns):
            left, right = self._column_span(c, -1)
            self.create_text(0.5 * (left + right), y0 - 10, text=name, fill=p.text, font=(self.family, 9, "bold"))
            if c:
                self.create_line(left - 3, y0, left - 3, y1, fill=p.border)
        shown = np.flatnonzero((self.energies >= lo) & (self.energies <= hi))
        ys = self.y_of(self.energies)
        # the delocalized first: the localized (darker) bands end on top where many crowd
        score = np.nan_to_num(self.values if self.localized_high else -self.values, nan=-np.inf)
        for i in shown[np.argsort(score[shown], kind="stable")]:
            if i in self.ticked:
                continue
            left, right = self._column_span(self.column_of[i], self.half_of[i])
            self.create_line(left, ys[i], right, ys[i], fill=self._colors[i], width=1)
        for i in sorted(self.ticked):
            if lo <= self.energies[i] <= hi:
                left, right = self._column_span(self.column_of[i], self.half_of[i])
                self.create_line(left, ys[i], right, ys[i], fill=p.accent, width=3)
        if self.selected is not None and lo <= self.energies[self.selected] <= hi:
            left, _right = self._column_span(self.column_of[self.selected], self.half_of[self.selected])
            y = ys[self.selected]
            self.create_polygon(left - 1, y, left - 7, y - 4, left - 7, y + 4, fill=p.text, outline="")
        if self._has_strip():
            self._draw_strip()
        self._draw_hover()

    def _draw_strip(self) -> None:
        """The curves along the energy axis, the ticked modes' energies across them (dashed)."""
        p = self.palette
        sx0, y0, sx1, y1 = self._strip_box()
        lo, hi = self.view
        self.create_rectangle(sx0, y0, sx1, y1, outline=p.border)
        if self.spectra_note is not None and not self.spectra:
            self.create_text(0.5 * (sx0 + sx1), 0.5 * (y0 + y1), text=self.spectra_note, fill=p.muted,
                             width=self.STRIP_PX - 6, justify=tk.CENTER, font=(self.family, 8))
        # the legend in the header row, the labels side by side in their colours (clear of the corner: a help
        # badge may sit there)
        x = sx0 + 1
        step = (sx1 - sx0 - self.CORNER_PX) / max(len(self.spectra), 1)
        for label, color, _w, _v in self.spectra:
            self.create_text(x + 0.5 * step, y0 - 10, text=label, fill=color, font=(self.family, 8, "bold"))
            x += step
        for i in sorted(self.ticked):
            if lo <= self.energies[i] <= hi:
                y = float(self.y_of(self.energies[i]))
                self.create_line(sx0 + 1, y, sx1 - 1, y, fill=p.accent, dash=(2, 2))
        self._draw_sticks(sx0, sx1)
        rows = max(int(y1 - y0), 1)
        for _label, color, w, v in self.spectra:
            finite = np.isfinite(v) & np.isfinite(w)
            peak = float(np.max(v[finite])) if finite.any() else 0.0
            if not peak > 0:
                continue
            inside = np.flatnonzero(finite & (w >= lo) & (w <= hi))
            if len(inside) < 2:
                continue
            inside = inside[::max(1, len(inside) // (2 * rows))]  # about two points a pixel row
            xs = sx0 + 2 + np.clip(v[inside] / peak, 0.0, 1.0) * (sx1 - sx0 - 4)
            ys = self.y_of(w[inside])
            self.create_line(*np.column_stack([xs, ys]).ravel().tolist(), fill=color, width=self.CURVE_PX)

    def _draw_sticks(self, sx0: float, sx1: float) -> None:
        """One stick per mode and set from the strip's left edge, its length the weight over the set's maximum;
        the longest first, so a short stick at the same energy stays visible on top."""
        lo, hi = self.view
        lines = []
        for color, w, v in self.sticks:
            finite = np.isfinite(v) & np.isfinite(w)
            peak = float(np.max(v[finite])) if finite.any() else 0.0
            if not peak > 0:
                continue
            for i in np.flatnonzero(finite & (w >= lo) & (w <= hi) & (v > 0)):
                lines.append((min(float(v[i]) / peak, 1.0), float(w[i]), color))
        width = sx1 - sx0 - 4
        for fraction, energy, color in sorted(lines, key=lambda line: -line[0]):
            y = float(self.y_of(energy))
            self.create_line(sx0 + 2, y, sx0 + 2 + max(fraction * width, 1.0), y, fill=color, width=self.STICK_PX)

    def _draw_hover(self) -> None:
        self.delete("hover")
        i = self.hovered
        if i is None or not (self.view[0] <= self.energies[i] <= self.view[1]):
            return
        left, right = self._column_span(self.column_of[i], self.half_of[i])
        y = float(self.y_of(self.energies[i]))
        self.create_rectangle(left - 2, y - 3, right + 2, y + 3, outline=self.palette.accent, tags="hover")

    # -- interaction ------------------------------------------------------------------------------------

    def _set_hover(self, row: int | None) -> None:
        if row != self.hovered:
            self.hovered = row
            self._draw_hover()
            self.on_hover(row)

    def _hover(self, event) -> None:
        if self._press is None:
            self._set_hover(self.mode_at(event.x, event.y))

    def _pick_and(self, event, action) -> None:
        row = self.mode_at(event.x, event.y)
        if row is not None:
            action(row)

    def _press_at(self, event) -> None:
        self._press = (event.x, event.y, event.y, False)

    def _drag(self, event) -> None:
        if self._press is None:
            return
        x0, y0, last, moved = self._press
        if not moved and abs(event.y - y0) < 3 and abs(event.x - x0) < 3:
            return
        shift = self.energy_at(event.y) - self.energy_at(last)
        lo, hi = self.view
        self.view = (lo - shift, hi - shift)
        self._press = (x0, y0, event.y, True)
        self.redraw()

    def _release(self, event) -> None:
        press, self._press = self._press, None
        if press is not None and not press[3]:
            self._pick_and(event, self.on_toggle)

    def _zoom(self, event, factor: float) -> None:
        centre = self.energy_at(event.y)
        lo, hi = self.view
        span = max((hi - lo) * factor, 0.05)
        top = float(self.energies.max()) * 1.03 if self.energies.size else 1.0
        span = min(span, top + 1.0)
        frac = (centre - lo) / (hi - lo)
        self.view = (centre - frac * span, centre - frac * span + span)
        self.redraw()


def _nice_ticks(lo: float, hi: float, count: int) -> list[float]:
    """About ``count`` round tick values between ``lo`` and ``hi``."""
    span = max(hi - lo, 1e-9)
    raw = span / max(count, 1)
    magnitude = 10 ** np.floor(np.log10(raw))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    start = np.ceil(lo / step) * step
    return [round(float(v), 10) for v in np.arange(start, hi + 1e-9, step)]
