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
        over it is its own (Tk has already scrolled it by its class binding when the pane sees the event)."""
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
