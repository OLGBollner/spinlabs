"""Hover help for the convergence viewer's option controls."""

from __future__ import annotations

import tkinter as tk

from spinlabs.gui.theme import Palette


class Tooltip:
    """A small dark hover label, shown after a short deliberate pause."""

    def __init__(
        self,
        widget: tk.Misc,
        text: str,
        *,
        palette: Palette,
        family: str,
        delay: int = 450,
        wraplength: int = 340,
    ):
        self.widget = widget
        self.text = text
        self.palette = palette
        self.family = family
        self.delay = delay
        self.wraplength = wraplength
        self._after_id: str | None = None
        self._tip: tk.Toplevel | None = None

        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._tip is not None or not self.widget.winfo_exists():
            return
        try:
            x = self.widget.winfo_rootx() + 14
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 7
        except tk.TclError:
            return
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        try:
            tip.attributes("-topmost", True)
        except tk.TclError:
            pass
        label = tk.Label(
            tip,
            text=self.text,
            justify=tk.LEFT,
            background="#1c1c1c",
            foreground="#f8fafc",
            padx=10,
            pady=7,
            wraplength=self.wraplength,
            font=(self.family, 9),
        )
        label.pack()
        tip.wm_geometry(f"+{x}+{y}")
        self._tip = tip

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


class HelpBadge(tk.Canvas):
    """A small round "?" in a corner of ``target``: a click shows its help (in the tooltips' style) until the
    badge or the help is clicked again, or Escape; for views where a hover tooltip would keep getting in the way.

    The badge is created in ``master`` (``target``'s parent, or an ancestor of it) and placed over ``target``'s
    ``corner`` ("ne", "nw", "se" or "sw").
    """

    SIZE = 18

    def __init__(self, master: tk.Misc, target: tk.Misc, text: str, *, palette: Palette, family: str,
                 corner: str = "ne", wraplength: int = 340):
        super().__init__(master, width=self.SIZE, height=self.SIZE, background=palette.card, highlightthickness=0,
                         borderwidth=0, cursor="hand2")
        self.target, self.text, self.palette, self.family = target, text, palette, family
        self.corner, self.wraplength = corner, wraplength
        self._tip: tk.Toplevel | None = None
        s = self.SIZE
        self.create_oval(1, 1, s - 2, s - 2, fill=palette.card, outline=palette.accent, width=1.5)
        self.create_text(s / 2 - 0.5, s / 2, text="?", fill=palette.accent, font=(family, 9, "bold"))
        self.bind("<ButtonRelease-1>", lambda _e: self.toggle())
        self.bind("<Destroy>", lambda _e: self.hide(), add="+")
        x = -4 if "e" in corner else 4
        y = -4 if "s" in corner else 4
        self.place(in_=target, relx=1.0 if "e" in corner else 0.0, rely=1.0 if "s" in corner else 0.0,
                   x=x, y=y, anchor=corner)
        self.raise_over_target()

    def raise_over_target(self) -> None:
        """Put the badge above its target again (a widget packed later, e.g. an OpenGL frame, would cover it).
        Canvas.lift raises canvas items, so the window is raised through Tk's own raise."""
        self.tk.call("raise", self._w)

    @property
    def shown(self) -> bool:
        return self._tip is not None

    def toggle(self) -> None:
        self.hide() if self.shown else self.show()

    def show(self) -> None:
        if self._tip is not None:
            return
        tip = tk.Toplevel(self)
        tip.wm_overrideredirect(True)
        try:
            tip.attributes("-topmost", True)
        except tk.TclError:
            pass
        label = tk.Label(tip, text=self.text, justify=tk.LEFT, background="#1c1c1c", foreground="#f8fafc", padx=10,
                         pady=7, wraplength=self.wraplength, font=(self.family, 9), cursor="hand2")
        label.pack()
        label.bind("<ButtonRelease-1>", lambda _e: self.hide())
        tip.bind("<Escape>", lambda _e: self.hide())
        tip.update_idletasks()
        # below the badge, kept on the target's side of it (its right edge at the badge for a corner on the right)
        x = self.winfo_rootx() + (self.SIZE - tip.winfo_reqwidth() if "e" in self.corner else 0)
        y = self.winfo_rooty() + self.SIZE + 4
        tip.wm_geometry(f"+{max(0, x)}+{y}")
        tip.focus_set()
        self._tip = tip

    def hide(self) -> None:
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None
