"""The phonon viewer tab: the crystal of a production package in 3D, its atoms moving as the ticked phonon modes
move them together, each at its own frequency.

The motion is that of the perturbed structures (phonon_motion: the package's displacement convention at its step,
or another convention), exaggerated to be seen. A focus region fades the atoms, bonds and vectors with their
distance from the defect. Drawn with OpenGL (gl_scene, moderngl in a pyopengltk frame: the gui extra); the modes and
the options live in the View sidebar while the tab is open.
"""

from __future__ import annotations

import contextlib
import io
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np

from spinlabs.gui.orbitals import (
    DEFAULT_OPACITY,
    DEFAULT_SHARE,
    GAP_WINDOW,
    LOBE_COLORS,
    SPIN_NAMES,
    check_cell,
    isosurfaces,
    listed_bands,
    lobe_colors,
    orbital_field,
)
from spinlabs.gui.tooltips import HelpBadge
from spinlabs.gui.phonon_motion import (
    ATOM_SCALE,
    LOCALIZATION_MEASURES,
    ALIGNMENT_MIRROR,
    OPERATION_NAMES,
    PhononScene,
    apply_operation,
    bond_halves,
    characters,
    covalent_radius,
    element_color,
    focus_alpha,
    load_package_scene,
    mirror_normal,
    positions_at,
)
from spinlabs.gui.widgets import ModeBands, ReportData, ScrollableFrame
from spinlabs.logging_utils import get_logger
from spinlabs.models import DISPLACEMENTS

LOGGER = get_logger(__name__)

# The spectral functions beside the bands: the production settings' (a comparison's defaults)
SPECTRAL_CHOICES = {"J1": "J₁ (one-phonon)", "J2": "J₂ diagonal (two-phonon)", "off": "Off"}
SPECTRAL_PART = {"J1": "one", "J2": "two"}
CHANNEL_NAMES = {"d0": "Δ0", "d1": "Δ1", "d2": "Δ2"}
CHANNEL_COLORS = {"d0": "#7f7f7f", "d1": "#2ca02c", "d2": "#d62728"}
STICK_TEXT = {"J1": "|V|²", "J2": "diagonal |V₂(l,l)|²"}  # the sticks under each spectral function
SPECTRAL_POLL_MS = 500
ORBITAL_POLL_MS = 100
ORBITAL_DEBOUNCE_MS = 250  # the isosurface share slider: surfaces made again this long after it stops
ORBITAL_CACHE = 24  # orbital grids kept (the ticked ones always)
FRAME_MS = 16  # the animation's timer (~60 frames per second; the display's rate caps it)
BOND_RADIUS = 0.11  # Angstrom
VECTOR_RADIUS = 0.055
HEAD_RADIUS = 0.13
VECTOR_COLOR = (0.96, 0.6, 0.05)
DEFECT_COLOR = (0.85, 0.2, 0.6)
VACANCY_ALPHA = 0.45  # a ghost atom at each missing atom of the vacancy: striped, in its element's colour
IMAGE_COLOR = (0.1, 0.7, 0.8)  # the image of the vectors under the applied operation
AXIS_COLOR = (0.2, 0.22, 0.28)
MIRROR_COLORS = ((0.86, 0.24, 0.2), (0.2, 0.62, 0.3), (0.25, 0.4, 0.85))  # σv1, σv2, σv3
PLANE_ALPHA, PLANE_ALPHA_APPLIED = 0.2, 0.42
PICK_COLOR = (1.0, 0.85, 0.1)
EXAGGERATION_RANGE = (1.0, 1000.0)  # the exaggeration slider (log)
# the help of the 3D view and the band diagram, behind their "?" badges (a hover tooltip would get in the way)
VIEW_HELP = ("Drag: turn. Shift-drag or right/middle drag: move. Wheel: zoom. Double click: the starting view.\n"
             "Click an atom: its distance from the defect and its real amplitude (top right).\n"
             "The magenta marker is the defect centre; the striped ghost atoms the vacancy's missing atoms (two for "
             "a divacancy); the orange vectors each atom's displacement at t = 0.")
BANDS_HELP = ("The modes as bands along the energy axis, one column per irrep (Ex and Ey side by side), coloured by "
              "how localized each mode is (dark: localized; the measure: Colour by, below).\n\nClick a band to "
              "tick or untick it: the ticked modes (blue) move the crystal together, each at its own frequency "
              "(the ratios kept; at speed 1 the slowest takes 2 s per period, or longer so that the fastest "
              "takes at least 0.5 s: a fast mode beside a slow one would flicker).\n"
              "Right click: select a band for its amplitude and phase without ticking it (the marker).\n\n"
              "Wheel: zoom the energy axis. Drag: move along it. Double click: all of it.")
_CONVENTION_TEXT = {"normalized": "normalized (Å)", "mass_weighted": "mass-weighted (Å·√amu)", "unweighted": "unweighted"}


def _gl_frame_class():
    """The OpenGL frame class (imported on use: pyopengltk and moderngl are the gui extra's)."""
    from pyopengltk import OpenGLFrame

    from spinlabs.gui.gl_scene import Renderer

    class PhononGLFrame(OpenGLFrame):
        def __init__(self, master, viewer, **kw):
            super().__init__(master, **kw)
            self.viewer = viewer
            self.renderer: Renderer | None = None
            self.ctx = None

        def tkMap(self, evt):
            with contextlib.redirect_stdout(io.StringIO()):  # pyopengltk prints its GLX set-up
                super().tkMap(evt)

        def tkResize(self, evt):
            with contextlib.redirect_stdout(io.StringIO()):
                super().tkResize(evt)

        def initgl(self):  # on map and every resize: the context once
            if self.renderer is not None or self.viewer.gl_error is not None:
                return
            try:
                import moderngl

                self.ctx = moderngl.create_context(require=330)
                self.renderer = Renderer(self.ctx, background=self.viewer.background)
            except Exception as exc:  # noqa: BLE001 -- no OpenGL 3.3: the tab says so
                self.viewer.gl_failed(exc)

        def redraw(self):
            if self.renderer is not None:
                self.viewer.draw_frame(self.renderer, (self.winfo_width(), self.winfo_height()))

    return PhononGLFrame


class PhononViewerTab(ttk.Frame):
    """One package's crystal and phonon modes (state: the package path and the view options)."""

    def __init__(self, master, app, key: str, title: str, state: dict):
        super().__init__(master, style="Card.TFrame")
        self.app, self.key, self.title = app, key, title
        self.path = str(state["path"])
        self.phonon_file = state.get("phonon_file")
        self.scene: PhononScene | None = None
        self.load_error: str | None = None
        self.gl_error: str | None = None
        self.background = tuple(int(app.palette.card[i:i + 2], 16) / 255 for i in (1, 3, 5))
        # options (state)
        self.active: list[int] = []  # ticked mode rows, in the order ticked
        self.params: dict[int, tuple[float, float]] = {}  # mode row -> (amplitude x step, phase in degrees)
        self.convention: str | None = state.get("convention")  # None: the package's
        self.exaggeration: float | None = state.get("exaggeration")  # None: automatic
        self.speed = float(state.get("speed", 1.0))
        self.playing = bool(state.get("playing", True))
        self.show_vectors = bool(state.get("vectors", True))
        self.vector_scale = float(state.get("vector_scale", 2.5))
        self.show_bonds = bool(state.get("bonds", True))
        self.show_cell = bool(state.get("cell", False))
        self.show_vacancies = bool(state.get("vacancies", True))
        self.focus = bool(state.get("focus", True))
        self.focus_radius = float(state.get("focus_radius", 3.0))
        self.focus_falloff = float(state.get("focus_falloff", 1.5))
        self.show_symmetry = bool(state.get("symmetry", False))
        self.operation: str = state.get("operation", "none")  # the operation applied (OPERATION_NAMES), or none
        self.move_by_image = bool(state.get("move_by_image", False))
        self._saved_modes = state.get("modes", [])  # [(label, amplitude, phase)], applied once loaded
        self.spectral = state.get("spectral", "J1") if state.get("spectral") in SPECTRAL_CHOICES else "J1"
        self.localization = state.get("localization", "ipr")
        if self.localization not in LOCALIZATION_MEASURES:
            self.localization = "ipr"
        self.spectral_status = ""  # computing, failed (with why), or what is shown
        self._spectral_poll: str | None = None
        self._own_session = None  # with a phonon file of the viewer's own: a session of its own (not the app's)
        # WAVECAR orbitals (state: the file, the ticked orbitals and how they are drawn)
        self.wavecar: str | None = state.get("wavecar")
        self.orbitals: list[tuple[int, int, int]] = [tuple(int(x) for x in o) for o in state.get("orbitals", [])]
        self.orbital_share = float(state.get("orbital_share", DEFAULT_SHARE))
        self.orbital_density = bool(state.get("orbital_density", False))
        self.orbital_opacity = float(state.get("orbital_opacity", DEFAULT_OPACITY))
        self.orbital_all = bool(state.get("orbital_all_bands", False))
        self.orbital_k = int(state.get("orbital_k", 0))
        self.band_table = None  # the WAVECAR's vasp.wavecar.BandTable once loaded
        self.orbital_status = ""
        self._orbital_slots: dict[tuple[int, int, int], int] = {}  # orbital -> its LOBE_COLORS slot
        self._fields: dict[tuple[int, int, int], object] = {}  # orbital -> OrbitalField (insertion: oldest first)
        self._surfaces: dict[tuple, list] = {}  # (orbital, share, density) -> [Surface]
        self._uploads: dict[str, np.ndarray | None] = {}  # GL surface key -> rows to upload (None: drop)
        self._orbital_job = 0  # the latest surface computation; older ones are dropped when they finish
        self._share_after: str | None = None
        # animation
        self.t = 0.0
        self.stopped = False  # Stop: the atoms at equilibrium until Play
        self._last = time.perf_counter()
        self._loop: str | None = None
        self._redraw_pending = False
        self._cell_drawn: bool | None = None
        self._motion = None  # (displacements, frequencies, phases, vectors) of the ticked modes
        self._positions: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self.picked: int | None = None
        self._press = None
        self.camera = None
        self._build()
        self._start_loading()

    # -- widgets ----------------------------------------------------------------------------------------

    def _build(self) -> None:
        tip = self.app._tip
        bar = ttk.Frame(self, style="Card.TFrame")
        bar.pack(fill=tk.X, padx=6, pady=(4, 2))
        self.play_button = ttk.Button(bar, text="Pause" if self.playing else "Play", width=7, command=self.toggle_play)
        self.play_button.pack(side=tk.LEFT)
        tip(self.play_button, "Start or pause the motion (space).")
        self.stop_button = ttk.Button(bar, text="Stop", width=6, command=self.stop)
        self.stop_button.pack(side=tk.LEFT, padx=(4, 0))
        tip(self.stop_button, "Stop the motion and put every atom at its equilibrium position (zero displacement; "
                              "the vectors stay). Play starts again from t = 0.")
        for text, command, hint in (
            ("Side", lambda: self.set_view("side"), "Look at the defect from the side: its C3 axis (z) up."),
            ("Along C3", lambda: self.set_view("axis"), "Look down the C3 axis (z) of the defect frame."),
            ("Reset view", lambda: self.set_view("reset"), "The starting view (also: double click)."),
        ):
            button = ttk.Button(bar, text=text, command=command)
            button.pack(side=tk.LEFT, padx=(4, 0))
            tip(button, hint)
        self.perspective_var = tk.BooleanVar(value=True)
        persp = ttk.Checkbutton(bar, text="Perspective", variable=self.perspective_var, command=self._perspective)
        persp.pack(side=tk.LEFT, padx=(8, 0))
        tip(persp, "Perspective or orthographic projection.")
        self.info = ttk.Label(bar, text="", style="CardMuted.TLabel")
        self.info.pack(side=tk.RIGHT)

        self.stage = ttk.Frame(self, style="Card.TFrame")
        self.stage.pack(fill=tk.BOTH, expand=True)
        self.message = ttk.Label(self.stage, text="Loading the phonon spectrum…", style="CardMuted.TLabel",
                                 anchor=tk.CENTER, justify=tk.CENTER, wraplength=600)
        self.message.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        self.gl = None
        try:
            frame_class = _gl_frame_class()
        except Exception as exc:  # noqa: BLE001 -- the gui extra's OpenGL packages are missing
            self.gl_error = f"The 3D view needs moderngl and pyopengltk (pip install 'spinlabs[gui]'): {exc}"
        else:
            self.gl = frame_class(self.stage, self, width=800, height=600)
            self.gl.bind("<ButtonPress-1>", lambda e: self._press_at(e, "orbit"))
            self.gl.bind("<Shift-ButtonPress-1>", lambda e: self._press_at(e, "pan"))
            self.gl.bind("<ButtonPress-2>", lambda e: self._press_at(e, "pan"))
            self.gl.bind("<ButtonPress-3>", lambda e: self._press_at(e, "pan"))
            for button in (1, 2, 3):
                self.gl.bind(f"<B{button}-Motion>", self._drag)
                self.gl.bind(f"<ButtonRelease-{button}>", self._release)
            self.gl.bind("<Double-Button-1>", lambda _e: self.set_view("reset"))
            self.gl.bind("<MouseWheel>", lambda e: self._zoom(-1 if e.delta > 0 else 1))
            self.gl.bind("<Button-4>", lambda _e: self._zoom(-1))
            self.gl.bind("<Button-5>", lambda _e: self._zoom(1))
            self.gl.bind("<space>", lambda _e: self.toggle_play())
            self.gl.bind("<Enter>", lambda _e: self.gl.focus_set())
            self.gl.bind("<Map>", lambda _e: self.after_idle(self._schedule), add="+")
            self.gl_help = HelpBadge(self.stage, self.gl, VIEW_HELP, palette=self.app.palette, family=self.app.family)
        if self.gl_error:
            self.message.configure(text=self.gl_error)
        self._build_controls()

    def _build_controls(self) -> None:
        tip = self.app._tip
        self.controls = ttk.Frame(self.app.view_tab, style="Card.TFrame")
        scroll = ScrollableFrame(self.controls, palette=self.app.palette)
        scroll.pack(fill=tk.BOTH, expand=True)
        body = scroll.content

        box = ttk.LabelFrame(body, text="Modes")
        box.pack(fill=tk.BOTH, padx=6, pady=4)
        self.bands = ModeBands(box, palette=self.app.palette, on_toggle=self._band_clicked,
                               on_select=self._select_mode, on_hover=self._band_hovered)
        self.bands.pack(fill=tk.X, padx=4, pady=4)
        self.bands_help = HelpBadge(box, self.bands, BANDS_HELP, palette=self.app.palette, family=self.app.family,
                                    wraplength=300)
        self.band_info = ttk.Label(box, text="", style="CardMuted.TLabel", wraplength=270)
        self.band_info.pack(anchor=tk.W, padx=6)
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=4, pady=(2, 0))
        ttk.Label(row, text="Colour by", style="Card.TLabel").pack(side=tk.LEFT)
        self.localization_var = tk.StringVar(value=LOCALIZATION_MEASURES[self.localization].name)
        measure = ttk.Combobox(row, textvariable=self.localization_var, state="readonly", width=20,
                               values=[m.name for m in LOCALIZATION_MEASURES.values()])
        measure.pack(side=tk.LEFT, padx=(6, 0), fill=tk.X, expand=True)
        measure.bind("<<ComboboxSelected>>", lambda _e: self._localization_changed())
        tip(measure, "How localized each mode is, for the band colours (dark: localized). w is each atom's share "
                     "of the mode, |e|² of the mass-weighted eigenvector.\n\n"
                     + "\n\n".join(f"{m.name}: {m.help}" for m in LOCALIZATION_MEASURES.values()))
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=4, pady=(2, 0))
        ttk.Label(row, text="Spectral function", style="Card.TLabel").pack(side=tk.LEFT)
        self.spectral_var = tk.StringVar(value=SPECTRAL_CHOICES[self.spectral])
        spectral = ttk.Combobox(row, textvariable=self.spectral_var, values=list(SPECTRAL_CHOICES.values()),
                                state="readonly", width=22)
        spectral.pack(side=tk.LEFT, padx=(6, 0), fill=tk.X, expand=True)
        spectral.bind("<<ComboboxSelected>>", lambda _e: self._spectral_changed())
        tip(spectral, "The package's spectral functions per channel beside the bands, along the same energy axis, "
                      "each scaled to its own maximum: J₁ = Σ|V|² g(ω − ωᵢ) of the first order, or the diagonal "
                      "J₂(ω, ω) of the pair weights the two-phonon rate integrates. Computed with a comparison's "
                      "default settings (cached; the comparison tab shows their sizes).")
        self.spectral_info = ttk.Label(box, text="", style="CardMuted.TLabel", wraplength=270)
        self.spectral_info.pack(anchor=tk.W, padx=6)
        self.focused: int | None = None  # the mode whose amplitude and phase the fields below set
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=4, pady=(0, 4))
        clear = ttk.Button(row, text="Untick all", command=self.clear_modes)
        clear.pack(side=tk.LEFT, expand=True, fill=tk.X)
        partners = ttk.Button(row, text="Tick its partners", command=self.tick_partners)
        partners.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
        tip(partners, "Tick the selected mode's degenerate partners (the modes of its irrep at the same energy).")
        grid = ttk.Frame(box, style="Card.TFrame")
        grid.pack(fill=tk.X, padx=4, pady=(0, 4))
        ttk.Label(grid, text="Amplitude (× step)", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.amp_var = tk.StringVar(value="1")
        amp = ttk.Spinbox(grid, from_=0.0, to=20.0, increment=0.25, textvariable=self.amp_var, width=7,
                          command=self._mode_params_changed)
        amp.grid(row=0, column=1, sticky="w", padx=4)
        amp.bind("<Return>", lambda _e: self._mode_params_changed())
        tip(amp, "The selected mode's amplitude in units of the step its perturbed structures were made with.")
        ttk.Label(grid, text="Phase (°)", style="Card.TLabel").grid(row=1, column=0, sticky="w")
        self.phase_var = tk.DoubleVar(value=0.0)
        phase = ttk.Scale(grid, from_=0.0, to=360.0, variable=self.phase_var,
                          command=lambda _v: self._mode_params_changed())
        phase.grid(row=1, column=1, sticky="ew", padx=4)
        self.phase_label = ttk.Label(grid, text="0°", style="CardMuted.TLabel", width=5)
        self.phase_label.grid(row=1, column=2, sticky="w")
        grid.columnconfigure(1, weight=1)
        tip(phase, "The selected mode's phase: two degenerate partners 90° apart make a rotating motion.")

        box = ttk.LabelFrame(body, text="Displacement")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.convention_var = tk.StringVar(value="")
        convention = ttk.Combobox(box, textvariable=self.convention_var, state="readonly",
                                  values=[_CONVENTION_TEXT[c] for c in DISPLACEMENTS])
        convention.pack(fill=tk.X, padx=6, pady=2)
        convention.bind("<<ComboboxSelected>>", lambda _e: self._convention_changed())
        tip(convention, "How a mode displaces the atoms, as the perturbed structures are made "
                        "(spinlabs.vasp.structures):\nnormalized: the same Cartesian length (the step, Å) along "
                        "every mode\nmass-weighted: Q e/√m, Q the step in Å·√amu (light atoms move more)\n"
                        "unweighted: step × e\nIt starts as the package's.")
        self.package_label = ttk.Label(box, text="", style="CardMuted.TLabel", wraplength=260)
        self.package_label.pack(anchor=tk.W, padx=6, pady=(0, 2))

        box = ttk.LabelFrame(body, text="Motion")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.exag_label = ttk.Label(box, text="", style="Card.TLabel")
        self.exag_label.pack(anchor=tk.W, padx=6)
        lo, hi = np.log10(EXAGGERATION_RANGE)
        self.exag_var = tk.DoubleVar(value=1.0)
        exag = ttk.Scale(box, from_=lo, to=hi, variable=self.exag_var, command=lambda _v: self._exaggeration_moved())
        exag.pack(fill=tk.X, padx=6)
        auto = ttk.Button(box, text="Automatic exaggeration", command=self.auto_exaggeration)
        auto.pack(fill=tk.X, padx=6, pady=2)
        tip(exag, "How many times the real displacement is drawn (the steps are hundredths of an Å). Automatic: a "
                  "typical mode's largest atom moves 0.35 Å; it stays when the convention changes, so the "
                  "conventions compare.")
        self.speed_label = ttk.Label(box, text="", style="Card.TLabel")
        self.speed_label.pack(anchor=tk.W, padx=6, pady=(4, 0))
        self.speed_var = tk.DoubleVar(value=np.log10(self.speed))
        speed = ttk.Scale(box, from_=-1.0, to=np.log10(4.0), variable=self.speed_var,
                          command=lambda _v: self._speed_moved())
        speed.pack(fill=tk.X, padx=6, pady=(0, 4))
        tip(speed, "Animation speed (the modes' frequency ratios stay).")

        box = ttk.LabelFrame(body, text="Focus region")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.focus_var = tk.BooleanVar(value=self.focus)
        focus = ttk.Checkbutton(box, text="Fade with distance from the defect", variable=self.focus_var,
                                command=self._focus_changed)
        focus.pack(anchor=tk.W, padx=6)
        tip(focus, "Atoms, bonds and vectors farther from the defect centre than the radius fade out over the "
                   "falloff distance (the magenta marker is the centre).")
        self.radius_label = ttk.Label(box, text="", style="Card.TLabel")
        self.radius_label.pack(anchor=tk.W, padx=6)
        self.radius_var = tk.DoubleVar(value=self.focus_radius)
        ttk.Scale(box, from_=0.0, to=20.0, variable=self.radius_var, command=lambda _v: self._focus_changed()).pack(
            fill=tk.X, padx=6)
        self.falloff_label = ttk.Label(box, text="", style="Card.TLabel")
        self.falloff_label.pack(anchor=tk.W, padx=6)
        self.falloff_var = tk.DoubleVar(value=self.focus_falloff)
        ttk.Scale(box, from_=0.3, to=8.0, variable=self.falloff_var, command=lambda _v: self._focus_changed()).pack(
            fill=tk.X, padx=6, pady=(0, 4))

        box = ttk.LabelFrame(body, text="Show")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.vectors_var = tk.BooleanVar(value=self.show_vectors)
        ttk.Checkbutton(box, text="Mode vectors", variable=self.vectors_var, command=self._show_changed).pack(
            anchor=tk.W, padx=6)
        self.vector_label = ttk.Label(box, text="", style="Card.TLabel")
        self.vector_label.pack(anchor=tk.W, padx=6)
        self.vector_var = tk.DoubleVar(value=self.vector_scale)
        vec = ttk.Scale(box, from_=0.5, to=8.0, variable=self.vector_var, command=lambda _v: self._show_changed())
        vec.pack(fill=tk.X, padx=6)
        tip(vec, "The vectors: each atom's displacement at t = 0 (the ticked modes at their phases), drawn this many "
                 "times longer than the exaggerated displacement, from the moving atom's surface.")
        self.bonds_var = tk.BooleanVar(value=self.show_bonds)
        ttk.Checkbutton(box, text="Bonds", variable=self.bonds_var, command=self._show_changed).pack(anchor=tk.W,
                                                                                                   padx=6)
        self.vacancies_var = tk.BooleanVar(value=self.show_vacancies)
        vacancies = ttk.Checkbutton(box, text="Vacancies", variable=self.vacancies_var, command=self._show_changed)
        vacancies.pack(anchor=tk.W, padx=6)
        tip(vacancies, "A striped ghost atom at each missing atom of the defect, in its element's colour and size "
                       "(the element the atoms around it bond to): one for a vacancy, two for a divacancy (their "
                       "lattice sites, one bond length apart about the defect centre; a site an impurity sits on "
                       "gets none). A single vacancy's is the centroid of its under-coordinated neighbours, the "
                       "defect centre itself.")
        self.cell_var = tk.BooleanVar(value=self.show_cell)
        ttk.Checkbutton(box, text="Cell (centred on the defect)", variable=self.cell_var,
                        command=self._show_changed).pack(anchor=tk.W, padx=6, pady=(0, 4))
        self._build_orbitals(body)
        self._build_symmetry(body)
        self._update_labels()

    def _build_orbitals(self, body) -> None:
        tip = self.app._tip
        box = ttk.LabelFrame(body, text="Orbitals (WAVECAR)")
        box.pack(fill=tk.X, padx=6, pady=4)
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill=tk.X, padx=4, pady=(2, 0))
        load = ttk.Button(row, text="Load WAVECAR…", command=self.choose_wavecar)
        load.pack(side=tk.LEFT, expand=True, fill=tk.X)
        tip(load, "A WAVECAR of the same supercell as the phonons (vasp_std or vasp_gam, spin-polarised or not), e.g. "
                  "the ground-state run's. Its orbitals are drawn at that run's structure, centred and turned like "
                  "the atoms; they stay still while the atoms move (Stop shows the atoms at equilibrium).")
        clear = ttk.Button(row, text="Untick all", command=self.clear_orbitals)
        clear.pack(side=tk.LEFT, padx=(4, 0))
        self.wavecar_label = ttk.Label(box, text="No WAVECAR loaded.", style="CardMuted.TLabel", wraplength=270)
        self.wavecar_label.pack(anchor=tk.W, padx=6, pady=(2, 0))
        self.kpoint_row = ttk.Frame(box, style="Card.TFrame")  # packed only with more than one k-point
        ttk.Label(self.kpoint_row, text="k-point", style="Card.TLabel").pack(side=tk.LEFT)
        self.kpoint_var = tk.StringVar(value="")
        self.kpoint_box = ttk.Combobox(self.kpoint_row, textvariable=self.kpoint_var, state="readonly", width=24)
        self.kpoint_box.pack(side=tk.LEFT, padx=(6, 0), fill=tk.X, expand=True)
        self.kpoint_box.bind("<<ComboboxSelected>>", lambda _e: self._kpoint_changed())
        self.orbital_tables = ttk.Frame(box, style="Card.TFrame")
        self.orbital_tables.pack(fill=tk.X, padx=4, pady=2)
        self.orbital_trees = []
        self.orbital_heads = []
        for spin in range(2):
            column = ttk.Frame(self.orbital_tables, style="Card.TFrame")
            column.grid(row=0, column=spin, sticky="nsew", padx=(0, 2) if spin == 0 else (2, 0))
            head = ttk.Label(column, text=f"Spin {SPIN_NAMES[spin]}", style="Card.TLabel")
            head.pack(anchor=tk.W)
            tree = ttk.Treeview(column, columns=("band", "energy", "occ"), show="headings", height=10,
                                selectmode="none")
            for name, text, width in (("band", "Band", 40), ("energy", "E (eV)", 56), ("occ", "Occ", 32)):
                tree.heading(name, text=text)
                tree.column(name, width=width, anchor=tk.E, stretch=False)
            for slot, (plus, _minus) in enumerate(LOBE_COLORS):
                light = tuple(0.5 + 0.5 * c for c in plus)
                tree.tag_configure(f"on{slot}", background="#%02x%02x%02x" % tuple(int(255 * c) for c in light),
                                   foreground="#1c1c1c")  # dark on the light row in either theme
            tree.tag_configure("empty", foreground=self.app.palette.muted)
            tree.pack(fill=tk.X)
            tree.bind("<Button-1>", lambda e, sp=spin: self._orbital_clicked(sp, e))
            tip(tree, "Click a band to tick or untick its orbital (several at once, each in its own colours: the "
                      "row's colour is its + lobe). E: the band's eigenvalue, Occ its occupation in the run.")
            self.orbital_trees.append(tree)
            self.orbital_heads.append(column)
        self.orbital_tables.columnconfigure(0, weight=1)
        self.orbital_tables.columnconfigure(1, weight=1)
        self.orbital_all_var = tk.BooleanVar(value=self.orbital_all)
        every = ttk.Checkbutton(box, text="List every band", variable=self.orbital_all_var,
                                command=self._orbital_list_changed)
        every.pack(anchor=tk.W, padx=6)
        tip(every, f"Every band of the WAVECAR, or only those around the gap ({GAP_WINDOW} below the highest "
                   f"occupied band of each spin and {GAP_WINDOW} above).")
        self.orbital_density_var = tk.BooleanVar(value=self.orbital_density)
        dens = ttk.Checkbutton(box, text="|ψ|² instead of ψ (± lobes)", variable=self.orbital_density_var,
                               command=self._orbital_mode_changed)
        dens.pack(anchor=tk.W, padx=6)
        tip(dens, "ψ: the orbital's + and − lobes in two colours (a complex orbital turned by the global phase "
                  "that makes it as real as possible). |ψ|²: one surface of the density, in the + colour.")
        self.share_label = ttk.Label(box, text="", style="Card.TLabel")
        self.share_label.pack(anchor=tk.W, padx=6, pady=(2, 0))
        self.share_var = tk.DoubleVar(value=self.orbital_share)
        share = ttk.Scale(box, from_=0.1, to=0.95, variable=self.share_var, command=lambda _v: self._share_moved())
        share.pack(fill=tk.X, padx=6)
        tip(share, "The isovalue, as the share of |ψ|² inside the surface (the same setting suits every orbital). "
                   "The pseudo-orbital: the plane-wave part, without the PAW augmentation near the cores.")
        self.opacity_label = ttk.Label(box, text="", style="Card.TLabel")
        self.opacity_label.pack(anchor=tk.W, padx=6)
        self.opacity_var = tk.DoubleVar(value=self.orbital_opacity)
        ttk.Scale(box, from_=0.15, to=1.0, variable=self.opacity_var,
                  command=lambda _v: self._opacity_moved()).pack(fill=tk.X, padx=6)
        self.orbital_info = ttk.Label(box, text="", style="CardMuted.TLabel", wraplength=270)
        self.orbital_info.pack(anchor=tk.W, padx=6, pady=(0, 4))
        self._show_orbital_tables()

    def _build_symmetry(self, body) -> None:
        tip = self.app._tip
        box = self.symmetry_box = ttk.LabelFrame(body, text="Symmetry (C3v)")
        box.pack(fill=tk.X, padx=6, pady=4)
        self.symmetry_var = tk.BooleanVar(value=self.show_symmetry)
        show = ttk.Checkbutton(box, text="Show the C3 axis and mirror planes", variable=self.symmetry_var,
                               command=self._symmetry_changed)
        show.pack(anchor=tk.W, padx=6)
        tip(show, "The defect frame's symmetry elements through the defect centre: the C3 axis (z) and the three "
                  "σv mirror planes, each in its colour. σv2 is the alignment mirror: in an aligned phonon file "
                  "each E pair is even (Ex or Ey) and odd under it.")
        legend = ttk.Frame(box, style="Card.TFrame")
        legend.pack(fill=tk.X, padx=6, pady=(0, 2))
        for k, (name, color) in enumerate(zip(OPERATION_NAMES[3:], MIRROR_COLORS)):
            swatch = tk.Label(legend, text="  ", background="#%02x%02x%02x" % tuple(int(255 * c) for c in color))
            swatch.grid(row=0, column=2 * k, padx=(0, 3))
            text = name + (" (align)" if k + 3 == ALIGNMENT_MIRROR else "")
            ttk.Label(legend, text=text, style="Card.TLabel").grid(row=0, column=2 * k + 1, sticky="w", padx=(0, 8))
        ttk.Label(box, text="Apply operation", style="Card.TLabel").pack(anchor=tk.W, padx=6, pady=(4, 0))
        self.operation_var = tk.StringVar(value=self.operation)
        operation = ttk.Combobox(box, textvariable=self.operation_var, state="readonly",
                                 values=("none", *OPERATION_NAMES))
        operation.pack(fill=tk.X, padx=6, pady=2)
        operation.bind("<<ComboboxSelected>>", lambda _e: self._symmetry_changed())
        tip(operation, "Draw the image of the mode vectors under an operation (cyan) beside the vectors (orange): "
                       "where the ticked modes are even under it the two coincide, where odd they point opposite. "
                       "A mirror's plane and C3's axis are drawn stronger.")
        self.image_var = tk.BooleanVar(value=self.move_by_image)
        image = ttk.Checkbutton(box, text="Move the atoms by the image", variable=self.image_var,
                                command=self._symmetry_changed)
        image.pack(anchor=tk.W, padx=6)
        tip(image, "Animate the image of the motion under the applied operation instead of the motion itself. "
                   "The orange vectors then follow the image and the cyan ones show the original.")
        ttk.Label(box, text="Characters ⟨e|Ô e⟩ / ⟨e|e⟩ of the ticked modes", style="Card.TLabel").pack(
            anchor=tk.W, padx=6, pady=(4, 0))
        columns = ("mode", *OPERATION_NAMES)
        self.char_table = ttk.Treeview(box, columns=columns, show="headings", height=4, selectmode="none")
        for name in columns:
            self.char_table.heading(name, text=name if name != "mode" else "Mode")
            self.char_table.column(name, width=58 if name == "mode" else 40, anchor=tk.E, stretch=False)
        self.char_table.pack(fill=tk.X, padx=6, pady=2)
        tip(self.char_table, "Each ticked mode's overlap with its own image under each operation (the irrep "
                             "characters per component): A1 all +1, A2 −1 under the mirrors; an aligned E pair "
                             "±1.00 under σv2. Computed from the eigenvectors in the viewer's defect frame "
                             "(symmetry.mirror_overlaps gives the same).")
        self.symmetry_note = ttk.Label(box, text="", style="CardMuted.TLabel", wraplength=270)
        self.symmetry_note.pack(anchor=tk.W, padx=6, pady=(0, 4))
        self._symmetry_widgets = (show, operation, image)

    # -- loading ----------------------------------------------------------------------------------------

    def _start_loading(self) -> None:
        result: dict = {}
        path, phonon_file, title = self.path, self.phonon_file, self.title

        def work():  # holds no Tk object: one released here (the tab closed meanwhile) would break Tk
            try:
                result["scene"] = load_package_scene(path, phonon_file, title=title)
            except Exception as exc:  # noqa: BLE001 -- shown in the tab
                LOGGER.exception("cannot load the phonons of %s", path)
                result["error"] = f"{type(exc).__name__}: {exc}"

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def poll():
            if thread.is_alive():
                self.after(100, poll)
                return
            if "error" in result:
                self.load_error = result["error"]
                self.message.configure(text=f"Cannot show the phonons of {self.title}:\n{self.load_error}")
                return
            self._loaded(result["scene"])

        self.after(100, poll)

    def _loaded(self, scene: PhononScene) -> None:
        from spinlabs.gui.gl_scene import Camera

        self.scene = scene
        self._colors, self._radii = scene.colors, scene.radii
        self._radius = float(np.linalg.norm(scene.positions, axis=1).max()) + 2.0
        self.camera = Camera(target=np.zeros(3), distance=self._fit_distance())
        if self.convention not in DISPLACEMENTS:
            self.convention = scene.convention
        if self.exaggeration is None:
            self.exaggeration = scene.auto_exaggeration()
        index = {int(label): i for i, label in enumerate(scene.labels)}
        for item in self._saved_modes:
            label, amplitude, phase = (list(item) + [1.0, 0.0])[:3]
            if int(label) in index:
                row = index[int(label)]
                self.params[row] = (float(amplitude), float(phase))
                self.active.append(row)
        measure = LOCALIZATION_MEASURES[self.localization]
        self.bands.set_modes(scene.frequencies_mev, self._localization_values(), scene.symmetries,
                             localized_high=measure.localized_high, log=measure.log)
        self.bands.ticked = set(self.active)
        self.bands.redraw()
        self._symmetry_ready()
        self.sync_controls()
        self._show_spectral()
        self._motion = None
        if self.gl is not None and self.gl_error is None:
            self.message.place_forget()
            self.gl.pack(fill=tk.BOTH, expand=True)
            self.gl_help.raise_over_target()
        self._report()
        self._schedule()
        if self.wavecar:
            self.load_wavecar(self.wavecar, restoring=True)

    # -- spectral functions -----------------------------------------------------------------------------

    def _spectral_changed(self) -> None:
        names = {text: key for key, text in SPECTRAL_CHOICES.items()}
        self.spectral = names.get(self.spectral_var.get(), "J1")
        self._show_spectral()
        self.app._save_state()

    def _spectral_session(self):
        """The production session of this package (the app's, shared with the comparisons), or None when the
        path is no production package."""
        from spinlabs.gui.production import ProductionSession
        from spinlabs.utils import resolve_path

        find = getattr(self.app, "production_package_at", None)
        package = find(self.path) if find is not None else None
        if package is None:
            return None
        if not self.phonon_file:
            return self.app.production_session(package)
        if self._own_session is None:
            self._own_session = ProductionSession(package, phonon_file=resolve_path(self.phonon_file))
        return self._own_session

    def _set_spectral_status(self, text: str) -> None:
        self.spectral_status = text
        self.spectral_info.configure(text=text)

    def _show_spectral(self) -> None:
        """The spectral strip beside the bands: drawn when computed, else queued on the app's worker and polled."""
        from spinlabs.gui.production import CHANNELS, Settings

        self._spectral_poll = None
        if self.scene is None:
            return
        if self.spectral == "off":
            self.bands.set_spectra(None)
            self._set_spectral_status("")
            return
        try:
            session = self._spectral_session()
        except Exception as exc:  # noqa: BLE001 -- shown below the bands
            session, problem = None, f"{type(exc).__name__}: {exc}"
        else:
            problem = "not a registered production package: no spectral functions"
        if session is None:
            self.bands.set_spectra(None)
            self._set_spectral_status(problem)
            return
        try:
            result = session.get("spectral", Settings(), executor=getattr(self.app, "executor", None))
        except RuntimeError as exc:
            self.bands.set_spectra(None, note="failed")
            self._set_spectral_status(f"Spectral functions failed: {exc}")
            return
        if result is None:
            self.bands.set_spectra(None, note="computing…")
            self._set_spectral_status("Computing the spectral functions (cached once done)…")
            self._spectral_poll = self.after(SPECTRAL_POLL_MS, self._show_spectral)
            return
        part = result.get(SPECTRAL_PART[self.spectral]) or {}
        curves = [(CHANNEL_NAMES[ch], CHANNEL_COLORS[ch], *part[ch]) for ch in CHANNELS if ch in part]
        if curves:
            sticks, waiting = self._coupling_sticks(session, self.spectral)
            self.bands.set_spectra(curves, sticks=sticks)
            if waiting:
                self._spectral_poll = self.after(SPECTRAL_POLL_MS, self._show_spectral)
            what = f"; sticks: {STICK_TEXT[self.spectral]} per mode" if sticks else ""
            self._set_spectral_status(f"{SPECTRAL_CHOICES[self.spectral]}, σ = {Settings().sigma:g} meV{what}; "
                                      "each channel scaled to its maximum.")
        else:
            self.bands.set_spectra(None, note="none")
            self._set_spectral_status(f"This package has no {SPECTRAL_CHOICES[self.spectral]}.")

    def _coupling_sticks(self, session, spectral: str = "J1"):
        """(sticks, waiting): per channel at each mode's energy, for J1 the first-order |V_i|^2 it is smeared
        from, for J2 the diagonal pair weights |V2_ii|^2 (TransitionRate.pair_weights); None and waiting=True while
        the couplings are loaded on the app's worker, None alone when they failed."""
        from spinlabs.gui.production import CHANNELS, Settings

        try:
            c = session.get("couplings", Settings(), executor=getattr(self.app, "executor", None))
        except RuntimeError:
            return None, False
        if c is None:
            return None, True
        if spectral == "J2":
            source = {ch: np.abs(np.diag(np.asarray(v, float))) ** 2 for ch, v in c.second.items()
                      if np.ndim(v) == 2}
        else:
            source = {ch: np.asarray(v, float) ** 2 for ch, v in c.first.items()}
        return [(CHANNEL_COLORS[ch], c.frequencies, source[ch]) for ch in CHANNELS if ch in source], False

    def gl_failed(self, exc) -> None:
        self.gl_error = f"OpenGL 3.3 is not available for the 3D view: {exc}"
        LOGGER.warning(self.gl_error)
        if self.gl is not None:
            self.gl.pack_forget()
        self.message.configure(text=self.gl_error)
        self.message.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

    def _localization_values(self) -> np.ndarray:
        return self.scene.localization(self.localization, self.focus_radius)

    def _localization_changed(self) -> None:
        names = {m.name: key for key, m in LOCALIZATION_MEASURES.items()}
        self.localization = names.get(self.localization_var.get(), "ipr")
        self._recolor_bands()
        self.app._save_state()

    def _recolor_bands(self) -> None:
        if self.scene is None:
            return
        measure = LOCALIZATION_MEASURES[self.localization]
        self.bands.set_values(self._localization_values(), localized_high=measure.localized_high, log=measure.log)
        self._band_hovered(None)
        self._report()

    def _fit_distance(self) -> float:
        """The camera distance that fits the focus region (with the focus off: the cell, at most 14 Å out)."""
        radius = min(self._radius, 14.0)
        if self.focus:
            radius = min(radius, self.focus_radius + 2 * self.focus_falloff + 1.5)
        return float(radius / np.sin(np.radians(15.0)))

    # -- modes ------------------------------------------------------------------------------------------

    def _mode_text(self, row: int) -> str:
        s = self.scene
        measure = LOCALIZATION_MEASURES[self.localization]
        value = measure.fmt.format(float(self.bands.values[row])) if len(self.bands.values) > row else "?"
        return (f"mode {int(s.labels[row])} · {s.symmetries[row] or '?'} · {s.frequencies_mev[row]:.2f} meV · "
                f"{measure.short} {value}")

    def _band_hovered(self, row: int | None) -> None:
        if self.scene is None:
            return
        if row is None:
            row = self.focused
        self.band_info.configure(text=self._mode_text(row) if row is not None else "")

    def _band_clicked(self, row: int) -> None:
        self._select_mode(row)
        self._toggle_mode(row)

    def _select_mode(self, row: int) -> None:
        self.focused = row
        self.bands.selected = row
        self._mode_selected()
        self.bands.redraw()
        self.band_info.configure(text=self._mode_text(row))

    def _toggle_mode(self, row: int | None, on: bool | None = None) -> None:
        if row is None or self.scene is None:
            return
        on = (row not in self.active) if on is None else on
        if on and row not in self.active:
            self.active.append(row)
        elif not on and row in self.active:
            self.active.remove(row)
        self.bands.ticked = set(self.active)
        self.bands.redraw()
        self._modes_changed()

    def clear_modes(self) -> None:
        for row in list(self.active):
            self._toggle_mode(row, False)

    def tick_partners(self) -> None:
        """Tick the selected mode's degenerate partners: its irrep at the same energy (within 0.05 meV)."""
        row = self.focused
        if row is None or self.scene is None:
            return
        s = self.scene
        same = np.flatnonzero((np.abs(s.frequencies_mev - s.frequencies_mev[row]) < 0.05)
                              & (np.array([sym[:1] for sym in s.symmetries]) == s.symmetries[row][:1]))
        for other in same:
            self._toggle_mode(int(other), True)

    def _mode_selected(self) -> None:
        row = self.focused
        if row is None:
            return
        amplitude, phase = self.params.get(row, (1.0, 0.0))
        self._setting = True
        self.amp_var.set(f"{amplitude:g}")
        self.phase_var.set(phase)
        self.phase_label.configure(text=f"{phase:.0f}°")
        self._setting = False

    def _mode_params_changed(self) -> None:
        if getattr(self, "_setting", False):
            return
        row = self.focused
        phase = float(self.phase_var.get())
        self.phase_label.configure(text=f"{phase:.0f}°")
        if row is None:
            return
        try:
            amplitude = max(0.0, float(self.amp_var.get()))
        except ValueError:
            return
        self.params[row] = (amplitude, phase)
        if row in self.active:
            self._modes_changed()

    def _modes_changed(self) -> None:
        self._motion = None
        self._update_info()
        self._fill_characters()
        self._report()
        self.request_redraw()
        self.app._save_state()

    def _motion_arrays(self):
        """(displacements (K, N, 3), frequencies, phases (rad), vectors (N, 3)) of the ticked modes, real size."""
        if self._motion is None:
            s = self.scene
            rows = list(self.active)
            params = [self.params.get(r, (1.0, 0.0)) for r in rows]
            disp = s.displacements([(r, a) for r, (a, _p) in zip(rows, params)], self.convention)
            phases = np.radians([p for _a, p in params]) if rows else np.zeros(0)
            vectors = (np.tensordot(np.cos(phases), disp, axes=1) if rows else np.zeros_like(s.positions))
            k = self._operation_index()
            if k is not None and self.move_by_image and rows:
                disp = apply_operation(disp, s.operations[k], s.mappings[k])
                vectors = apply_operation(vectors, s.operations[k], s.mappings[k])
            self._motion = (disp, s.frequencies_mev[rows] if rows else np.zeros(0), phases, vectors)
        return self._motion

    # -- symmetry ---------------------------------------------------------------------------------------

    def _symmetry_ready(self) -> None:
        s = self.scene
        if s.operations is None:
            for widget in self._symmetry_widgets:
                widget.configure(state=tk.DISABLED)
            self.symmetry_note.configure(text="No C3v defect frame for this structure: no symmetry operations.")
            self.show_symmetry, self.operation = False, "none"
            return
        note = f"Atoms mapped exactly (largest miss {s.mapping_error:.1e} Å)." if s.mapping_error < 0.05 else (
            f"The structure is only nearly symmetric: an atom misses its image by up to {s.mapping_error:.2f} Å.")
        self.symmetry_note.configure(text=note)
        self._fill_characters()

    def _operation_index(self) -> int | None:
        return OPERATION_NAMES.index(self.operation) if self.operation in OPERATION_NAMES else None

    def _symmetry_changed(self) -> None:
        self.show_symmetry = bool(self.symmetry_var.get())
        self.operation = self.operation_var.get() or "none"
        self.move_by_image = bool(self.image_var.get())
        self._motion = None
        self.request_redraw()
        self.app._save_state()

    def _fill_characters(self) -> None:
        table = self.char_table
        table.delete(*table.get_children())
        s = self.scene
        if s is None or s.operations is None or not self.active:
            return
        chars = characters(s.eigenvectors[list(self.active)], s.operations, s.mappings)
        for row, values in zip(self.active, chars):
            label = f"{int(s.labels[row])} {s.symmetries[row]}".strip()
            table.insert("", tk.END, values=(label, *[f"{v:+.2f}" for v in values]))
        table.configure(height=max(2, min(len(self.active), 6)))

    # -- orbitals ---------------------------------------------------------------------------------------

    def choose_wavecar(self) -> None:
        from tkinter import filedialog

        from spinlabs.utils import resolve_path

        start = Path(self.wavecar).parent if self.wavecar else resolve_path(self.path).parent
        path = filedialog.askopenfilename(parent=self, title="WAVECAR of the same supercell",
                                          initialdir=str(start) if start.is_dir() else None)
        if path:
            self.load_wavecar(path)

    def load_wavecar(self, path, restoring: bool = False) -> None:
        """Read the WAVECAR's bands (not its coefficients) in a thread and check its cell against the scene's."""
        from spinlabs.utils import resolve_path
        from spinlabs.vasp.wavecar import read_band_table

        if self.scene is None:
            return
        path = str(resolve_path(path))
        lattice, rotation = self.scene.lattice, self.scene.rotation
        result: dict = {}

        def work():
            try:
                table = read_band_table(path)
                check_cell(table, lattice, rotation)
                result["table"] = table
            except Exception as exc:  # noqa: BLE001 -- shown under the button
                LOGGER.warning("cannot load the WAVECAR %s: %s", path, exc)
                result["error"] = f"{type(exc).__name__}: {exc}"

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.wavecar_label.configure(text=f"Reading {path}…")

        def poll():
            if thread.is_alive():
                self.after(ORBITAL_POLL_MS, poll)
                return
            if "error" in result:
                self.wavecar_label.configure(text=f"Cannot use {path}:\n{result['error']}")
                if not restoring:
                    return
                self.band_table = None
            else:
                self._wavecar_loaded(path, result["table"], restoring)
            self._show_orbital_tables()
            self.app._save_state()

        self.after(ORBITAL_POLL_MS, poll)

    def _wavecar_loaded(self, path: str, table, restoring: bool) -> None:
        if not restoring:  # another file: its orbitals start unticked
            for orbital in list(self.orbitals):
                self._drop_orbital(orbital)
            self.orbitals = []
            self.orbital_k = 0
        self.wavecar, self.band_table = path, table
        self._fields.clear()
        self._surfaces.clear()
        h = table.header
        self.orbitals = [o for o in self.orbitals if o[0] < h.nspin and 1 <= o[1] <= h.nb and o[2] < h.nk]
        self.orbital_k = min(self.orbital_k, h.nk - 1)
        self._orbital_slots = {}
        for orbital in self.orbitals:
            self._orbital_slots[orbital] = self._free_slot()
        kind = "vasp_gam (real orbitals)" if table.storage == "gam" else "vasp_std"
        self.wavecar_label.configure(text=f"{path}\n{h.nspin} spin{'s' if h.nspin > 1 else ''}, {h.nb} bands, "
                                          f"{h.nk} k-point{'s' if h.nk > 1 else ''}, {kind}, ENCUT {table.encut:g} eV")
        self._update_orbitals()

    def _show_orbital_tables(self) -> None:
        """Fill the spin columns (the down one only for a spin-polarised WAVECAR) and the k-point chooser."""
        table = self.band_table
        nspin = table.header.nspin if table is not None else 2
        if nspin > 1:
            self.orbital_heads[1].grid()
        else:
            self.orbital_heads[1].grid_remove()
        for tree in self.orbital_trees:
            tree.delete(*tree.get_children())
        if table is None:
            self.kpoint_row.pack_forget()
            self._update_orbital_labels()
            return
        if table.header.nk > 1:
            values = [f"{k + 1}: ({', '.join(f'{x:.3f}' for x in table.kpoints[k])})" for k in range(table.header.nk)]
            self.kpoint_box.configure(values=values)
            self.kpoint_var.set(values[self.orbital_k])
            self.kpoint_row.pack(fill=tk.X, padx=4, pady=(2, 0), before=self.orbital_tables)
        else:
            self.kpoint_row.pack_forget()
        k = self.orbital_k
        bands = listed_bands(table, k, None if self.orbital_all else GAP_WINDOW)
        for spin in range(nspin):
            tree = self.orbital_trees[spin]
            for band in bands:
                occ = float(table.occupations[spin, k, band - 1])
                tree.insert("", tk.END, iid=str(band), values=(band, f"{table.eigenvalues[spin, k, band - 1]:.3f}",
                                                                f"{occ:.1f}"), tags=self._row_tags(spin, band, occ))
        # the highest occupied band of each spin in view, with the empty ones above it
        for spin in range(nspin):
            occupied = [b for b in bands if table.occupations[spin, k, b - 1] > 0.5]
            if occupied:
                self.orbital_trees[spin].see(str(min(occupied[-1] + 3, bands[-1])))
        self._update_orbital_labels()

    def _row_tags(self, spin: int, band: int, occ: float) -> tuple[str, ...]:
        orbital = (spin, band, self.orbital_k)
        if orbital in self._orbital_slots:
            return (f"on{self._orbital_slots[orbital] % len(LOBE_COLORS)}",)
        return () if occ > 0.5 else ("empty",)

    def _free_slot(self) -> int:
        used = set(self._orbital_slots.values())
        return next(slot for slot in range(len(LOBE_COLORS) + len(used) + 1) if slot not in used)

    def _orbital_clicked(self, spin: int, event) -> str:
        tree = self.orbital_trees[spin]
        if tree.identify_region(event.x, event.y) == "heading":
            return "break"
        row = tree.identify_row(event.y)
        if row and self.band_table is not None:
            self.toggle_orbital((spin, int(row), self.orbital_k))
        return "break"

    def toggle_orbital(self, orbital: tuple[int, int, int]) -> None:
        if orbital in self.orbitals:
            self.orbitals.remove(orbital)
            self._drop_orbital(orbital)
        else:
            self.orbitals.append(orbital)
            self._orbital_slots[orbital] = self._free_slot()
        self._refresh_row(orbital)
        self._update_orbitals()
        self.app._save_state()

    def _refresh_row(self, orbital: tuple[int, int, int]) -> None:
        spin, band, k = orbital
        tree = self.orbital_trees[spin]
        if k == self.orbital_k and tree.exists(str(band)) and self.band_table is not None:
            occ = float(self.band_table.occupations[spin, k, band - 1])
            tree.item(str(band), tags=self._row_tags(spin, band, occ))

    def _drop_orbital(self, orbital: tuple[int, int, int]) -> None:
        self._orbital_slots.pop(orbital, None)
        for sign in (1, -1):
            self._uploads[self._gl_key(orbital, sign)] = None
        self.request_redraw()

    def clear_orbitals(self) -> None:
        for orbital in list(self.orbitals):
            self.orbitals.remove(orbital)
            self._drop_orbital(orbital)
            self._refresh_row(orbital)
        self._update_orbitals()
        self.app._save_state()

    def _kpoint_changed(self) -> None:
        text = self.kpoint_var.get()
        if text:
            self.orbital_k = int(text.split(":")[0]) - 1
            self._show_orbital_tables()
            self.app._save_state()

    def _orbital_list_changed(self) -> None:
        self.orbital_all = bool(self.orbital_all_var.get())
        self._show_orbital_tables()
        self.app._save_state()

    def _orbital_mode_changed(self) -> None:
        self.orbital_density = bool(self.orbital_density_var.get())
        self._update_orbitals()
        self.app._save_state()

    def _share_moved(self) -> None:
        if getattr(self, "_setting", False):
            return
        self.orbital_share = round(float(self.share_var.get()), 2)
        self._update_orbital_labels()
        if self._share_after is not None:
            self.after_cancel(self._share_after)

        def later():
            self._share_after = None
            self._update_orbitals()
            self.app._save_state()

        self._share_after = self.after(ORBITAL_DEBOUNCE_MS, later)

    def _opacity_moved(self) -> None:
        if getattr(self, "_setting", False):
            return
        self.orbital_opacity = float(self.opacity_var.get())
        self._update_orbital_labels()
        self.request_redraw()

    def _update_orbital_labels(self) -> None:
        self.share_label.configure(text=f"Surface encloses {100 * self.orbital_share:.0f}% of |ψ|²")
        self.opacity_label.configure(text=f"Opacity {self.orbital_opacity:.2f}")
        bits = [self.orbital_status] if self.orbital_status else []
        if self.band_table is not None and self.orbitals:
            names = [f"{SPIN_NAMES[sp]} {b}" + (f" (k {k + 1})" if self.band_table.header.nk > 1 else "")
                     for sp, b, k in self.orbitals]
            bits.insert(0, "Ticked: " + ", ".join(names))
            if not self.orbital_density:
                complex_ = [f"{SPIN_NAMES[o[0]]} {o[1]} {100 * self._fields[o].imag_share:.0f}%"
                            for o in self.orbitals if o in self._fields and self._fields[o].imag_share > 0.05]
                if complex_:
                    bits.append("Complex beyond a phase (share of |ψ|² the ± lobes leave out): "
                                + ", ".join(complex_) + ". |ψ|² shows all of it.")
        self.orbital_info.configure(text="\n".join(bits))

    @staticmethod
    def _gl_key(orbital: tuple[int, int, int], sign: int) -> str:
        spin, band, k = orbital
        return f"{spin}-{band}-{k}-{'p' if sign > 0 else 'm'}"

    def _update_orbitals(self) -> None:
        """Make the ticked orbitals' surfaces (share and mode as set) in a thread: grids and surfaces cached."""
        self._orbital_job += 1
        table, scene = self.band_table, self.scene
        if table is None or scene is None:
            self._update_orbital_labels()
            return
        share, density = self.orbital_share, self.orbital_density
        wanted = [o for o in self.orbitals if (o, share, density) not in self._surfaces]
        for orbital in self.orbitals:  # cached already: shown now
            if (orbital, share, density) in self._surfaces:
                self._queue_upload(orbital, self._surfaces[(orbital, share, density)])
        self.request_redraw()
        if not wanted:
            self.orbital_status = ""
            self._update_orbital_labels()
            return
        job, fields = self._orbital_job, dict(self._fields)
        centre, lattice = scene.centre_frac, scene.lattice
        result: dict = {"surfaces": {}, "fields": {}}

        def work():
            try:
                for orbital in wanted:
                    field_ = fields.get(orbital)
                    if field_ is None:
                        spin, band, k = orbital
                        field_ = result["fields"][orbital] = orbital_field(table, spin, band, k, centre)
                    result["surfaces"][orbital] = isosurfaces(field_, lattice, share, density)
            except Exception as exc:  # noqa: BLE001 -- shown under the tables
                LOGGER.exception("cannot draw the orbitals of %s", table.path)
                result["error"] = f"{type(exc).__name__}: {exc}"

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.orbital_status = f"Computing {len(wanted)} orbital{'s' if len(wanted) > 1 else ''}…"
        self._update_orbital_labels()

        def poll():
            if thread.is_alive():
                self.after(ORBITAL_POLL_MS, poll)
                return
            self._fields.update(result["fields"])
            for orbital, surfaces in result["surfaces"].items():
                self._surfaces[(orbital, share, density)] = surfaces
            self._trim_caches()
            if job != self._orbital_job:  # settings changed meanwhile: the newer job shows its own
                return
            self.orbital_status = f"Cannot draw: {result['error']}" if "error" in result else ""
            for orbital, surfaces in result["surfaces"].items():
                if orbital in self.orbitals:
                    self._queue_upload(orbital, surfaces)
            self._update_orbital_labels()
            self.request_redraw()

        self.after(ORBITAL_POLL_MS, poll)

    def _queue_upload(self, orbital, surfaces) -> None:
        by_sign = {s.sign: s for s in surfaces}
        for sign in (1, -1):
            surface = by_sign.get(sign)
            self._uploads[self._gl_key(orbital, sign)] = surface.vertex_rows if surface is not None else None

    def _trim_caches(self) -> None:
        for key in [k for k in self._surfaces if k[0] not in self.orbitals or k[1:] != (self.orbital_share,
                                                                                     self.orbital_density)]:
            if len(self._surfaces) <= ORBITAL_CACHE:
                break
            del self._surfaces[key]
        for orbital in [o for o in self._fields if o not in self.orbitals]:
            if len(self._fields) <= ORBITAL_CACHE:
                break
            del self._fields[orbital]

    def _orbital_batches(self, renderer) -> list:
        """Upload the queued surfaces (in the GL context) and the batches of the ticked orbitals' surfaces."""
        from spinlabs.gui.gl_scene import sphere_instances

        for key, rows in self._uploads.items():
            renderer.set_surface(key, rows)
        self._uploads.clear()
        drawn = renderer.surfaces()
        batches = []
        for orbital in self.orbitals:
            colors = lobe_colors(self._orbital_slots.get(orbital, 0))
            for sign, color in zip((1, -1), colors):
                key = self._gl_key(orbital, sign)
                if key in drawn:
                    batches.append((("surface", key), sphere_instances(np.zeros((1, 3)), [1.0], [color],
                                                                       [self.orbital_opacity])))
        return batches

    # -- options ----------------------------------------------------------------------------------------

    def _convention_changed(self) -> None:
        text = self.convention_var.get()
        self.convention = next((c for c, t in _CONVENTION_TEXT.items() if t == text), self.convention)
        self._motion = None
        self._update_labels()
        self._report()
        self.request_redraw()
        self.app._save_state()

    def auto_exaggeration(self) -> None:
        if self.scene is None:
            return
        self.exaggeration = self.scene.auto_exaggeration(self.convention)
        self.exag_var.set(np.log10(np.clip(self.exaggeration, *EXAGGERATION_RANGE)))
        self._update_labels()
        self.request_redraw()
        self.app._save_state()

    def _exaggeration_moved(self) -> None:
        if getattr(self, "_setting", False):
            return
        self.exaggeration = float(10 ** self.exag_var.get())
        self._update_labels()
        self.request_redraw()

    def _speed_moved(self) -> None:
        self.speed = float(10 ** self.speed_var.get())
        self._update_labels()

    def _focus_changed(self) -> None:
        self.focus = bool(self.focus_var.get())
        self.focus_radius = float(self.radius_var.get())
        self.focus_falloff = float(self.falloff_var.get())
        self._update_labels()
        if self.localization == "within":  # the share follows the radius
            self._recolor_bands()
        self.request_redraw()

    def _show_changed(self) -> None:
        self.show_vectors = bool(self.vectors_var.get())
        self.vector_scale = float(self.vector_var.get())
        self.show_bonds = bool(self.bonds_var.get())
        self.show_cell = bool(self.cell_var.get())
        self.show_vacancies = bool(self.vacancies_var.get())
        self._update_labels()
        self.request_redraw()

    def _perspective(self) -> None:
        if self.camera is not None:
            self.camera.perspective = bool(self.perspective_var.get())
            self.request_redraw()

    def _update_labels(self) -> None:
        exag = self.exaggeration
        self.exag_label.configure(text=f"Exaggeration ×{exag:.3g}" if exag else "Exaggeration")
        self.speed_label.configure(text=f"Speed ×{self.speed:.2g}")
        self.radius_label.configure(text=f"Radius {self.focus_radius:.1f} Å")
        self.falloff_label.configure(text=f"Falloff {self.focus_falloff:.1f} Å")
        self.vector_label.configure(text=f"Vector length ×{self.vector_scale:.1f}")
        if self.scene is not None:
            s = self.scene
            self.package_label.configure(text=f"The package: {_CONVENTION_TEXT[s.convention]}, step {s.step:g}.")

    def sync_controls(self) -> None:
        self._setting = True
        if self.convention:
            self.convention_var.set(_CONVENTION_TEXT[self.convention])
        if self.exaggeration:
            self.exag_var.set(np.log10(np.clip(self.exaggeration, *EXAGGERATION_RANGE)))
        self.speed_var.set(np.log10(self.speed))
        self.focus_var.set(self.focus)
        self.radius_var.set(self.focus_radius)
        self.falloff_var.set(self.focus_falloff)
        self.vectors_var.set(self.show_vectors)
        self.vector_var.set(self.vector_scale)
        self.bonds_var.set(self.show_bonds)
        self.cell_var.set(self.show_cell)
        self.vacancies_var.set(self.show_vacancies)
        self.symmetry_var.set(self.show_symmetry)
        self.operation_var.set(self.operation)
        self.image_var.set(self.move_by_image)
        self.share_var.set(self.orbital_share)
        self.opacity_var.set(self.orbital_opacity)
        self.orbital_density_var.set(self.orbital_density)
        self.orbital_all_var.set(self.orbital_all)
        self._setting = False
        self._update_labels()

    # -- camera -----------------------------------------------------------------------------------------

    def set_view(self, which: str) -> None:
        if self.camera is None:
            return
        if which == "axis":
            self.camera.pitch = np.radians(89.0)
        elif which == "side":
            self.camera.pitch = 0.0
        else:
            self.camera.target = np.zeros(3)
            self.camera.distance = self._fit_distance()
            self.camera.yaw, self.camera.pitch = np.radians(-60.0), np.radians(12.0)
        self.request_redraw()

    def _press_at(self, event, mode: str) -> None:
        self._press = (event.x, event.y, mode, event.x, event.y)

    def _drag(self, event) -> None:
        if self._press is None or self.camera is None:
            return
        x0, y0, mode, px, py = self._press
        dx, dy = event.x - px, event.y - py
        height = max(self.gl.winfo_height(), 1)
        if mode == "orbit":
            self.camera.orbit(np.pi * dx / height, np.pi * dy / height)
        else:
            self.camera.pan(dx / height, dy / height)
        self._press = (x0, y0, mode, event.x, event.y)
        self.request_redraw()

    def _release(self, event) -> None:
        if self._press is not None:
            x0, y0, *_rest = self._press
            if abs(event.x - x0) < 3 and abs(event.y - y0) < 3:
                self._pick(event.x, event.y)
        self._press = None

    def _zoom(self, direction: int) -> None:
        if self.camera is not None:
            self.camera.zoom(1.12 if direction > 0 else 1 / 1.12)
            self.request_redraw()

    def _pick(self, x: int, y: int) -> None:
        from spinlabs.gui.gl_scene import HIDDEN, pick_sphere

        if self.scene is None or self._positions is None:
            return
        w, h = max(self.gl.winfo_width(), 1), max(self.gl.winfo_height(), 1)
        origin, direction = self.camera.ray(2 * x / w - 1, 1 - 2 * y / h, w / h)
        visible = self._alpha >= HIDDEN if self._alpha is not None else None
        self.picked = pick_sphere(origin, direction, self._positions, self.scene.radii, visible)
        self._update_info()
        self.request_redraw()

    def _update_info(self) -> None:
        s = self.scene
        if s is None:
            return
        bits = [f"{len(self.active)} mode{'s' if len(self.active) != 1 else ''} on"]
        if self.picked is not None:
            i = self.picked
            disp, _f, _p, vectors = self._motion_arrays()
            amplitude = float(np.linalg.norm(disp, axis=2)[:, i].sum()) if len(disp) else 0.0
            bits.append(f"atom {i + 1} ({s.symbols[i]}): {s.distances[i]:.2f} Å from the defect, real amplitude up to "
                        f"{amplitude:.4f} Å")
        self.info.configure(text=" · ".join(bits))

    # -- drawing ----------------------------------------------------------------------------------------

    def _visible(self) -> bool:
        try:
            return bool(self.gl is not None and self.gl.winfo_ismapped() and self.app.active_tab is self)
        except tk.TclError:
            return False

    def _schedule(self) -> None:
        """Run the animation timer while the tab is shown and playing; one frame otherwise."""
        if self._loop is not None:
            return
        if self.playing and self.active and self._visible():
            self._loop = self.after(FRAME_MS, self._tick)
        else:
            self.request_redraw()

    def _tick(self) -> None:
        self._loop = None
        if self._visible() and self.scene is not None:
            self.gl._display()
            self._schedule()

    def request_redraw(self) -> None:
        if self._redraw_pending or self.scene is None or not self._visible():
            return
        self._redraw_pending = True

        def draw():
            self._redraw_pending = False
            if self._visible():
                self.gl._display()

        self.after_idle(draw)

    def toggle_play(self) -> None:
        self.playing = not self.playing
        self.stopped = False  # playing from a stop starts at t = 0 (stop set it)
        self.play_button.configure(text="Pause" if self.playing else "Play")
        self._last = time.perf_counter()
        self._schedule()
        self.request_redraw()

    def stop(self) -> None:
        """Stop the motion and show the atoms at equilibrium: zero displacement (the modes' sum has no time where
        it is zero for every atom, so this is its own state), the clock back at t = 0."""
        self.playing = False
        self.stopped = True
        self.t = 0.0
        self.play_button.configure(text="Play")
        self.request_redraw()

    def draw_frame(self, renderer, size) -> None:
        """One frame (the OpenGL frame's redraw): the atoms at the current time of the ticked modes' motion."""
        from spinlabs.gui.gl_scene import cell_edges, segment_instances, sphere_instances

        s = self.scene
        if s is None or self.camera is None:
            return
        now = time.perf_counter()
        if self.playing and self.active:
            self.t += (now - self._last) * self.speed
        self._last = now
        disp, freqs, phases, vectors = self._motion_arrays()
        exag = float(self.exaggeration or 1.0)
        positions, _current = positions_at(s, disp, freqs, phases, self.t, 0.0 if self.stopped else exag)
        alpha = focus_alpha(s.distances, self.focus_radius if self.focus else None, self.focus_falloff)
        self._positions, self._alpha = positions, alpha
        colors, radii = self._colors, self._radii
        spheres = [sphere_instances(positions, radii, colors, alpha),
                   sphere_instances(np.zeros((1, 3)), [0.22], [DEFECT_COLOR], [0.6])]
        if self.picked is not None:
            i = self.picked
            spheres.append(sphere_instances(positions[i:i + 1], [radii[i] * 1.45], [PICK_COLOR], [0.45]))
        cylinders, cones = [], []
        if self.show_bonds and len(s.bonds):
            start_i, mid_i, start_j, mid_j, kept = bond_halves(positions, radii, s.bonds, BOND_RADIUS)
            i, j = s.bonds[kept, 0], s.bonds[kept, 1]  # each half from its atom's wall: no overlap to show through
            a = np.minimum(alpha[i], alpha[j])
            r = np.full(len(i), BOND_RADIUS)
            cylinders += [segment_instances(start_i, mid_i, r, colors[i], a),
                          segment_instances(start_j, mid_j, r, colors[j], a)]
        k = self._operation_index() if s.operations is not None else None
        if self.show_vectors and self.active:
            fields = [(vectors, VECTOR_COLOR, 1.0)]
            if k is not None:  # the image beside: the vectors' own image (or, moving by it, the original)
                other = (s.operations[k], s.mappings[k])
                if self.move_by_image:  # vectors already are the image: show the original as the second set
                    image = apply_operation(vectors, other[0].T, np.argsort(other[1]))
                else:
                    image = apply_operation(vectors, *other)
                fields.append((image, IMAGE_COLOR, 0.75))
            for field_, color_, width in fields:
                v = field_ * exag * self.vector_scale
                length = np.linalg.norm(v, axis=1)
                keep = length > 0.05
                if not keep.any():
                    continue
                v, length = v[keep], length[keep]
                start = positions[keep] + v * (radii[keep] / length)[:, None]  # from the atom's surface
                head = np.minimum(0.4, 0.35 * length)
                neck = start + v * (1 - head / length)[:, None]
                color = np.tile(color_, (len(start), 1))
                cylinders.append(segment_instances(start, neck, np.full(len(start), VECTOR_RADIUS * width), color,
                                                   alpha[keep]))
                cones.append(segment_instances(neck, start + v, np.full(len(start), HEAD_RADIUS * width), color,
                                               alpha[keep]))
        discs = []
        if (self.show_symmetry or k is not None) and s.operations is not None:
            extent = (self.focus_radius + 1.5 * self.focus_falloff) if self.focus else min(self._radius - 2.0, 10.0)
            extent = max(extent, 2.0)
            axis_on = self.show_symmetry or k in (1, 2)
            if axis_on:
                strong = k in (1, 2)
                cylinders.append(segment_instances(np.array([[0, 0, -extent]]), np.array([[0, 0, extent]]),
                                                   [0.06 if strong else 0.035], [AXIS_COLOR], [0.9]))
            for m, color_ in zip((3, 4, 5), MIRROR_COLORS):
                if not self.show_symmetry and k != m:
                    continue
                normal = mirror_normal(s.operations[m])
                discs.append(segment_instances(np.zeros((1, 3)), normal[None, :], [extent], [color_],
                                               [PLANE_ALPHA_APPLIED if k == m else PLANE_ALPHA]))
                # the plane's trace in the defect's xy plane: a line seen from any side (the disc edge-on looking
                # down the C3 axis, the view that shows the alignment best, would vanish)
                trace = np.cross([0.0, 0.0, 1.0], normal)
                trace /= np.linalg.norm(trace)
                cylinders.append(segment_instances(-extent * trace[None, :], extent * trace[None, :],
                                                   [0.05 if k == m else 0.03], [color_], [0.95]))
        if self.show_cell != self._cell_drawn:
            renderer.set_lines(cell_edges(s.lattice, -0.5 * s.lattice.sum(axis=0)) if self.show_cell else None)
            self._cell_drawn = self.show_cell
        batches = [(0, np.vstack(spheres))]
        if cylinders:
            batches.append((1, np.vstack(cylinders)))
        if cones:
            batches.append((2, np.vstack(cones)))
        if discs:
            batches.append((3, np.vstack(discs)))
        if self.show_vacancies and len(s.vacancies):
            symbols = s.vacancy_symbols
            batches.append((4, sphere_instances(
                s.vacancies, [ATOM_SCALE * covalent_radius(e) for e in symbols], [element_color(e) for e in symbols],
                np.full(len(symbols), VACANCY_ALPHA))))
        batches += self._orbital_batches(renderer)
        renderer.draw(self.camera, size, self._radius, batches, lines=self.show_cell)

    def save_image(self, path: Path, scale: int = 2) -> None:
        """The current view rendered at ``scale`` times the window's size, then reduced (smooth edges): a PNG."""
        from PIL import Image

        if self.gl is None or self.gl.renderer is None:
            raise RuntimeError(self.gl_error or "the 3D view is not ready")
        w, h = self.gl.winfo_width() * scale, self.gl.winfo_height() * scale
        self.gl.tkMakeCurrent()
        ctx = self.gl.ctx
        fbo = ctx.simple_framebuffer((w, h))
        try:
            fbo.use()
            self.draw_frame(self.gl.renderer, (w, h))
            image = Image.frombytes("RGB", (w, h), fbo.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
        finally:
            ctx.screen.use()
            fbo.release()
        image.resize((w // scale, h // scale), Image.LANCZOS).save(path)

    # -- app interface ----------------------------------------------------------------------------------

    def render_current(self) -> None:
        self._last = time.perf_counter()
        self._update_info()
        self.app.set_status(self.status_text())
        self._report()
        self._schedule()

    def status_text(self) -> str:
        if self.load_error:
            return f"{self.title}: {self.load_error}"
        if self.scene is None:
            return f"{self.title}: loading the phonon spectrum…"
        s = self.scene
        notes = "; ".join(n for n in s.notes if not n.startswith("phonons:"))
        return (f"{self.title}: {s.n_atoms} atoms, {len(s.labels)} modes, {len(self.active)} on"
                + (f" ({notes})" if notes else ""))

    def report(self) -> ReportData:
        measure = LOCALIZATION_MEASURES[self.localization]
        columns = [("mode", "Mode", 60), ("energy", "ħω (meV)", 80), ("irrep", "Irrep", 60),
                   ("localization", measure.name, 190),
                   ("amplitude", "Amplitude (× step)", 120), ("phase", "Phase (°)", 80),
                   ("largest", "Largest atom displacement (Å)", 190)]
        if self.scene is None:
            return ReportData(columns, [], self.status_text())
        s = self.scene
        disp, *_rest = self._motion_arrays()
        rows = []
        for k, r in enumerate(self.active):
            amplitude, phase = self.params.get(r, (1.0, 0.0))
            rows.append({"mode": str(int(s.labels[r])), "energy": f"{s.frequencies_mev[r]:.3f}",
                         "irrep": s.symmetries[r],
                         "localization": measure.fmt.format(float(self.bands.values[r])), "amplitude": f"{amplitude:g}",
                         "phase": f"{phase:.0f}", "largest": f"{np.linalg.norm(disp[k], axis=1).max():.4f}"})
        details = (f"{self.title}: {s.n_atoms} atoms. Displacement {_CONVENTION_TEXT[self.convention]} at the "
                   f"package's step {s.step:g}" + ("" if self.convention == s.convention else
                                                   f" (the package's own: {_CONVENTION_TEXT[s.convention]})")
                   + f"; drawn ×{(self.exaggeration or 1):.3g}. " + " ".join(s.notes))
        return ReportData(columns, rows, details)

    def _report(self) -> None:
        if self.app.active_tab is self:
            self.app.set_report(self.report())
            self.app.set_status(self.status_text())

    def save_stem(self) -> str:
        from spinlabs.gui.widgets import _safe_name

        return _safe_name(f"phonons_{self.title}")

    def state(self) -> dict:
        labels = self.scene.labels if self.scene is not None else None
        modes = ([[int(labels[r]), *self.params.get(r, (1.0, 0.0))] for r in self.active] if labels is not None
                 else self._saved_modes)
        return {
            "key": self.key, "title": self.title, "path": self.path, "phonon_file": self.phonon_file,
            "convention": self.convention, "exaggeration": self.exaggeration, "speed": self.speed,
            "playing": self.playing, "vectors": self.show_vectors, "vector_scale": self.vector_scale,
            "bonds": self.show_bonds, "cell": self.show_cell, "vacancies": self.show_vacancies, "focus": self.focus,
            "focus_radius": self.focus_radius, "focus_falloff": self.focus_falloff, "modes": modes,
            "symmetry": self.show_symmetry, "operation": self.operation, "move_by_image": self.move_by_image,
            "spectral": self.spectral, "localization": self.localization,
            "wavecar": self.wavecar, "orbitals": [list(o) for o in self.orbitals], "orbital_k": self.orbital_k,
            "orbital_share": self.orbital_share, "orbital_density": self.orbital_density,
            "orbital_opacity": self.orbital_opacity, "orbital_all_bands": self.orbital_all,
        }

    def destroy(self):
        for job in (self._loop, self._spectral_poll, self._share_after):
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
