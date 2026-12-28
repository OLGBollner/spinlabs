"""Phonon modes as atomic motion, for the GUI's phonon viewer.

The structure is centred on the defect (each atom at its minimum image around it) and turned into the defect
frame when the spectrum has one (the C3 axis along z). A mode displaces the atoms as the perturbed structures are
made (vasp.structures._displacement: normalized, mass_weighted or unweighted, at the package's step), several
modes move together, each at its own frequency, and the focus region fades the atoms, bonds and vectors with
their distance from the defect. No Tk or OpenGL here (headless tests).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

import numpy as np

from spinlabs.models import DISPLACEMENTS, PhononSpectrum
from spinlabs.vasp.structures import _displacement

DEFAULT_COLOR = (0.75, 0.4, 0.75)  # an element without a colour in the scheme
DEFAULT_COVALENT = 1.0  # Angstrom, an element without a covalent radius
BOND_TOLERANCE = 1.2  # a bond: closer than this times the sum of the covalent radii
ATOM_SCALE = 0.45  # drawn atom radius per covalent radius (ball and stick)
VISIBLE_DISPLACEMENT = 0.35  # Angstrom: the default exaggeration shows a typical mode's largest atom this far
SLOWEST_PERIOD_S = 2.0  # seconds one period of the slowest active mode takes at speed 1 ...
FASTEST_PERIOD_S = 0.5  # ... unless the fastest would take less: then it takes this (~30 frames at 60 per second,
# so a fast mode beside a slow one is drawn smoothly, not aliased into jitter or a backwards crawl)


@lru_cache(maxsize=1)
def _jmol_colors() -> dict[str, tuple[float, float, float]]:
    import yaml

    text = resources.files("pymatgen.vis").joinpath("ElementColorSchemes.yaml").read_text()
    scheme = yaml.safe_load(text).get("Jmol", {})
    return {el: tuple(c / 255 for c in rgb) for el, rgb in scheme.items()}


def element_color(symbol: str) -> tuple[float, float, float]:
    """The Jmol colour of an element (pymatgen's scheme)."""
    try:
        return _jmol_colors().get(symbol, DEFAULT_COLOR)
    except Exception:  # noqa: BLE001 -- no scheme file: one colour for everything
        return DEFAULT_COLOR


def covalent_radius(symbol: str) -> float:
    from pymatgen.analysis.molecule_structure_comparator import CovalentRadius

    return float(CovalentRadius.radius.get(symbol, DEFAULT_COVALENT))


@dataclass
class PhononScene:
    """A phonon spectrum laid out for the viewer: Cartesian positions in Angstrom with the defect at the origin."""

    positions: np.ndarray  # (N, 3) equilibrium positions, the defect at the origin
    symbols: list[str]
    masses: np.ndarray  # (N,) amu
    eigenvectors: np.ndarray  # (M, N, 3), in the same frame as the positions
    frequencies_mev: np.ndarray  # (M,)
    iprs: np.ndarray  # (M,)
    symmetries: list[str]  # (M,) irrep labels ("" without)
    labels: np.ndarray  # (M,) 1-based mode numbers of the full DFT run
    lattice: np.ndarray  # (3, 3) rows: lattice vectors, in the same frame
    convention: str  # how the package's perturbed structures were displaced (models.DISPLACEMENTS)
    step: float  # the package's step: Angstrom (normalized), Angstrom sqrt(amu) (mass_weighted) or unitless
    title: str = ""
    defect_found: bool = True  # False: no single defect, the cell centre stands in for it
    notes: list[str] = field(default_factory=list)
    bonds: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), int))  # (B, 2) atom pairs
    # (k, 3) the missing atoms of the defect's vacancy (one) or divacancy (two), in the same frame; none without
    vacancies: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    vacancy_symbols: list[str] = field(default_factory=list)  # the element of each missing atom
    # C3v operations in the scene's (defect) frame, OPERATION_NAMES order, and each one's atom mapping
    # (atom i -> the atom it sends i onto); None without a defect frame
    operations: list[np.ndarray] | None = None
    mappings: list[np.ndarray] | None = None
    mapping_error: float = 0.0  # Angstrom: the largest distance of a mapped atom from its image (0: exact)
    # where the scene sits in its cell: the defect centre (fractional, the scene's origin) and the rotation into
    # the defect frame (scene vector = cell vector @ rotation; the identity without a frame), for fields given on
    # the cell's grid (WAVECAR orbitals)
    centre_frac: np.ndarray = field(default_factory=lambda: np.full(3, 0.5))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def colors(self) -> np.ndarray:
        return np.array([element_color(s) for s in self.symbols], dtype=float)

    @property
    def radii(self) -> np.ndarray:
        return ATOM_SCALE * np.array([covalent_radius(s) for s in self.symbols], dtype=float)

    @property
    def weights(self) -> np.ndarray:
        """(M, N) each atom's share of each mode (:func:`atom_weights`), computed once."""
        if getattr(self, "_weights", None) is None:
            self._weights = atom_weights(self.eigenvectors)
        return self._weights

    def localization(self, measure: str, radius: float = 3.0) -> np.ndarray:
        """Each mode's :data:`LOCALIZATION_MEASURES` value (the IPR as the spectrum stores it)."""
        if measure == "ipr":
            return self.iprs
        return localization(self.weights, self.distances, measure, radius)

    @property
    def distances(self) -> np.ndarray:
        """Each atom's distance from the defect (Angstrom)."""
        return np.linalg.norm(self.positions, axis=1)

    def mode_displacement(self, index: int, convention: str | None = None, amplitude: float = 1.0) -> np.ndarray:
        """(N, 3) displacement of mode row ``index`` as a perturbed structure of the package is displaced: the
        convention (default the package's) at the package's step times ``amplitude``."""
        return _displacement(self.eigenvectors, self.masses, index, self.step * amplitude, convention or self.convention)

    def displacements(self, modes, convention: str | None = None) -> np.ndarray:
        """(K, N, 3) displacement of each ``modes`` entry: (row, amplitude) pairs."""
        if not len(modes):
            return np.zeros((0, self.n_atoms, 3))
        return np.stack([self.mode_displacement(i, convention, a) for i, a in modes])

    def auto_exaggeration(self, convention: str | None = None) -> float:
        """The factor that shows the median mode's largest atom displacement as VISIBLE_DISPLACEMENT: the real
        steps are hundredths of an Angstrom."""
        largest = [float(np.abs(np.linalg.norm(self.mode_displacement(i, convention), axis=1)).max())
                   for i in range(len(self.frequencies_mev))]
        typical = float(np.median(largest)) if largest else 0.0
        return VISIBLE_DISPLACEMENT / typical if typical > 0 else 1.0


def animation_periods(frequencies_mev) -> np.ndarray:
    """Each mode's animation period (s at speed 1), the real frequency ratios kept: the slowest takes
    SLOWEST_PERIOD_S, or longer when the fastest would then take less than FASTEST_PERIOD_S (a mode much faster than
    the frame rate aliases). A zero frequency: an infinite period (it stays at its phase)."""
    freqs = np.abs(np.asarray(frequencies_mev, float))
    moving = freqs[freqs > 0]
    if not moving.size:
        return np.full(freqs.shape, np.inf)
    scale = max(SLOWEST_PERIOD_S * float(moving.min()), FASTEST_PERIOD_S * float(moving.max()))  # meV s
    return np.divide(scale, freqs, out=np.full(freqs.shape, np.inf), where=freqs > 0)


def positions_at(scene: PhononScene, displacements: np.ndarray, frequencies_mev: np.ndarray, phases: np.ndarray,
                 t: float, exaggeration: float) -> tuple[np.ndarray, np.ndarray]:
    """(positions, displacement) at animation time ``t`` (s): every active mode k adds
    d_k cos(2 pi f_k t + phase_k), the modes at their real frequency ratios on the clock of
    :func:`animation_periods`."""
    if not len(displacements):
        return scene.positions, np.zeros_like(scene.positions)
    freqs = np.abs(np.asarray(frequencies_mev, float))
    angle = 2 * np.pi * t / animation_periods(freqs) + np.asarray(phases, float)
    current = np.tensordot(np.cos(angle), displacements, axes=1) * exaggeration
    return scene.positions + current, current


def focus_alpha(distances: np.ndarray, radius: float, falloff: float, floor: float = 0.0) -> np.ndarray:
    """Opacity by distance from the defect: 1 inside ``radius``, then a Gaussian fall over ``falloff`` (Angstrom)
    down to ``floor``; ``radius`` None or infinite: everything opaque."""
    d = np.asarray(distances, float)
    if radius is None or not np.isfinite(radius):
        return np.ones_like(d)
    beyond = np.clip(d - radius, 0.0, None)
    alpha = np.exp(-0.5 * (beyond / max(falloff, 1e-6)) ** 2)
    return floor + (1.0 - floor) * alpha


def bond_halves(positions: np.ndarray, radii: np.ndarray, bonds: np.ndarray, bond_radius: float):
    """The two halves of every bond, trimmed to the atoms' walls: (starts_i, ends_i, starts_j, ends_j, kept), the
    i half from atom i's wall to the middle of the visible stretch, the j half from there to atom j's wall. An open
    tube of ``bond_radius`` starting at sqrt(r^2 - bond_radius^2) from the centre meets the sphere along its rim,
    so a faded atom and its bonds never overlap (nothing shows twice through the translucency). ``kept``: the bonds
    whose atoms are apart enough to leave a visible stretch."""
    i, j = bonds[:, 0], bonds[:, 1]
    d = positions[j] - positions[i]
    length = np.linalg.norm(d, axis=1)
    u = d / np.where(length > 0, length, 1.0)[:, None]
    inset_i = np.sqrt(np.maximum(radii[i] ** 2 - bond_radius ** 2, 0.0))
    inset_j = np.sqrt(np.maximum(radii[j] ** 2 - bond_radius ** 2, 0.0))
    kept = length > inset_i + inset_j
    start_i = positions[i] + u * inset_i[:, None]
    start_j = positions[j] - u * inset_j[:, None]
    mid = 0.5 * (start_i + start_j)
    return start_i[kept], mid[kept], start_j[kept], mid[kept], kept


def find_bonds(positions: np.ndarray, symbols, tolerance: float = BOND_TOLERANCE) -> np.ndarray:
    """(B, 2) atom pairs closer than ``tolerance`` times their covalent radii, among the positions as laid out
    (a bond across the cell boundary of the defect-centred cell is left out: it would span the cell)."""
    pos = np.asarray(positions, float)
    radii = np.array([covalent_radius(s) for s in symbols])
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    limit = tolerance * (radii[:, None] + radii[None, :])
    i, j = np.nonzero(np.triu((dist < limit) & (dist > 0.1), k=1))
    return np.stack([i, j], axis=1).astype(int)


def scene_from_spectrum(spectrum: PhononSpectrum, *, convention: str, step: float, title: str = "") -> PhononScene:
    """The scene of a phonon spectrum: the atoms at their minimum image around the defect centre, in the defect
    frame (C3 along z) when the spectrum has one."""
    if convention not in DISPLACEMENTS:
        raise ValueError(f"unknown displacement convention {convention!r}; expected one of {DISPLACEMENTS}")
    notes = []
    lattice = np.asarray(spectrum.lattice, float)
    frac = np.asarray(spectrum.atom_frac_coords, float)
    try:
        centre = np.mod(np.asarray(spectrum.defect_centre(), float), 1.0)
        found = True
    except Exception as exc:  # noqa: BLE001 -- no single defect: centre the cell instead
        centre = np.full(3, 0.5)
        found = False
        notes.append(f"no single defect found ({exc}); the focus is on the cell centre")
    rel = np.mod(frac - centre + 0.5, 1.0) - 0.5  # minimum image around the centre
    positions = rel @ lattice
    vacancy_symbols, sites = spectrum.vacancy_sites() if found else ([], np.zeros((0, 3)))
    vacancies = (np.mod(sites - centre + 0.5, 1.0) - 0.5) @ lattice
    eig = np.asarray(spectrum.eigenvectors, float)
    frame = getattr(spectrum, "frame", None)
    if frame is None:  # an older file: the frame of the structure (may not be the one its labels were made in)
        try:
            from spinlabs.symmetry import frame_from_structure

            frame = frame_from_structure(spectrum)
            notes.append("the file stores no defect frame: the frame of the structure is used (the irrep labels "
                         "may have been made in another; Ex and Ey can be swapped)")
        except Exception as exc:  # noqa: BLE001 -- not C3v: the cell's axes, no operations
            notes.append(f"no defect frame ({exc}): shown in the cell's axes, without symmetry operations")
    rotation = np.eye(3)
    if frame is not None:  # columns: the mirror normal, z x n and the C3 axis z (Cartesian): into that frame
        rotation = np.asarray(frame, float)
        positions, eig, lattice = positions @ rotation, eig @ rotation, lattice @ rotation
        vacancies = vacancies @ rotation
    n_modes = len(spectrum.frequencies_mev)
    labels = (np.asarray(spectrum.original_indices, int) + 1 if spectrum.original_indices is not None
              and len(spectrum.original_indices) == n_modes else np.arange(1, n_modes + 1))
    symbols = [str(s) for s in spectrum.atom_symbols]
    scene = PhononScene(
        positions=positions, symbols=symbols, masses=np.asarray(spectrum.atomic_masses, float), eigenvectors=eig,
        frequencies_mev=np.asarray(spectrum.frequencies_mev, float), iprs=np.asarray(spectrum.get_ipr(), float),
        symmetries=[str(s) for s in (spectrum.symmetries or [""] * n_modes)], labels=labels, lattice=lattice,
        convention=convention, step=float(step), title=title, defect_found=found, notes=notes, vacancies=vacancies,
        vacancy_symbols=vacancy_symbols, centre_frac=centre, rotation=rotation,
    )
    scene.bonds = find_bonds(scene.positions, symbols)
    if frame is not None:
        from spinlabs.symmetry import frame_operations

        scene.operations = frame_operations(np.eye(3))  # the scene is in the defect frame: n = x, C3 axis = z
        found = [atom_mapping(scene.positions, scene.lattice, symbols, R) for R in scene.operations]
        scene.mappings = [m for m, _err in found]
        scene.mapping_error = max(err for _m, err in found)
    return scene


def load_package_scene(path, phonon_file=None, title: str = "") -> PhononScene:
    """The scene of a production package (or a raw ZFS file): its phonon spectrum, displacement convention and
    step, as ``spinlabs run`` loads them (pipeline.load_raw_inputs)."""
    from spinlabs import pipeline

    raw, spectrum, ph_path = pipeline.load_raw_inputs(raw_zfs_file=path, phonon_file=phonon_file)
    if spectrum is None:
        raise ValueError(f"no phonon spectrum found for {path}")
    scene = scene_from_spectrum(spectrum, convention=raw.displacement_convention, step=float(raw.pert_scale),
                                title=title)
    scene.notes.append(f"phonons: {ph_path}")
    return scene


# ---------------------------------------------------------------------------------------------------- localization


@dataclass(frozen=True)
class LocalizationMeasure:
    """How localized a mode is, one number per mode, for the band colours: ``localized_high`` says which end is
    localized (drawn dark), ``log`` the colour scale."""

    name: str  # the choice's text
    short: str  # its name in a mode's line and the table
    localized_high: bool
    log: bool
    fmt: str  # format of one value
    help: str


LOCALIZATION_MEASURES = {
    "ipr": LocalizationMeasure(
        "IPR", "IPR", True, True, "{:.4f}",
        "Σ w² over the atoms, w each atom's share of the mode (|e|², the mass-weighted eigenvector): 1 on a "
        "single atom, 1/N spread evenly over N atoms. Says how few atoms move, not where they are."),
    "atoms": LocalizationMeasure(
        "Atoms (1/IPR)", "atoms", False, True, "{:.1f}",
        "1/IPR: the number of atoms that would carry the mode if it were spread evenly over them."),
    "median": LocalizationMeasure(
        "Median distance (Å)", "median r", False, False, "{:.2f} Å",
        "The distance from the defect centre within which the atoms carry half of the mode (w summed outwards)."),
    "mean": LocalizationMeasure(
        "Mean distance (Å)", "mean r", False, False, "{:.2f} Å",
        "Σ w r: the mode-weighted mean distance of the atoms from the defect centre."),
    "within": LocalizationMeasure(
        "Share in focus radius", "share in focus", True, False, "{:.0%}",
        "The share of the mode (Σ w) on the atoms within the focus region's radius of the defect centre "
        "(follows the radius slider)."),
}


def atom_weights(eigenvectors: np.ndarray) -> np.ndarray:
    """(M, N) each atom's share of each mode, |e|^2 normalized over the atoms (the weights of the IPR)."""
    w = np.sum(np.asarray(eigenvectors, float) ** 2, axis=2)
    total = w.sum(axis=1, keepdims=True)
    return np.divide(w, total, out=np.zeros_like(w), where=total > 0)


def localization(weights: np.ndarray, distances: np.ndarray, measure: str, radius: float = 3.0) -> np.ndarray:
    """One value per mode of :data:`LOCALIZATION_MEASURES` ``measure`` from the atom ``weights`` (M, N) and the
    atoms' ``distances`` from the defect (N,); ``radius`` (Angstrom) for "within"."""
    w, d = np.asarray(weights, float), np.asarray(distances, float)
    if measure == "ipr":
        return np.sum(w ** 2, axis=1)
    if measure == "atoms":
        ipr = np.sum(w ** 2, axis=1)
        return np.divide(1.0, ipr, out=np.full_like(ipr, np.nan), where=ipr > 0)
    if measure == "median":
        order = np.argsort(d, kind="stable")
        cumulative = np.cumsum(w[:, order], axis=1)
        return d[order][np.argmax(cumulative >= 0.5 - 1e-12, axis=1)]
    if measure == "mean":
        return w @ d
    if measure == "within":
        return w[:, d <= radius].sum(axis=1)
    raise ValueError(f"unknown localization measure {measure!r}; expected one of {list(LOCALIZATION_MEASURES)}")


# ---------------------------------------------------------------------------------------------------- mode bands


def band_column_key(label: str) -> tuple[str, int]:
    """(column, half) of a mode's irrep in the band diagram: the components of a degenerate irrep (Ex, Ey)
    share their column as its left (0) and right (1) half; any other label is a whole column (-1)."""
    label = str(label or "")
    if len(label) > 1 and label[-1] in "xy":
        return label[:-1], 0 if label[-1] == "x" else 1
    return label or "?", -1


def band_columns(symmetries) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(column names in a stable order: A-type first, then E-type, then the rest; each mode's column index;
    each mode's half: -1 whole, 0 left, 1 right)."""
    keys = [band_column_key(s) for s in symmetries]
    names = sorted({k for k, _h in keys}, key=lambda n: ({"A": 0, "E": 1}.get(n[:1], 2), n))
    index = {n: i for i, n in enumerate(names)}
    return names, np.array([index[k] for k, _h in keys], int), np.array([h for _k, h in keys], int)


def nearest_band(energies: np.ndarray, columns: np.ndarray, column: int, energy: float, tolerance: float,
                 halves: np.ndarray | None = None, half: int | None = None) -> int | None:
    """The mode of ``column`` nearest ``energy`` (meV), if within ``tolerance`` (meV); else None. With ``halves``
    and ``half`` (0 left, 1 right), only the modes drawn in that half of the column (or across all of it)."""
    mask = np.asarray(columns) == column
    if halves is not None and half is not None:
        mask &= (np.asarray(halves) == half) | (np.asarray(halves) == -1)
    rows = np.flatnonzero(mask)
    if not len(rows):
        return None
    gaps = np.abs(np.asarray(energies, float)[rows] - energy)
    best = int(np.argmin(gaps))
    return int(rows[best]) if gaps[best] <= tolerance else None


# ---------------------------------------------------------------------------------------------------- symmetry

OPERATION_NAMES = ("E", "C3", "C3²", "σv1", "σv2", "σv3")  # symmetry.frame_operations order
ALIGNMENT_MIRROR = 4  # σv2: the mirror aligned E pairs are even or odd under (symmetry.ALIGN_MIRROR)


def atom_mapping(positions: np.ndarray, lattice: np.ndarray, symbols, R: np.ndarray) -> tuple[np.ndarray, float]:
    """(mapping, error): the atom of the same element each atom i is sent onto by R about the origin (the defect),
    periodic in ``lattice`` (rows), and the largest distance (Angstrom) of an image from the atom it is mapped
    onto, as symmetry._atom_mapping finds it."""
    pos = np.asarray(positions, float)
    lattice = np.asarray(lattice, float)
    inv = np.linalg.inv(lattice)
    images = pos @ np.asarray(R, float).T
    diff = (pos[None, :, :] - images[:, None, :]) @ inv  # [i, j]: atom j relative to the image of i (fractional)
    diff -= np.round(diff)
    dist = np.linalg.norm(diff @ lattice, axis=2)
    symbols = np.asarray(symbols)
    dist[symbols[:, None] != symbols[None, :]] = np.inf
    mapping = np.argmin(dist, axis=1)
    return mapping, float(dist[np.arange(len(pos)), mapping].max()) if len(pos) else 0.0


def apply_operation(field: np.ndarray, R: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """The image of a displacement field (..., N, 3) under an operation: the displacement of atom i, rotated by R,
    moved onto the atom R sends i to ((U v)_sigma(i) = R v_i, symmetry._group_operator_apply)."""
    field = np.asarray(field, float)
    out = np.empty_like(field)
    out[..., np.asarray(mapping), :] = field @ np.asarray(R, float).T
    return out


def characters(fields: np.ndarray, operations, mappings) -> np.ndarray:
    """<v|U v> / <v|v> of each field (K, N, 3) under each operation: (K, n_ops); +1 even, -1 odd, NaN for a
    zero field."""
    fields = np.asarray(fields, float)
    norms = np.sum(fields**2, axis=(1, 2))
    out = np.full((len(fields), len(operations)), np.nan)
    for k, (R, m) in enumerate(zip(operations, mappings)):
        overlap = np.sum(fields * apply_operation(fields, R, m), axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, k] = np.where(norms > 0, overlap / norms, np.nan)
    return out


def mirror_normal(R: np.ndarray) -> np.ndarray:
    """The unit normal of a mirror (the eigenvector of eigenvalue -1)."""
    values, vectors = np.linalg.eigh(0.5 * (np.asarray(R, float) + np.asarray(R, float).T))
    return vectors[:, int(np.argmin(values))]
