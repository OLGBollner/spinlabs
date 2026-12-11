"""WAVECAR orbitals for the phonon viewer: each orbital on a real-space grid around the defect, in the scene's frame,
and its isosurfaces as triangle meshes (marching cubes, scikit-image: the gui extra).

An orbital is drawn as psi with its + and - lobes (a complex one turned by the global phase that makes it as real as
possible) or as |psi|^2. The isovalue is set by the share of |psi|^2 the surface encloses, so one setting suits every
orbital. The grid is the plane-wave part only (no PAW augmentation), at the equilibrium structure of the WAVECAR's
run. No Tk or OpenGL here (headless tests).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spinlabs.vasp.wavecar import BandTable, orbital_grid, real_orbital

LATTICE_TOLERANCE = 0.05  # Angstrom: the largest difference of a lattice vector between the WAVECAR and the scene
DEFAULT_SHARE = 0.7  # the share of |psi|^2 the isosurface encloses
DEFAULT_OPACITY = 0.6
GAP_WINDOW = 6  # bands listed below the lowest highest-occupied band and above the highest one
# the (+, -) lobe colours of each ticked orbital, in turn
LOBE_COLORS = (
    ((0.86, 0.22, 0.2), (0.2, 0.42, 0.86)),
    ((0.96, 0.66, 0.1), (0.45, 0.2, 0.72)),
    ((0.18, 0.66, 0.36), (0.88, 0.3, 0.62)),
    ((0.1, 0.72, 0.82), (0.62, 0.4, 0.14)),
    ((0.95, 0.45, 0.65), (0.25, 0.6, 0.6)),
)
SPIN_NAMES = ("up", "down")


def lobe_colors(index: int):
    return LOBE_COLORS[index % len(LOBE_COLORS)]


def check_cell(table: BandTable, lattice: np.ndarray, rotation: np.ndarray) -> None:
    """ValueError unless the WAVECAR's cell, turned by ``rotation`` (the scene's), is the scene's ``lattice``."""
    turned = np.asarray(table.lattice, float) @ np.asarray(rotation, float)
    diff = float(np.abs(turned - np.asarray(lattice, float)).max())
    if diff > LATTICE_TOLERANCE:
        lengths = lambda m: ", ".join(f"{x:.3f}" for x in np.linalg.norm(m, axis=1))  # noqa: E731
        raise ValueError(f"the WAVECAR's cell is not the phonons' (lattice vectors {lengths(table.lattice)} Å against "
                         f"{lengths(lattice)} Å, up to {diff:.3f} Å apart): it must come from the same supercell")


def listed_bands(table: BandTable, k: int = 0, window: int | None = GAP_WINDOW) -> list[int]:
    """1-based bands to list: ``window`` below the lowest highest-occupied band of the spins and above the highest
    one (every band with ``window`` None)."""
    nb = table.header.nb
    if window is None:
        return list(range(1, nb + 1))
    occupied = [int(np.count_nonzero(table.occupations[s, k] > 0.5)) for s in range(table.header.nspin)]
    lo, hi = max(1, min(occupied) - window + 1), min(nb, max(occupied) + window)
    return list(range(lo, hi + 1))


@dataclass
class OrbitalField:
    """One orbital on its grid: point (i, j, l) at scene position ((i, j, l) - n // 2) / n @ lattice."""

    values: np.ndarray  # (n1, n2, n3) real psi (normalised over the cell, A^-3/2)
    imag_share: float  # share of |psi|^2 the real form leaves out (real_orbital)


def orbital_field(table: BandTable, spin: int, band: int, k: int, centre_frac) -> OrbitalField:
    psi = orbital_grid(table.path, spin, band, k, centre=centre_frac, table=table)
    values, imag = real_orbital(psi)
    return OrbitalField(values.astype(np.float32), imag)


def enclosed_level(density: np.ndarray, share: float) -> float:
    """The density level whose region (density >= level) holds ``share`` of the density's sum."""
    flat = np.sort(np.asarray(density, float).ravel())[::-1]
    total = np.cumsum(flat)
    i = int(np.searchsorted(total, share * total[-1]))
    return float(flat[min(i, len(flat) - 1)])


@dataclass
class Surface:
    """A triangle mesh in the scene's frame: (m, 3, 3) corner positions and (m, 3, 3) unit normals."""

    triangles: np.ndarray
    normals: np.ndarray
    sign: int  # +1 the positive lobe (or |psi|^2), -1 the negative one

    @property
    def vertex_rows(self) -> np.ndarray:
        """(3 m, 6) float32 rows of position and normal, three per triangle (the renderer's mesh layout)."""
        return np.hstack([self.triangles.reshape(-1, 3), self.normals.reshape(-1, 3)]).astype("f4")


def isosurfaces(field: OrbitalField, lattice: np.ndarray, share: float = DEFAULT_SHARE,
                density: bool = False) -> list[Surface]:
    """The isosurfaces enclosing ``share`` of |psi|^2: psi = +-level (two lobes) or |psi|^2 = level^2 (one
    surface, ``density``). The grid wraps once around the cell so a lobe crossing its edge closes."""
    from skimage.measure import marching_cubes

    values = np.pad(field.values, [(0, 1)] * 3, mode="wrap")
    level = np.sqrt(enclosed_level(field.values.astype(float) ** 2, share))
    shape = np.array(field.values.shape)
    to_scene = np.asarray(lattice, float) / shape[:, None]  # index step -> scene vector (rows)
    gradient_map = np.linalg.inv(to_scene).T  # an index-space gradient (row) -> the scene's: g @ inv(A).T
    targets = [(values ** 2, level ** 2, 1)] if density else [(values, level, 1), (-values, level, -1)]
    out = []
    for data, iso, sign in targets:
        if not (data.max() > iso > data.min()):
            continue
        verts, faces, normals, _ = marching_cubes(data, iso, allow_degenerate=False)
        positions = (verts - shape // 2) @ to_scene
        normals = normals @ gradient_map
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        out.append(Surface(positions[faces].astype("f4"), normals[faces].astype("f4"), sign))
    return out
