"""Headless tests of the phonon viewer's WAVECAR orbitals (gui.orbitals) and their surfaces in the renderer."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from spinlabs.gui import gl_scene
from spinlabs.gui.orbitals import (
    OrbitalField,
    check_cell,
    enclosed_level,
    isosurfaces,
    listed_bands,
)
from spinlabs.vasp.wavecar import BandTable, WavecarHeader

needs_skimage = pytest.mark.skipif(importlib.util.find_spec("skimage") is None,
                                   reason="scikit-image (the gui extra) is not installed")


def _table(lattice=4.0 * np.eye(3), nb=20, occupied=(10, 8)):
    nspin = len(occupied)
    occ = np.zeros((nspin, 1, nb))
    for s, n in enumerate(occupied):
        occ[s, 0, :n] = 1.0
    return BandTable(Path("WAVECAR"), WavecarHeader(100, nspin, 45200, 1, nb), "std", 400.0, np.asarray(lattice),
                     np.zeros((1, 3)), np.tile(np.arange(nb, dtype=float), (nspin, 1, 1)), occ, 0.0)


def _p_orbital(n=40, lattice=4.0):
    """A p_z-like orbital about the grid's middle (the scene's origin): + above, - below."""
    u = (np.arange(n) - n // 2) / n * lattice
    x, y, z = np.meshgrid(u, u, u, indexing="ij")
    return OrbitalField((z * np.exp(-(x**2 + y**2 + z**2) / 0.5)).astype(np.float32), 0.0)


def test_the_listed_bands_are_those_around_the_gap():
    table = _table()
    assert listed_bands(table, window=3) == list(range(6, 14))  # 3 below the down channel's 8, 3 above the up's 10
    assert listed_bands(table, window=None) == list(range(1, 21))
    assert listed_bands(_table(occupied=(19,)), window=3) == list(range(17, 21))  # clipped at the last band


def test_the_wavecar_cell_must_be_the_scenes():
    angle = np.radians(25)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    table = _table()
    check_cell(table, table.lattice @ rotation, rotation)  # the same cell, turned like the scene
    with pytest.raises(ValueError, match="same supercell"):
        check_cell(table, 4.2 * np.eye(3) @ rotation, rotation)


def test_enclosed_level_holds_the_share():
    density = np.array([5.0, 3.0, 1.0, 1.0])
    assert enclosed_level(density, 0.5) == 5.0  # 5 of 10
    assert enclosed_level(density, 0.8) == 3.0
    assert enclosed_level(density, 1.0) == 1.0


@needs_skimage
def test_isosurfaces_are_the_two_lobes_in_the_scene_frame():
    field = _p_orbital()
    lattice = 4.0 * np.eye(3)
    plus, minus = isosurfaces(field, lattice, share=0.5)
    assert (plus.sign, minus.sign) == (1, -1)
    for surface, side in ((plus, 1), (minus, -1)):
        corners = surface.triangles.reshape(-1, 3)
        assert np.all(side * corners[:, 2] > 0)  # each lobe on its side of the xy plane
        assert np.abs(corners).max() < 2.0  # about the origin, inside the cell
        assert np.allclose(np.linalg.norm(surface.normals, axis=2), 1, atol=1e-4)
        assert surface.vertex_rows.shape == (3 * len(surface.triangles), 6)
    assert abs(plus.triangles[..., 2].mean() + minus.triangles[..., 2].mean()) < 0.05
    # a larger share: larger lobes
    big, _ = isosurfaces(field, lattice, share=0.9)
    assert np.abs(big.triangles).max() > np.abs(plus.triangles).max()
    (density,) = isosurfaces(field, lattice, share=0.5, density=True)  # |psi|^2: one surface, both lobes
    corners = density.triangles.reshape(-1, 3)
    assert density.sign == 1 and corners[:, 2].min() < 0 < corners[:, 2].max()


@needs_skimage
def test_isosurface_follows_a_skewed_cell():
    lattice = np.array([[4.0, 0, 0], [2.0, 3.5, 0], [0, 0, 4.0]])
    n = 40
    idx = np.indices((n, n, n)).reshape(3, -1).T
    pos = (idx - n // 2) / n @ lattice
    centre = np.array([0.6, 0.3, 0.2])
    values = np.exp(-np.sum((pos - centre) ** 2, axis=1) / 0.3).reshape(n, n, n)
    (surface,) = isosurfaces(OrbitalField(values.astype(np.float32), 0.0), lattice, share=0.5)
    corners = surface.triangles.reshape(-1, 3)
    assert np.allclose(corners.mean(axis=0), centre, atol=0.05)  # a sphere about the blob's centre
    radial = (corners - centre) / np.linalg.norm(corners - centre, axis=1, keepdims=True)
    normals = surface.normals.reshape(-1, 3)
    assert np.abs(np.sum(radial * normals, axis=1)).min() > 0.9  # normals along the radius in the scene's axes


@needs_skimage
def test_renderer_draws_a_surface_mesh():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    try:
        renderer = gl_scene.Renderer(ctx)
        fbo = ctx.simple_framebuffer((120, 90))
        fbo.use()
        cam = gl_scene.Camera(target=np.zeros(3), distance=4.0, pitch=0.0)
        plus, minus = isosurfaces(_p_orbital(), 4.0 * np.eye(3), share=0.6)
        renderer.set_surface("p", plus.vertex_rows)
        renderer.set_surface("m", minus.vertex_rows)
        assert renderer.surfaces() == {"p", "m"}

        def image(alpha):
            fbo.clear(1.0, 1.0, 1.0, 1.0)
            rows = [(("surface", key), gl_scene.sphere_instances(np.zeros((1, 3)), [1.0], [color], [alpha]))
                    for key, color in (("p", (1, 0, 0)), ("m", (0, 0, 1)))]
            renderer.draw(cam, (120, 90), 6.0, rows, lines=False)
            img = np.frombuffer(fbo.read(components=3), np.uint8).reshape(90, 120, 3).astype(int)
            return img[::-1]  # OpenGL's rows run upwards: the top row first

        for alpha in (1.0, 0.5):  # opaque, and through the faded passes
            img = image(alpha)
            top, bottom = img[:45].reshape(-1, 3), img[45:].reshape(-1, 3)
            red = lambda px: np.sum((px[:, 0] > px[:, 2] + 40))  # noqa: E731
            blue = lambda px: np.sum((px[:, 2] > px[:, 0] + 40))  # noqa: E731
            assert red(top) > 50 and blue(bottom) > 50  # + lobe above (z up on screen), - below
            assert red(bottom) < 5 and blue(top) < 5
        renderer.set_surface("m", None)
        assert renderer.surfaces() == {"p"}
        img = image(1.0)
        assert np.sum(img[45:, :, 2] > img[45:, :, 0] + 40) < 5  # the dropped lobe is gone
    finally:
        ctx.release()
