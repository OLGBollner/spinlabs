"""Headless tests of the phonon viewer: the motion (phonon_motion) and the renderer's geometry (gl_scene); the
drawing itself where an OpenGL 3.3 context can be made."""

import numpy as np
import pytest

from spinlabs.gui import gl_scene
from spinlabs.gui.phonon_motion import (
    PhononScene,
    find_bonds,
    focus_alpha,
    positions_at,
    scene_from_spectrum,
)
from spinlabs.models import DISPLACEMENTS, PhononSpectrum
from spinlabs.vasp.structures import _displacement



def _spectrum(frame=None, centre=(0.5, 0.5, 0.5)):
    """Four atoms in a 4 Å cube, three modes; the defect centre fixed (no find_defect)."""
    frac = np.array([[0.5, 0.5, 0.5], [0.1, 0.5, 0.5], [0.9, 0.5, 0.5], [0.5, 0.95, 0.5]])
    eig = np.random.default_rng(3).normal(size=(3, 4, 3))
    eig /= np.linalg.norm(eig.reshape(3, -1), axis=1)[:, None, None]
    spectrum = PhononSpectrum(frequencies_mev=np.array([10.0, 20.0, 40.0]), eigenvectors=eig, atom_frac_coords=frac,
                              atom_symbols=["C", "C", "N", "Si"], atomic_masses=np.array([12.0, 12.0, 14.0, 28.0]),
                              lattice=4.0 * np.eye(3), symmetries=["A1", "Ex", "Ey"], frame=frame,
                              original_indices=np.array([4, 7, 8]))
    spectrum.defect_centre = lambda: np.array(centre)
    return spectrum


def _scene(**kw) -> PhononScene:
    return scene_from_spectrum(_spectrum(**kw), convention="normalized", step=0.1, title="test")


def test_scene_centres_the_cell_on_the_defect_and_keeps_the_mode_labels():
    scene = _scene(centre=(0.6, 0.5, 0.5))
    # each atom at its minimum image around the centre: atom 2 (x 0.9) is 0.3 to the right, atom 1 (x 0.1) 0.5
    # away (wrapped to -0.5), atom 0 at -0.1
    assert np.allclose(scene.positions[:, 0], [-0.4, -2.0, 1.2, -0.4])
    assert np.allclose(scene.positions[3], [-0.4, 1.8, 0.0])
    assert list(scene.labels) == [5, 8, 9]  # 1-based numbers of the full run
    assert scene.symmetries == ["A1", "Ex", "Ey"] and scene.defect_found
    assert any("no defect frame" in note for note in scene.notes)  # not C3v: the cell's axes


def test_scene_turns_into_the_defect_frame():
    angle = np.radians(30)
    frame = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    plain, turned = _scene(), _scene(frame=frame)
    assert np.allclose(turned.positions, plain.positions @ frame)
    assert np.allclose(turned.eigenvectors, plain.eigenvectors @ frame)
    assert np.allclose(turned.distances, plain.distances)  # a rotation about the defect
    for convention in DISPLACEMENTS:  # the displacement turns with the structure
        assert np.allclose(turned.mode_displacement(1, convention), plain.mode_displacement(1, convention) @ frame)


def test_mode_displacement_is_that_of_the_perturbed_structures():
    scene = _scene()
    for convention in DISPLACEMENTS:
        for row in range(3):
            expected = _displacement(scene.eigenvectors, scene.masses, row, 0.1 * 2.5, convention)
            assert np.allclose(scene.mode_displacement(row, convention, amplitude=2.5), expected)
    # normalized: the step as the Cartesian length of every mode
    assert np.allclose([np.linalg.norm(scene.mode_displacement(r, "normalized")) for r in range(3)], 0.1)
    assert scene.displacements([(0, 1.0), (2, 0.5)]).shape == (2, 4, 3)
    exaggeration = scene.auto_exaggeration()
    largest = np.median([np.linalg.norm(scene.mode_displacement(r), axis=1).max() for r in range(3)])
    assert largest * exaggeration == pytest.approx(0.35)


def test_several_modes_move_together_at_their_frequency_ratios():
    scene = _scene()
    d = scene.displacements([(0, 1.0), (2, 1.0)])
    freqs, phases = scene.frequencies_mev[[0, 2]], np.zeros(2)
    pos, cur = positions_at(scene, d, freqs, phases, 0.0, 10.0)
    assert np.allclose(cur, 10.0 * (d[0] + d[1])) and np.allclose(pos, scene.positions + cur)
    # a quarter of the slowest period: the slow mode at its zero, the 4x faster one back at its full swing
    _pos, cur = positions_at(scene, d, freqs, phases, 0.5, 1.0)
    assert np.allclose(cur, d[1], atol=1e-9)
    # a phase of 90 degrees: the mode starts at its zero
    _pos, cur = positions_at(scene, d[:1], freqs[:1], np.array([np.pi / 2]), 0.0, 1.0)
    assert np.allclose(cur, 0.0, atol=1e-12)
    pos, cur = positions_at(scene, np.zeros((0, 4, 3)), np.zeros(0), np.zeros(0), 1.0, 1.0)
    assert np.array_equal(pos, scene.positions) and not cur.any()


def test_a_fast_mode_beside_a_slow_one_gets_enough_frames_per_period():
    from spinlabs.gui.phonon_motion import FASTEST_PERIOD_S, SLOWEST_PERIOD_S, animation_periods

    near = animation_periods([20.0, 40.0])  # close frequencies: the slowest takes its 2 s
    assert near == pytest.approx([SLOWEST_PERIOD_S, SLOWEST_PERIOD_S / 2])
    far = animation_periods([3.0, 160.0, 0.0])  # 53x apart: 2 s would give the fast one ~2 frames a period
    assert far[1] == pytest.approx(FASTEST_PERIOD_S) and far[0] / far[1] == pytest.approx(160.0 / 3.0)
    assert far[2] == np.inf  # a zero frequency stands still
    assert np.all(animation_periods([0.0]) == np.inf)


def test_focus_alpha_fades_beyond_the_radius():
    d = np.array([0.0, 2.0, 3.0, 4.5, 30.0])
    alpha = focus_alpha(d, radius=3.0, falloff=1.5)
    assert np.allclose(alpha[:3], 1.0) and alpha[3] == pytest.approx(np.exp(-0.5)) and alpha[4] < 1e-6
    assert np.all(np.diff(alpha) <= 0)
    assert np.allclose(focus_alpha(d, None, 1.0), 1.0)
    assert focus_alpha(d, 3.0, 1.5, floor=0.1)[-1] == pytest.approx(0.1)


def test_bonds_join_covalent_neighbours():
    pos = np.array([[0, 0, 0], [1.54, 0, 0], [3.5, 0, 0], [0, 0, 0.05]])
    assert find_bonds(pos, ["C", "C", "C", "C"]).tolist() == [[0, 1], [1, 3]]  # 0-3: the same site, no bond


def test_camera_view_and_picking():
    cam = gl_scene.Camera(target=np.array([1.0, 2.0, 3.0]), distance=10.0, yaw=0.3, pitch=0.4)
    view = cam.view()
    assert np.allclose(view[:3, :3] @ view[:3, :3].T, np.eye(3))
    assert np.allclose(view @ np.append(cam.eye, 1), [0, 0, 0, 1])  # the eye at the view's origin
    assert (view @ np.append(cam.target, 1))[2] == pytest.approx(-10.0)  # the target straight ahead
    origin, direction = cam.ray(0.0, 0.0, 1.5)
    assert np.allclose(origin + 10.0 * direction, cam.target)
    centers = np.array([cam.target, cam.target + 0.5 * (cam.eye - cam.target) / 10.0, [50.0, 0, 0]])
    radii = np.array([0.3, 0.3, 0.3])
    assert gl_scene.pick_sphere(origin, direction, centers, radii) == 1  # the nearer of the two on the ray
    assert gl_scene.pick_sphere(origin, direction, centers, radii, visible=np.array([True, False, True])) == 0
    pitch = cam.pitch
    cam.orbit(0.0, 10.0)
    assert cam.pitch < np.pi / 2 and cam.pitch > pitch
    for perspective in (True, False):
        cam.perspective = perspective
        proj = cam.projection(1.5, 5.0)
        point = proj @ view @ np.append(cam.target, 1)
        assert abs(point[2] / point[3]) < 1  # the target inside the clipping volume


def test_scene_puts_the_vacancies_in_its_frame():
    angle = np.radians(30)
    frame = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    spectrum = _spectrum(frame=frame, centre=(0.5, 0.5, 0.5))
    spectrum.vacancy_sites = lambda: (["Si", "C"], np.array([[0.6, 0.5, 0.5], [0.4, 0.5, 0.5]]))  # along x
    scene = scene_from_spectrum(spectrum, convention="normalized", step=0.1)
    assert np.allclose(scene.vacancies, np.array([[0.4, 0, 0], [-0.4, 0, 0]]) @ frame)  # about the centre, turned
    assert scene.vacancy_symbols == ["Si", "C"]
    assert len(_scene().vacancies) == 0  # a structure without a vacancy (the stub's cache is empty): none


def test_a_striped_sphere_is_drawn_only_on_its_stripes():
    ctx = _gl_context()
    try:
        renderer = gl_scene.Renderer(ctx)
        fbo = ctx.simple_framebuffer((120, 120))
        fbo.use()
        cam = gl_scene.Camera(target=np.zeros(3), distance=8.0, pitch=0.0)  # z up the image: stripes across it
        ghost = gl_scene.sphere_instances(np.zeros((1, 3)), [2.0], [[1, 0, 0]], [0.5])

        def column(kind):
            fbo.clear(1.0, 1.0, 1.0, 1.0)
            renderer.draw(cam, (120, 120), 6.0, [(kind, ghost)], lines=False)
            image = np.frombuffer(fbo.read(components=3), np.uint8).reshape(120, 120, 3).astype(int)
            return 255 - image[30:90, 60, 1]  # down the middle: how much of the white is covered

        plain, striped = column(0), column(4)
        assert plain.min() > 40  # a faded sphere: covered all the way
        assert (striped < 5).sum() > 10 and (striped > 40).sum() > 10  # gaps with nothing, stripes with colour
    finally:
        ctx.release()


def test_meshes_and_cell():
    verts, tris = gl_scene.icosphere(2)
    assert len(tris) == 320 and np.allclose(np.linalg.norm(verts, axis=1), 1)
    assert gl_scene._tube(16, False).shape == (16 * 6, 6) and gl_scene._tube(16, True).shape == (16 * 6, 6)
    edges = gl_scene.cell_edges(2.0 * np.eye(3), np.full(3, -1.0))
    assert edges.shape == (24, 3) and np.allclose(np.linalg.norm(edges[1::2] - edges[::2], axis=1), 2.0)


def test_renderer_draws_the_atoms():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    try:
        renderer = gl_scene.Renderer(ctx)
        fbo = ctx.simple_framebuffer((120, 90))
        fbo.use()
        cam = gl_scene.Camera(target=np.zeros(3), distance=8.0)
        atoms = gl_scene.sphere_instances(np.array([[0.0, 0, 0], [5.0, 0, 0]]), [1.0, 1.0],
                                          [[1, 0, 0], [0, 0, 1]], [1.0, 0.5])
        bond = gl_scene.segment_instances(np.zeros((1, 3)), np.array([[0, 0, 2.0]]), [0.2], [[0, 1, 0]], [1.0])
        renderer.set_lines(gl_scene.cell_edges(4 * np.eye(3), np.full(3, -2.0)))
        renderer.draw(cam, (120, 90), 6.0, [(0, atoms), (1, bond), (2, bond)])
        image = np.frombuffer(fbo.read(components=3), np.uint8).reshape(90, 120, 3)
        centre = image[45, 60].astype(int)
        assert centre[0] > 100 and centre[1] < 80 and centre[2] < 80  # the red atom in the middle
        assert np.any(np.all(image == 255, axis=2))  # background around it
    finally:
        ctx.release()


def _gl_context():
    moderngl = pytest.importorskip("moderngl")
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenGL 3.3 context: {exc}")


def test_a_faded_bond_is_covered_just_where_it_passes_behind_a_faded_atom():
    """Behind the atom at one end, in front of it at the other (its middle nearer than the atom's centre): no
    order of whole items draws that, the peeling does."""
    ctx = _gl_context()
    try:
        renderer = gl_scene.Renderer(ctx)
        fbo = ctx.simple_framebuffer((150, 100))
        fbo.use()
        cam = gl_scene.Camera(target=np.zeros(3), distance=6.0)
        right, _up, back = cam.basis()
        atom = gl_scene.sphere_instances(np.zeros((1, 3)), [0.9], [[1, 0, 0]], [0.6])
        bond = gl_scene.segment_instances(np.array([-1.0 * back - 1.5 * right]), np.array([3.5 * back + 1.5 * right]),
                                          [0.12], [[0, 0, 1]], [0.6])

        def bond_signal(batches):
            fbo.clear(1.0, 1.0, 1.0, 1.0)
            renderer.draw(cam, (150, 100), 6.0, batches, lines=False)
            image = np.frombuffer(fbo.read(components=3), np.uint8).reshape(100, 150, 3).astype(int)
            row = image[50]
            return row[:, 2] - row[:, 1]  # along the middle row: the blue bond (the red atom adds as much G as B)

        alone = bond_signal([(1, bond)])
        both = bond_signal([(0, atom), (1, bond)])
        behind, front = slice(50, 56), slice(70, 90)  # the bond comes out of the atom's front at x ~ 60
        assert alone[behind].min() > 50 and alone[front].min() > 50
        assert both[behind].mean() < 0.6 * alone[behind].mean()  # dimmed by the atom in front of it
        assert both[front].mean() > 0.9 * alone[front].mean()  # in front of the atom: as strong as alone
    finally:
        ctx.release()


def test_a_faded_atom_does_not_hide_what_is_behind_it():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    try:
        renderer = gl_scene.Renderer(ctx)
        fbo = ctx.simple_framebuffer((120, 90))
        fbo.use()
        cam = gl_scene.Camera(target=np.zeros(3), distance=8.0)
        right, up, back = cam.basis()
        ghost = gl_scene.sphere_instances(np.array([2.0 * back]), [1.0], [[1, 1, 1]], [0.2])  # faded, in front
        bond = gl_scene.segment_instances(np.array([-2.0 * up - back]), np.array([2.0 * up - back]), [0.3], [[0, 0, 1]],
                                          [0.7])  # faded too, behind the ghost: drawn after it in its own kind
        behind = gl_scene.sphere_instances(np.array([-2.0 * back]), [0.6], [[1, 0, 0]], [0.5])  # faded, behind
        renderer.draw(cam, (120, 90), 6.0, [(0, np.concatenate([ghost, behind])), (1, bond)], lines=False)
        image = np.frombuffer(fbo.read(components=3), np.uint8).reshape(90, 120, 3).astype(int)
        centre = image[45, 60]
        assert centre[2] > centre[0] + 40 and centre[2] > centre[1] + 40  # the faded blue bond shows through
        above = image[45, 60 + 7]  # beside the bond, inside the ghost: the faded red atom behind it shows through
        assert above[0] > above[2] + 20
    finally:
        ctx.release()


def test_band_columns_put_the_components_of_a_degenerate_irrep_side_by_side():
    from spinlabs.gui.phonon_motion import band_column_key, band_columns, nearest_band

    assert band_column_key("Ex") == ("E", 0) and band_column_key("Ey") == ("E", 1)
    assert band_column_key("A1") == ("A1", -1) and band_column_key("") == ("?", -1)
    names, columns, halves = band_columns(["Ey", "A2", "B", "A1", "Ex"])
    assert names == ["A1", "A2", "E", "B"]  # A-type, then E-type, then the rest
    assert columns.tolist() == [2, 1, 3, 0, 2] and halves.tolist() == [1, -1, -1, -1, 0]
    energies = np.array([10.0, 12.0, 15.0, 30.0, 10.0])
    assert nearest_band(energies, columns, 2, 10.4, 0.5, halves, 0) == 4  # Ex: the left half
    assert nearest_band(energies, columns, 2, 10.4, 0.5, halves, 1) == 0  # Ey: the right half
    assert nearest_band(energies, columns, 0, 25.0, 1.0) is None  # nothing that close
    assert nearest_band(energies, columns, 0, 29.5, 1.0) == 3


def test_mode_bands_pick_toggle_and_zoom():
    tk = pytest.importorskip("tkinter")
    from spinlabs.gui.theme import PALETTE
    from spinlabs.gui.widgets import ModeBands, _nice_ticks

    assert _nice_ticks(0, 100, 5) == [0, 20, 40, 60, 80, 100]
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        toggled, selected = [], []
        bands = ModeBands(root, palette=PALETTE, on_toggle=toggled.append, on_select=selected.append,
                          on_hover=lambda _row: None, height=300)
        bands.pack()
        root.geometry("300x320")
        root.update()
        bands.set_modes([10.0, 50.0, 50.0, 90.0], [0.01, 0.2, 0.2, 0.05], ["A1", "Ex", "Ey", "A1"])
        assert bands.columns == ["A1", "E"] and bands.view == (0.0, pytest.approx(92.7))
        for row in range(4):  # each band picked where it is drawn
            left, right = bands._column_span(bands.column_of[row], bands.half_of[row])
            assert bands.mode_at(0.5 * (left + right), float(bands.y_of(bands.energies[row]))) == row

        class Event:
            pass

        event = Event()
        left, right = bands._column_span(1, 1)
        event.x, event.y = int(0.5 * (left + right)), int(round(float(bands.y_of(50.0))))
        bands._press_at(event)
        bands._release(event)
        assert toggled == [2]  # a click: the Ey band
        bands._zoom(event, 0.5)
        lo, hi = bands.view
        assert hi - lo == pytest.approx(0.5 * 92.7) and lo < 50.0 < hi  # about the pointer
        bands.reset_view()
        assert bands.view[0] == 0.0
    finally:
        root.destroy()


def test_mode_bands_draw_the_spectra_in_a_strip_on_the_same_energy_axis():
    tk = pytest.importorskip("tkinter")
    from spinlabs.gui.theme import PALETTE
    from spinlabs.gui.widgets import ModeBands

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        bands = ModeBands(root, palette=PALETTE, on_toggle=lambda _r: None, on_select=lambda _r: None,
                          on_hover=lambda _r: None, height=300)
        bands.pack()
        root.geometry("300x320")
        root.update()
        bands.set_modes([10.0, 50.0, 90.0], [0.01, 0.2, 0.05], ["A1", "A1", "E"])
        no_strip = bands._plot_box()
        omega = np.linspace(0.0, 100.0, 1001)
        peak = np.exp(-0.5 * ((omega - 50.0) / 2.0) ** 2)
        bands.set_spectra([("Δ1", "#2ca02c", omega, 3e4 * peak), ("Δ2", "#d62728", omega, peak)])
        x0, y0, x1, y1 = bands._plot_box()
        sx0, sy0, sx1, sy1 = bands._strip_box()
        assert x1 < no_strip[2] and sx0 > x1 and (sy0, sy1) == (y0, y1)  # the bands make room; one energy axis
        lines = [bands.coords(item) for item in bands.find_all()
                 if bands.type(item) == "line" and bands.itemcget(item, "fill") == "#d62728"]
        assert len(lines) == 1
        xs, ys = np.array(lines[0][0::2]), np.array(lines[0][1::2])
        assert xs.min() >= sx0 and xs.max() <= sx1  # inside the strip, scaled to its own maximum
        assert ys[np.argmax(xs)] == pytest.approx(float(bands.y_of(50.0)), abs=1.0)  # the peak at 50 meV
        assert bands.mode_at(0.5 * (sx0 + sx1), float(bands.y_of(50.0))) is None  # the strip picks no band
        bands._zoom(type("E", (), {"x": 0, "y": int(bands.y_of(50.0))})(), 0.25)
        lines = [bands.coords(item) for item in bands.find_all()
                 if bands.type(item) == "line" and bands.itemcget(item, "fill") == "#d62728"]
        assert min(lines[0][1::2]) >= y0 - 1 and max(lines[0][1::2]) <= y1 + 1  # zoomed with the bands, clipped
        bands.reset_view()
        bands.set_spectra([("Δ2", "#d62728", omega, peak)], sticks=[("#123456", np.array([10.0, 50.0]),
                                                                        np.array([1.0, 4.0]))])
        sticks = sorted((bands.coords(item) for item in bands.find_all()
                         if bands.type(item) == "line" and bands.itemcget(item, "fill") == "#123456"),
                        key=lambda c: c[1])
        assert len(sticks) == 2  # one per mode, from the strip's left edge, scaled to the largest
        (ax0, ay, ax1, _), (bx0, by, bx1, _) = sticks  # top first: 50 meV, then 10 meV
        assert ay == pytest.approx(float(bands.y_of(50.0))) and by == pytest.approx(float(bands.y_of(10.0)))
        assert ax0 == bx0 >= sx0 and ax1 <= sx1 and (bx1 - bx0) == pytest.approx(0.25 * (ax1 - ax0))
        bands.set_spectra(None, note="computing…")
        assert bands._has_strip() and not bands.sticks
        texts = [bands.itemcget(i, "text") for i in bands.find_all() if bands.type(i) == "text"]
        assert "computing…" in texts
        bands.set_spectra(None)
        assert not bands._has_strip() and bands._plot_box() == no_strip
    finally:
        root.destroy()


def test_viewer_shows_the_spectral_functions_once_computed():
    from types import SimpleNamespace

    from spinlabs.gui.phonon_viewer import PhononViewerTab

    omega = np.linspace(0, 100, 11)
    result = {"one": {ch: (omega, np.ones(11)) for ch in ("d0", "d1", "d2")}, "two": {}}
    answers = [None, result]
    couplings = SimpleNamespace(frequencies=np.array([10.0, 50.0]),
                                first={ch: np.array([1.0, 2.0]) for ch in ("d0", "d1", "d2")},
                                second={ch: np.array([[3.0, 9.0], [9.0, -0.5]]) for ch in ("d0", "d1", "d2")})
    coupling_answers = [None, couplings]
    shown, scheduled, sticks_shown = [], [], []

    class Session:
        def get(self, kind, settings, executor=None):
            assert kind in ("spectral", "couplings") and executor == "pool"
            answer = (answers if kind == "spectral" else coupling_answers).pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    def set_spectra(curves, note=None, sticks=None):
        shown.append((curves, note))
        sticks_shown.append(sticks)

    tab = SimpleNamespace(scene=object(), spectral="J1", spectral_status="", _spectral_poll=None,
                          app=SimpleNamespace(executor="pool"), bands=SimpleNamespace(set_spectra=set_spectra),
                          spectral_info=SimpleNamespace(configure=lambda **_k: None),
                          after=lambda ms, fn: scheduled.append(fn) or "job")
    tab._spectral_session = lambda: Session()
    tab._set_spectral_status = lambda text: setattr(tab, "spectral_status", text)
    tab._show_spectral = lambda: PhononViewerTab._show_spectral(tab)
    tab._coupling_sticks = lambda session, spectral: PhononViewerTab._coupling_sticks(tab, session, spectral)
    PhononViewerTab._show_spectral(tab)
    assert shown[-1] == (None, "computing…") and len(scheduled) == 1 and tab._spectral_poll == "job"
    PhononViewerTab._show_spectral(tab)  # the poll: the curves done, the couplings still loading
    curves, note = shown[-1]
    assert note is None and [c[0] for c in curves] == ["Δ0", "Δ1", "Δ2"]
    assert sticks_shown[-1] is None and len(scheduled) == 2  # polled again for the sticks
    answers.append(result)
    PhononViewerTab._show_spectral(tab)  # the sticks: |V|^2 at the mode energies
    assert len(sticks_shown[-1]) == 3 and len(scheduled) == 2 and "sticks" in tab.spectral_status
    _color, energies, weights = sticks_shown[-1][0]
    assert energies.tolist() == [10.0, 50.0] and weights.tolist() == [1.0, 4.0]
    tab.spectral = "J2"  # the diagonal pair weights |V2_ii|^2
    answers.append({"one": {}, "two": result["one"]})
    coupling_answers.append(couplings)
    PhononViewerTab._show_spectral(tab)
    _color, energies, weights = sticks_shown[-1][0]
    assert weights.tolist() == [9.0, 0.25] and "diagonal" in tab.spectral_status
    answers.append(result)  # a package without the two-phonon part
    PhononViewerTab._show_spectral(tab)
    assert shown[-1] == (None, "none") and "no J₂" in tab.spectral_status
    answers.append(RuntimeError("no couplings"))
    PhononViewerTab._show_spectral(tab)
    assert shown[-1] == (None, "failed") and "no couplings" in tab.spectral_status
    tab._spectral_session = lambda: None  # not a registered package
    PhononViewerTab._show_spectral(tab)
    assert shown[-1] == (None, None) and "not a registered" in tab.spectral_status
    tab.spectral = "off"
    PhononViewerTab._show_spectral(tab)
    assert shown[-1] == (None, None) and tab.spectral_status == ""


def test_help_badge_shows_its_help_on_click_only():
    tk = pytest.importorskip("tkinter")
    from spinlabs.gui.theme import PALETTE
    from spinlabs.gui.tooltips import HelpBadge

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        target = tk.Frame(root, width=200, height=120)
        target.pack()
        badge = HelpBadge(root, target, "How to use it", palette=PALETTE, family="TkDefaultFont")
        root.update()
        assert badge.winfo_ismapped() and not badge.shown
        badge.event_generate("<Enter>")
        root.update()
        assert not badge.shown  # no hover help
        assert badge.place_info()["anchor"] == "ne" and badge.place_info()["relx"] == "1"
        badge.toggle()
        root.update()
        assert badge.shown
        label = badge._tip.winfo_children()[0]
        assert label.cget("text") == "How to use it"
        badge.toggle()
        assert not badge.shown
        badge.show()
        badge.hide()
        assert not badge.shown
    finally:
        root.destroy()


def test_the_wheel_over_the_bands_zooms_them_and_leaves_the_sidebar_where_it_is():
    tk = pytest.importorskip("tkinter")
    from spinlabs.gui.theme import PALETTE
    from spinlabs.gui.widgets import ModeBands, ScrollableFrame

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        box = tk.Frame(root, width=300, height=300)  # a fixed size, whatever the window manager does
        box.pack_propagate(False)
        box.pack()
        pane = ScrollableFrame(box, palette=PALETTE)
        pane.pack(fill=tk.BOTH, expand=True)
        bands = ModeBands(pane.content, palette=PALETTE, on_toggle=print, on_select=print, on_hover=lambda _r: None,
                          height=200)
        bands.pack(fill=tk.X)
        filler = tk.Frame(pane.content, height=900)  # more than the pane shows: it scrolls
        filler.pack()
        root.wait_visibility(pane)
        for _ in range(5):  # the pane's final size and scroll region, also on a loaded machine
            root.update()
        pane.refresh()
        assert pane.canvas.yview()[1] < 1.0  # the content is taller than the pane
        bands.set_modes([10.0, 50.0, 90.0], [0.01, 0.1, 0.05], ["A1", "A1", "A1"])
        bands.view = (40.0, 60.0)  # zoomed in

        class Event:
            pass

        def wheel(widget, num):
            event = Event()
            event.widget, event.num, event.delta = widget, num, 0
            event.x_root, event.y_root = widget.winfo_rootx() + 10, widget.winfo_rooty() + 10
            event.x, event.y = 60, 100
            return event

        top = pane.canvas.yview()[0]
        event = wheel(bands, 5)  # wheel down over the bands: zoom out, the pane stays
        bands._zoom(event, 1.25)  # the bands' own binding
        pane._on_wheel(event)  # the pane's bind_all
        assert pane.canvas.yview()[0] == top and bands.view[1] - bands.view[0] == pytest.approx(25.0)
        event = wheel(pane.content, 5)  # elsewhere in the pane: it scrolls
        event.x_root, event.y_root = pane.winfo_rootx() + 10, pane.winfo_rooty() + 250
        pane._on_wheel(event)
        assert pane.canvas.yview()[0] > top
    finally:
        root.destroy()


def _c3v_cluster():
    """A C3v cluster in a 20 Å cube, the defect at the centre: an atom on the axis and two rings of three, one with
    an atom in the σv1 plane (x = 0); random eigenvectors; the defect frame the identity (n = x, C3 axis = z)."""
    atoms = [("N", 0.0, 0.0, 1.0)]
    atoms += [("C", 1.5 * np.cos(a), 1.5 * np.sin(a), 0.0) for a in np.radians([90, 210, 330])]
    atoms += [("C", 2.5 * np.cos(a), 2.5 * np.sin(a), -1.0) for a in np.radians([30, 150, 270])]
    cart = np.array([a[1:] for a in atoms])
    n = len(atoms)
    eig = np.random.default_rng(5).normal(size=(4, n, 3))
    spectrum = PhononSpectrum(frequencies_mev=np.array([10.0, 20.0, 30.0, 40.0]), eigenvectors=eig,
                              atom_frac_coords=cart / 20.0 + 0.5, atom_symbols=[a[0] for a in atoms],
                              atomic_masses=np.array([14.0] + [12.0] * (n - 1)), lattice=20.0 * np.eye(3),
                              symmetries=["A1", "A2", "Ex", "Ey"], frame=np.eye(3))
    spectrum.defect_centre = lambda: np.full(3, 0.5)
    return spectrum


def test_symmetry_operations_map_the_atoms_and_give_the_library_characters():
    from spinlabs.gui.phonon_motion import OPERATION_NAMES, apply_operation, characters, mirror_normal

    spectrum = _c3v_cluster()
    scene = scene_from_spectrum(spectrum, convention="normalized", step=0.1)
    assert scene.operations is not None and len(scene.operations) == len(OPERATION_NAMES)
    assert scene.mapping_error < 1e-9  # the cluster is exactly C3v
    assert scene.mappings[0].tolist() == list(range(7))  # E
    assert scene.mappings[1].tolist() == [0, 2, 3, 1, 5, 6, 4]  # C3 (+120°): 90 -> 210 -> 330, 30 -> 150 -> 270
    assert scene.mappings[3].tolist() == [0, 1, 3, 2, 5, 4, 6]  # σv1 (x -> -x): 210 <-> 330, 30 <-> 150
    assert np.allclose(np.abs(mirror_normal(scene.operations[3])), [1, 0, 0])
    # the characters as symmetry._mode_characters defines them: sum_i v_sigma(i) . R v_i / |v|^2 (that function
    # wraps the positions into the cell, right for a crystal but not for this isolated cluster: compared directly)
    eig = np.asarray(spectrum.eigenvectors)
    norms = np.sum(eig**2, axis=(1, 2))
    expected = np.array([[np.sum(v[m] * (v @ R.T)) for R, m in zip(scene.operations, scene.mappings)] for v in eig])
    assert np.allclose(characters(scene.eigenvectors, scene.operations, scene.mappings), expected / norms[:, None])
    # an operation and its inverse (R^T, the inverse mapping) undo each other; a field even under σv1 gives +1
    for R, m in zip(scene.operations, scene.mappings):
        image = apply_operation(eig[2], R, m)
        assert np.allclose(apply_operation(image, R.T, np.argsort(m)), eig[2])
    R, m = scene.operations[3], scene.mappings[3]
    even = eig[:1] + apply_operation(eig[:1], R, m)
    odd = eig[:1] - apply_operation(eig[:1], R, m)
    assert characters(even, [R], [m])[0, 0] == pytest.approx(1.0)
    assert characters(odd, [R], [m])[0, 0] == pytest.approx(-1.0)


def test_a_structure_without_c3v_has_no_operations():
    scene = _scene()  # four atoms on a line and one off it: no C3 axis, no frame stored
    assert scene.operations is None and any("without symmetry operations" in note for note in scene.notes)


def test_bond_halves_stop_at_the_atom_walls():
    from spinlabs.gui.phonon_motion import bond_halves

    positions = np.array([[0.0, 0, 0], [3.0, 0, 0], [3.5, 0, 0]])
    radii = np.array([0.5, 0.4, 0.4])
    start_i, mid_i, start_j, mid_j, kept = bond_halves(positions, radii, np.array([[0, 1], [1, 2]]), 0.1)
    assert kept.tolist() == [True, False]  # atoms 1 and 2 touch: no visible stretch of bond
    np.testing.assert_allclose(start_i[0], [np.sqrt(0.25 - 0.01), 0, 0])  # the tube's rim on the sphere
    np.testing.assert_allclose(start_j[0], [3.0 - np.sqrt(0.16 - 0.01), 0, 0])
    np.testing.assert_allclose(mid_i, mid_j)
    np.testing.assert_allclose(mid_i[0], 0.5 * (start_i[0] + start_j[0]))
    rim = start_i[0] + np.array([0, 0.1, 0])  # on the tube's wall where it begins: exactly on atom 0's sphere
    assert np.linalg.norm(rim - positions[0]) == pytest.approx(radii[0])


def test_the_wheel_leaves_dropdowns_and_spinboxes_alone():
    tk = pytest.importorskip("tkinter")
    from types import SimpleNamespace

    from spinlabs.gui.app import ConvergenceApp

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        assert root.bind_class("TSpinbox", "<MouseWheel>")  # Tk steps a spinbox with the wheel by default
        ConvergenceApp._style(SimpleNamespace(root=root))
        for widget_class in ("TCombobox", "TSpinbox"):
            for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                assert not root.bind_class(widget_class, event)  # the wheel scrolls the sidebar instead
        assert root.bind_class("TSpinbox", "<Key-Up>")  # the arrows and keys still step it
    finally:
        root.destroy()


def test_localization_measures_of_a_mode_on_one_atom_and_one_spread_out():
    from spinlabs.gui.phonon_motion import LOCALIZATION_MEASURES, atom_weights, localization
    from spinlabs.utils import MathUtils

    distances = np.array([0.0, 1.0, 2.0, 3.0])
    eig = np.zeros((2, 4, 3))
    eig[0, 1, 0] = 1.0  # on the atom 1 Angstrom out
    eig[1, :, 2] = 0.5  # even over the four atoms
    w = atom_weights(eig)
    assert w.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert localization(w, distances, "ipr") == pytest.approx(MathUtils.calc_ipr(eig))  # the library's IPR
    assert localization(w, distances, "ipr") == pytest.approx([1.0, 0.25])
    assert localization(w, distances, "atoms") == pytest.approx([1.0, 4.0])
    assert localization(w, distances, "median") == pytest.approx([1.0, 1.0])  # half within 1 Angstrom
    assert localization(w, distances, "mean") == pytest.approx([1.0, 1.5])
    assert localization(w, distances, "within", radius=2.0) == pytest.approx([1.0, 0.75])
    assert set(LOCALIZATION_MEASURES) == {"ipr", "atoms", "median", "mean", "within"}
    with pytest.raises(ValueError):
        localization(w, distances, "nonsense")


def test_bands_recolour_by_another_measure_and_keep_their_view():
    tk = pytest.importorskip("tkinter")
    from spinlabs.gui.theme import PALETTE
    from spinlabs.gui.widgets import ModeBands

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        bands = ModeBands(root, palette=PALETTE, on_toggle=lambda _r: None, on_select=lambda _r: None,
                          on_hover=lambda _r: None, height=300)
        bands.pack()
        root.update()
        bands.set_modes([10.0, 50.0, 90.0], [0.5, 0.01, 0.05], ["A1", "A1", "A1"])  # IPR: mode 0 localized
        ipr_colors = list(bands._colors)
        bands.view = (5.0, 60.0)
        bands.set_values([1.0, 8.0, 4.0], localized_high=False, log=False)  # a distance: mode 0 the closest
        assert bands.view == (5.0, 60.0) and bands.values.tolist() == [1.0, 8.0, 4.0]
        assert bands._colors[0] == ipr_colors[0] and bands._colors[1] == ipr_colors[1]  # both ends the same
        bands.set_values([1.0, np.nan, 4.0], localized_high=False, log=False)  # a value missing: drawn anyway
        bands.redraw()
    finally:
        root.destroy()
