"""Reading and rewriting WAVECAR bands, and aligning a degenerate down-spin pair to the up spin."""

import numpy as np
import pytest

from spinlabs.vasp.wavecar import (
    HSQDTM,
    align_down_pair,
    align_unpaired,
    check_full_sphere,
    consecutive_groups,
    main,
    pair_overlap,
    read_bands,
    read_eigenvalues,
    read_header,
    sphere_count,
)

NB, ENCUT, LATTICE = 4, 400.0, 1.5 * np.eye(3)
NPLW = sphere_count(LATTICE, ENCUT, np.zeros(3))  # a vasp_std WAVECAR stores the full sphere at Gamma


def _wavecar(path, up, down, eig_up=None, eig_dn=None, nplw=NPLW):
    """A spin-polarised, one k-point (Gamma), complex64 WAVECAR holding ``up`` and ``down`` (NB x NPLW
    each); ``nplw`` is the plane-wave count its k headers claim."""
    eigs = [np.arange(NB, dtype=float) if e is None else np.asarray(e, float) for e in (eig_up, eig_dn)]
    recl = NPLW * 8 + 8  # longer than the k header (4 + 3 NB doubles) and a band record
    records = [np.array([recl, 2, 45200], dtype=np.float64), np.array([1, NB, ENCUT, *LATTICE.ravel(), 0.0])]
    for coeffs, eig in zip((up, down), eigs):
        records.append(np.array([nplw, 0, 0, 0, *[x for b in range(NB) for x in (eig[b], 0.0, 1.0)]]))
        records.extend(np.asarray(c, dtype=np.complex64) for c in coeffs)
    with open(path, "wb") as f:
        for rec in records:
            raw = rec.tobytes()
            f.write(raw + b"\0" * (recl - len(raw)))


def _orthonormal(rng, n):
    q, _ = np.linalg.qr(rng.normal(size=(NPLW, n)) + 1j * rng.normal(size=(NPLW, n)))
    return q.T


def test_a_rotated_down_pair_is_aligned_back_to_the_up_pair(tmp_path):
    rng = np.random.default_rng(3)
    up = _orthonormal(rng, NB)
    theta = np.radians(74.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) * np.exp(0.4j)
    down = up.copy()
    down[2:4] = rot.T @ up[2:4]  # bands 3 and 4 (1-based): the up pair, rotated and phased
    _wavecar(tmp_path / "WAVECAR", up, down)

    assert read_header(tmp_path / "WAVECAR").nb == NB
    before = np.abs(pair_overlap(tmp_path / "WAVECAR", (3, 4)))
    assert before[0, 0] == pytest.approx(np.cos(theta), abs=1e-5)

    result = align_down_pair(tmp_path / "WAVECAR", (3, 4), out=tmp_path / "aligned")
    assert np.allclose(result.after, np.eye(2), atol=1e-5)
    assert result.angle() == pytest.approx(74.0, abs=1e-3) and result.angle("after") == pytest.approx(0.0, abs=1e-3)
    assert np.allclose(result.rotation.conj().T @ result.rotation, np.eye(2))
    # the up channel and the other down bands are untouched; the input file too
    assert np.array_equal(read_bands(tmp_path / "aligned", 0, range(1, NB + 1)), up.astype(np.complex64))
    assert np.array_equal(read_bands(tmp_path / "aligned", 1, (1, 2)), down[:2].astype(np.complex64))
    assert np.allclose(np.abs(pair_overlap(tmp_path / "WAVECAR", (3, 4))), before)
    new = read_bands(tmp_path / "aligned", 1, (3, 4)).astype(complex)
    assert np.allclose(new.conj() @ new.T, np.eye(2), atol=1e-5)  # still orthonormal


# 4 bands: 1, 2 paired; 3, 4 the degenerate unpaired pair (occupied up, empty down)
OCC_UP, OCC_DN = [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]
EIG = [0.0, 1.0, 5.0, 5.0]


def _eigenval(path, occ_up=OCC_UP, occ_dn=OCC_DN, eig_up=EIG, eig_dn=EIG):
    """An ISPIN = 2, one k-point EIGENVAL with these occupations."""
    lines = ["    1    1    1    2", "  0.1E+02  0.1E-09  0.1E-09  0.1E-09  0.5E-15", "  1.0E-004", "  CAR ",
             " unknown system", f"  {int(sum(occ_up) + sum(occ_dn))}  1  {NB}", "",
             "  0.0  0.0  0.0  0.1000000E+01"]
    lines += [f"  {b + 1}  {eig_up[b]:.6f}  {eig_dn[b]:.6f}  {occ_up[b]:.6f}  {occ_dn[b]:.6f}" for b in range(NB)]
    path.write_text("\n".join(lines) + "\n")


def _rotated_run(tmp_path, eig_dn=EIG, theta=74.0, mix_outside=False):
    rng = np.random.default_rng(5)
    up = _orthonormal(rng, NB)
    t = np.radians(theta)
    down = up.copy()
    down[2:4] = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) @ up[2:4]
    if mix_outside:  # down band 4 is a different orbital: the channels share no level
        down[3] = _orthonormal(np.random.default_rng(9), NB)[0]
    _eigenval(tmp_path / "EIGENVAL", eig_dn=eig_dn)
    _wavecar(tmp_path / "WAVECAR", up, down, EIG, eig_dn)
    return tmp_path


def test_consecutive_groups():
    assert consecutive_groups([4, 3]) == [(3, 4)]
    assert consecutive_groups([2, 4, 5]) == [(2,), (4, 5)]


def test_the_unpaired_degenerate_pair_is_aligned_in_place(tmp_path):
    run = _rotated_run(tmp_path)
    assert list(read_eigenvalues(run / "WAVECAR", 0)) == EIG
    (result,) = align_unpaired(run)
    assert result.bands == (3, 4)
    assert result.angle() == pytest.approx(74.0, abs=1e-3) and result.angle("after") == pytest.approx(0.0, abs=1e-3)
    assert np.allclose(np.abs(pair_overlap(run / "WAVECAR", (3, 4))), np.eye(2), atol=1e-5)
    assert align_unpaired(run)[0].angle() == pytest.approx(0.0, abs=1e-3)  # a second pass changes nothing


def test_a_split_pair_is_aligned_too(tmp_path):
    """An E displacement splits the pair, possibly in opposite order in the two channels: still aligned."""
    run = _rotated_run(tmp_path, eig_dn=[0.0, 1.0, 5.2, 5.0], theta=90.0)  # down pair swapped
    (result,) = align_unpaired(run)
    assert result.angle() == pytest.approx(90.0, abs=1e-3) and result.angle("after") == pytest.approx(0.0, abs=1e-3)
    assert np.allclose(np.abs(pair_overlap(run / "WAVECAR", (3, 4))), np.eye(2), atol=1e-5)


def test_channels_without_a_common_level_are_refused(tmp_path, capsys):
    run = _rotated_run(tmp_path, mix_outside=True)
    with pytest.raises(ValueError, match="do not span the same level"):
        align_unpaired(run)
    assert main(["align", str(run)]) == 1
    assert "WAVECAR alignment failed" in capsys.readouterr().out


def test_cli_reports_the_rotation(tmp_path, capsys):
    run = _rotated_run(tmp_path)
    assert main(["align", str(run)]) == 0
    assert "aligned down bands [3, 4] to up: rotation 74.0 -> 0.00 deg" in capsys.readouterr().out


def test_sphere_count_of_a_cubic_cell():
    # 1 A cubic cell: |G| = 2 pi |n|; this ENCUT keeps |n|^2 <= 2, i.e. 1 + 6 + 12 plane waves
    encut = HSQDTM * (2 * np.pi) ** 2 * 2.5
    assert sphere_count(np.eye(3), encut, np.zeros(3)) == 19
    assert sphere_count(np.eye(3), encut, np.array([0.5, 0.0, 0.0])) == sphere_count(
        np.eye(3), encut, np.array([-0.5, 0.0, 0.0])
    )


def _half_sphere():
    """vasp_gam's storage: G = 0, then one G of each +-G pair inside the ENCUT sphere of LATTICE."""
    recip = 2 * np.pi * np.linalg.inv(LATTICE).T
    n = 4
    grid = np.array([(i, j, k) for i in range(-n, n + 1) for j in range(-n, n + 1) for k in range(-n, n + 1)])
    inside = grid[HSQDTM * np.sum((grid @ recip) ** 2, axis=1) < ENCUT]
    assert len(inside) == NPLW  # the grid covers the sphere sphere_count counts
    positive = [g for g in inside if (g[2] > 0) or (g[2] == 0 and g[1] > 0) or (g[2] == 0 and g[1] == 0 and g[0] > 0)]
    return len(positive) + 1  # and G = 0


def _real_orbitals(rng, n_orbitals):
    """Orthonormal real orbitals in vasp_gam storage: rows (s_0 = c_0, half-sphere s_G = sqrt2 c_G); orthonormalised
    in the real coordinates (c_0, sqrt2 Re c_G, sqrt2 Im c_G) = (s_0, Re s_G, Im s_G), in which the full-sphere
    overlap is the dot product."""
    n_half = _half_sphere()
    q, _ = np.linalg.qr(rng.normal(size=(2 * n_half - 1, n_orbitals)))
    q = q.T
    coeffs = np.zeros((n_orbitals, n_half), dtype=complex)
    coeffs[:, 0] = q[:, 0]
    coeffs[:, 1:] = q[:, 1:n_half] + 1j * q[:, n_half:]
    return coeffs


def _gam_run(tmp_path, theta=74.0):
    """A vasp_gam run: the down pair (bands 3, 4) is the up pair rotated by ``theta`` (real), one of them
    with its sign flipped."""
    up = _real_orbitals(np.random.default_rng(11), NB)
    t = np.radians(theta)
    down = up.copy()
    down[2:4] = np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]]) @ up[2:4]
    _eigenval(tmp_path / "EIGENVAL")
    padded = [np.pad(c, ((0, 0), (0, NPLW - c.shape[1]))) for c in (up, down)]  # the records' fixed length
    _wavecar(tmp_path / "WAVECAR", *padded, EIG, EIG, nplw=_half_sphere())
    return tmp_path, up


def test_a_gamma_only_wavecar_is_recognised():
    assert _half_sphere() == (NPLW + 1) // 2


def test_vasp_gam_overlaps_are_the_full_sphere_ones(tmp_path):
    """Stored half-sphere coefficients (G != 0 scaled by sqrt2) give <a|b> = Re sum s_a^* s_b: real, and the
    overlap of the full real orbitals; the vasp_std treatment of the same file (complex) is not."""
    from spinlabs.vasp.wavecar import GAM, STD, wavecar_storage

    run, _ = _gam_run(tmp_path, theta=30.0)
    assert wavecar_storage(run / "WAVECAR") == GAM
    m = pair_overlap(run / "WAVECAR", (3, 4))
    t = np.radians(30.0)
    assert m.dtype.kind == "f"
    assert np.allclose(m, [[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]], atol=1e-5)
    wrong = pair_overlap(run / "WAVECAR", (3, 4), storage=STD)  # the vasp_std reading: a spurious imaginary part
    assert np.allclose(wrong.real, m, atol=1e-5) and np.abs(wrong.imag).max() > 1e-3


def test_vasp_gam_storage_is_the_full_sphere_with_g_scaled_by_sqrt2(tmp_path):
    """One real orbital written both ways: vasp_std (every G of the sphere) and vasp_gam (G = 0, then one G of each
    +-G pair, scaled by sqrt2, the scaling checked on NV_64 vasp_gam HSE against vasp_std PBE). The stored vasp_gam
    coefficients give the same norm and overlaps as the full sphere, and the same orbital on the grid."""
    from spinlabs.vasp.wavecar import GAM, STD, _inner, gvectors, orbital_grid

    full_g = gvectors(LATTICE, ENCUT, np.zeros(3), STD)
    half_g = gvectors(LATTICE, ENCUT, np.zeros(3), GAM)
    where = {tuple(g): i for i, g in enumerate(full_g)}
    stored = _real_orbitals(np.random.default_rng(5), NB) * np.array([0.7, 1.0, 1.3, 0.9])[:, None]  # norms != 1
    full = np.zeros((NB, len(full_g)), complex)
    for j, g in enumerate(half_g):
        c = stored[:, j] if j == 0 else stored[:, j] / np.sqrt(2)
        full[:, where[tuple(g)]] = c
        if j:
            full[:, where[tuple(-g)]] = c.conj()
    assert np.allclose(_inner(stored, stored, GAM), np.real(_inner(full, full, STD)), atol=1e-12)
    assert np.allclose(np.diag(_inner(stored, stored, GAM)), [0.49, 1.0, 1.69, 0.81])
    _wavecar(tmp_path / "gam", stored, stored, nplw=len(half_g))
    _wavecar(tmp_path / "std", full, full, nplw=len(full_g))
    for band in (1, 3):
        psi_gam = orbital_grid(tmp_path / "gam", 0, band, spacing=0.1)
        psi_std = orbital_grid(tmp_path / "std", 0, band, spacing=0.1)
        assert np.allclose(psi_gam, psi_std, atol=1e-6)  # complex64 records


def test_a_vasp_gam_down_pair_is_aligned_by_a_real_rotation(tmp_path, capsys):
    """The NV_64 HSE case: vasp_gam, the down e pair swapped. A real orthogonal rotation aligns it, so the
    orbitals stay real: the rotated down pair is the up pair again."""
    from spinlabs.vasp.wavecar import GAM

    run, up = _gam_run(tmp_path, theta=88.6)
    (result,) = align_unpaired(run)
    assert result.storage == GAM and np.isrealobj(result.rotation)
    assert np.allclose(result.rotation.T @ result.rotation, np.eye(2))
    assert result.angle() == pytest.approx(88.6, abs=1e-3) and result.angle("after") == pytest.approx(0.0, abs=1e-3)
    new = read_bands(run / "WAVECAR", 1, (3, 4))[:, : _half_sphere()]
    assert np.allclose(new, up[2:4], atol=1e-5)  # real orbitals again: the up pair, stored as vasp_gam stores it
    assert main(["align", str(run)]) == 0


def test_a_wavecar_with_another_plane_wave_count_is_refused(tmp_path):
    run = _rotated_run(tmp_path)
    up = read_bands(run / "WAVECAR", 0, range(1, NB + 1))
    _wavecar(run / "WAVECAR", up, up, nplw=NPLW - 10)
    with pytest.raises(ValueError, match="neither a vasp_std nor a vasp_gam WAVECAR"):
        check_full_sphere(run / "WAVECAR")


def test_the_bands_come_from_the_runs_eigenval(tmp_path):
    run = _rotated_run(tmp_path)
    (run / "INCAR").write_text("FERWE = 4*1.0\nFERDO = 4*0.0\n")  # not read
    assert [r.bands for r in align_unpaired(run)] == [(3, 4)]


def test_an_eigenval_with_swapped_spin_channels_is_refused(tmp_path):
    run = _rotated_run(tmp_path)
    _eigenval(run / "EIGENVAL", occ_up=OCC_DN, occ_dn=OCC_UP)
    with pytest.raises(ValueError, match="up channel must be the majority"):
        align_unpaired(run)


def test_a_missing_eigenval_fails_the_cli(tmp_path, capsys):
    run = _rotated_run(tmp_path)
    (run / "EIGENVAL").unlink()
    assert main(["align", str(run)]) == 1
    assert "WAVECAR alignment failed" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------- orbitals


def test_gvectors_are_the_encut_sphere_in_vasp_order():
    from spinlabs.vasp.wavecar import GAM, gvectors

    g = gvectors(LATTICE, ENCUT, np.zeros(3))
    assert len(g) == NPLW and np.array_equal(g[0], [0, 0, 0])
    assert len({tuple(x) for x in g}) == NPLW
    # G_z outermost, G_x innermost, each in FFT order 0, 1, ..., -1: the second G is (1, 0, 0)
    assert np.array_equal(g[1], [1, 0, 0])
    assert g[:, 2].tolist() == sorted(g[:, 2].tolist(), key=lambda z: (z < 0, z))
    half = gvectors(LATTICE, ENCUT, np.zeros(3), GAM)
    assert len(half) == (NPLW + 1) // 2 and np.array_equal(half[0], [0, 0, 0])
    full = {tuple(x) for x in half} | {tuple(-x) for x in half}
    assert full == {tuple(x) for x in g}  # one G of each +-G pair, the half with G_x >= 0
    assert half[:, 0].min() == 0


def test_a_plane_wave_orbital_on_the_grid(tmp_path):
    from spinlabs.vasp.wavecar import gvectors, orbital_grid, read_band_table, real_orbital

    g = gvectors(LATTICE, ENCUT, np.zeros(3))
    one = int(np.flatnonzero((g == [1, 0, 0]).all(axis=1))[0])
    up = np.zeros((NB, NPLW), complex)
    up[0, one] = 2.0 * np.exp(0.3j)
    _wavecar(tmp_path / "WAVECAR", up, up)
    table = read_band_table(tmp_path / "WAVECAR")
    assert table.storage == "std" and table.eigenvalues.shape == (2, 1, NB) and np.allclose(table.lattice, LATTICE)
    assert np.allclose(table.occupations, 1.0) and np.allclose(table.eigenvalues[0, 0], np.arange(NB))
    centre = np.array([0.25, 0.1, 0.0])
    psi = orbital_grid(tmp_path / "WAVECAR", 0, 1, centre=centre, spacing=0.1, table=table)
    n = np.array(psi.shape)
    assert np.all(n >= 15)  # about 0.1 A apart over 1.5 A
    u = (np.arange(n[0]) - n[0] // 2) / n[0]
    volume = abs(np.linalg.det(LATTICE))
    # exp(2 pi i x) at x = centre + u, the coefficient's phase kept, normalised over the cell
    expected = np.exp(0.3j + 2j * np.pi * (centre[0] + u)) / np.sqrt(volume)
    assert np.allclose(psi[:, 0, 0], expected, atol=1e-5)
    assert np.allclose(np.abs(psi), 1 / np.sqrt(volume), atol=1e-5)
    real, imag = real_orbital(psi)
    assert imag == pytest.approx(0.5, abs=1e-6)  # a running wave: half of it left out by any phase


def test_a_gamma_only_orbital_is_real(tmp_path):
    from spinlabs.vasp.wavecar import GAM, gvectors, orbital_grid, real_orbital

    full = sphere_count(LATTICE, ENCUT, np.zeros(3))
    half = gvectors(LATTICE, ENCUT, np.zeros(3), GAM)
    assert len(half) == (full + 1) // 2
    one = int(np.flatnonzero((half == [0, 1, 0]).all(axis=1))[0])
    up = np.zeros((NB, len(half)), complex)
    up[1, 0], up[1, one] = 0.5, np.sqrt(2)  # stored sqrt2 c_G: 0.5 + exp(2 pi i y) + exp(-2 pi i y) = 0.5 + 2 cos(2 pi y)
    _wavecar(tmp_path / "WAVECAR", up, up, nplw=len(half))
    psi = orbital_grid(tmp_path / "WAVECAR", 1, 2, spacing=0.1)
    assert np.allclose(psi.imag, 0)
    n = psi.shape[1]
    y = (np.arange(n) - n // 2) / n
    profile = psi[0, :, 0].real
    assert np.allclose(profile / profile[n // 2], (0.5 + 2 * np.cos(2 * np.pi * y)) / 2.5, atol=1e-6)
    assert real_orbital(psi)[1] == pytest.approx(0.0)


def test_real_orbital_takes_out_the_global_phase():
    from spinlabs.vasp.wavecar import real_orbital

    psi = np.array([1.0, -2.0, 0.5]) * np.exp(1.1j)
    real, imag = real_orbital(psi)
    assert imag == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(np.abs(real), [1.0, 2.0, 0.5]) and real[0] * real[1] < 0
