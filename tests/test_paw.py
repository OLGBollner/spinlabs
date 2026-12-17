"""PAW projections of WAVECAR orbitals (spinlabs.vasp.paw) and the spin contamination <S^2>.

Synthetic data only (POTCARs are licensed): Gaussian projectors, whose Bessel transforms are analytic, and
Gaussian orbitals, whose projections are analytic integrals."""

import numpy as np
import pytest

from spinlabs.vasp import wavecar as W
from spinlabs.vasp.paw import (
    NTABLE,
    PawDataset,
    PawProjector,
    read_potcar,
    real_ylm,
    spin_contamination,
    table_qmax,
)

A_P, B_PHI = 0.35, 0.45  # A: Gaussian widths of the projectors and of the orbitals
QMAX, PSRMAX = 31.0, 2.5  # A^-1, A: ranges of the projector tables
BOX, ENCUT = 5.0, 1500.0  # A (cubic cell), eV: converges Gaussians of these widths


def _gauss_radial(l, a, r):
    return r**l * np.exp(-(r**2) / (2 * a * a))


def _gauss_transform(l, a, q):
    """4 pi int r^l e^{-r^2/2a^2} j_l(q r) r^2 dr = (2 pi)^{3/2} a^{3 + 2l} q^l e^{-q^2 a^2 / 2}."""
    return (2 * np.pi) ** 1.5 * a ** (3 + 2 * l) * q**l * np.exp(-(q**2) * a * a / 2)


def _dataset(qmax=QMAX, q_aug=None):
    """One s and one p Gaussian projector channel."""
    ls = np.array([0, 1])
    q = np.arange(NTABLE) * qmax / NTABLE
    r = np.arange(NTABLE) * PSRMAX / NTABLE
    grid = np.geomspace(1e-4, 3.0, 300)
    wps = np.array([grid * _gauss_radial(l, 0.5, grid) for l in ls])  # r phi~
    return PawDataset("PAW_PBE X 01Jan2000", "X", ls,
                      np.array([_gauss_transform(l, A_P, q) for l in ls]),
                      np.array([_gauss_radial(l, A_P, r) for l in ls]),
                      psmaxn=qmax * 4.958, psrmax=PSRMAX,
                      q_aug=np.zeros((2, 2)) if q_aug is None else q_aug, grid=grid, wps=wps, wae=wps.copy())


def _orbital_coeffs(l, m, centre, storage):
    """Stored coefficients of psi(r) = r^l e^{-|r - R|^2 / 2b^2} Y_lm in the BOX cell, R = ``centre`` (fractional):
    c_G = (-i)^l Y_lm(G) F_l(G) e^{-i G.R} / sqrt(Omega) (vasp_gam: G != 0 scaled by sqrt 2)."""
    lattice = BOX * np.eye(3)
    g = W.gvectors(lattice, ENCUT, np.zeros(3), storage)
    qv = g @ (2 * np.pi * np.linalg.inv(lattice).T)
    qn = np.linalg.norm(qv, axis=1)
    c = ((-1j) ** l * real_ylm(l, qv)[m] * _gauss_transform(l, B_PHI, qn)
         * np.exp(-2j * np.pi * g @ np.asarray(centre)) / np.sqrt(BOX**3))
    if storage == W.GAM:
        c[1:] *= W.GAM_SCALE
    return lattice, c


def _radial_overlap(l):
    """int r^l e^{-r^2/2a^2} r^l e^{-r^2/2b^2} r^2 dr."""
    s2 = 1 / (1 / A_P**2 + 1 / B_PHI**2)
    return {0: np.sqrt(np.pi / 2) * s2**1.5, 1: 3 * np.sqrt(np.pi / 2) * s2**2.5}[l]


def test_real_harmonics_are_orthonormal():
    x, w = np.polynomial.legendre.leggauss(24)
    phi = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ct, ph = np.meshgrid(x, phi, indexing="ij")
    st = np.sqrt(1 - ct**2)
    v = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=-1).reshape(-1, 3)
    weights = (w[:, None] * np.full(phi.size, 2 * np.pi / phi.size)).ravel()
    y = np.vstack([real_ylm(l, v) for l in range(4)])
    assert np.allclose((y * weights) @ y.T, np.eye(16), atol=1e-10)


@pytest.mark.parametrize("storage", [W.STD, W.GAM])
def test_projections_of_gaussian_orbitals_are_the_analytic_overlaps(storage):
    """<p_lm|psi_l'm'> = delta_ll' delta_mm' int p phi r^2 dr for an orbital on the atom; another atom far
    away sees nearly nothing. Checks the plane-wave convention of the projectors: the structure factor
    e^{-i(k+G).R}, the i^l, the real harmonics, the table interpolation and the vasp_gam storage."""
    atom, far = np.array([0.3, 0.25, 0.4]), np.array([0.8, 0.75, 0.9])
    ds = _dataset()
    ds.qmax = QMAX
    proj = PawProjector([ds], [2], [atom, far])
    expect = np.zeros((4, proj.nproj))
    rows = []
    for row, (l, m) in enumerate([(0, 0), (1, 0), (1, 1), (1, 2)]):
        lattice, c = _orbital_coeffs(l, m, atom, storage)
        rows.append(c)
        expect[row, 0 if l == 0 else 1 + m] = _radial_overlap(l)
    p = proj.project(np.array(rows), lattice, ENCUT, np.zeros(3), storage)
    assert np.allclose(p[:, :4], expect[:, :4], atol=2e-4 * _radial_overlap(0))
    assert np.abs(p[:, 4:]).max() < 1e-3 * np.abs(p[:, :4]).max()


def test_the_table_q_range_is_found_from_the_real_space_tables():
    assert table_qmax(_dataset(qmax=27.3)) == pytest.approx(27.3, rel=1e-3)


def _potcar_text(ds: PawDataset, q_aug: np.ndarray) -> str:
    def block(values):
        v = np.ravel(values)
        return "\n".join(" ".join(f"{x:.12E}" for x in v[i:i + 5]) for i in range(0, len(v), 5))

    out = [f"  {ds.title}", "  1.0", " parameters from PSCTR are:", f"   TITEL  = {ds.title}",
           "   LPAW   =        T    paw PP", "   POMASS =    1.000; ZVAL   =    1.000    mass and valenz",
           " local part", f"  {ds.psmaxn}", block(np.zeros(10))]
    for l in sorted(set(ds.l)):
        idx = np.flatnonzero(ds.l == l)
        out += [" Non local Part", f"  {l}  {len(idx)}  {ds.psrmax}", block(np.eye(len(idx)))]
        for i in idx:
            out += [" Reciprocal Space Part", block(ds.recip[i]), " Real Space Part", block(ds.real[i])]
    out += [" PAW radial sets", f"  {len(ds.grid)}  1.0", "(5E20.12)", " augmentation charges (non sperical)",
            block(q_aug), " grid", block(ds.grid)]
    for i in range(len(ds.l)):
        out += [" pseudo wavefunction", block(ds.wps[i]), " ae wavefunction", block(ds.wae[i])]
    return "\n".join(out + [" End of Dataset", ""])


def test_a_potcar_dataset_is_read(tmp_path):
    ds = _dataset()
    ds.wae = ds.wps * 1.1  # all-electron partial waves: Q = 0.21 <phi~|phi~> for each channel
    q = ds.q_from_partial_waves()
    q_block = q + np.array([[0.0, 0.3], [0.3, 0.0]])  # VASP also lists the s-p moments; overlaps use same l only
    (tmp_path / "POTCAR").write_text(_potcar_text(ds, q_block))
    (got,) = read_potcar(tmp_path / "POTCAR")
    assert got.element == "X" and list(got.l) == [0, 1]
    assert got.psmaxn == pytest.approx(ds.psmaxn) and got.psrmax == pytest.approx(PSRMAX)
    assert np.allclose(got.recip, ds.recip, rtol=1e-10) and np.allclose(got.real, ds.real, rtol=1e-10)
    assert np.allclose(got.q_aug, q_block) and np.allclose(got.q_from_partial_waves(), q)
    assert np.allclose(got.q_matrix(), np.diag([q[0, 0], q[1, 1], q[1, 1], q[1, 1]]))  # s and p_y, p_z, p_x


def _write_wavecar(path, lattice, encut, up, down, occ_up, occ_dn):
    nb = up.shape[0]
    nplw = up.shape[1]
    recl = max(nplw * 8, (4 + 3 * nb) * 8, 13 * 8)
    records = [np.array([recl, 2, 45200], dtype=np.float64), np.array([1, nb, encut, *lattice.ravel(), 0.0])]
    for coeffs, occ in zip((up, down), (occ_up, occ_dn)):
        records.append(np.array([nplw, 0, 0, 0, *[x for b in range(nb) for x in (float(b), 0.0, occ[b])]]))
        records.extend(np.asarray(c, dtype=np.complex64) for c in coeffs)
    with open(path, "wb") as f:
        for rec in records:
            raw = rec.tobytes()
            f.write(raw + b"\0" * (recl - len(raw)))


def test_spin_contamination_of_a_known_determinant(tmp_path):
    """Up: three orthonormal orbitals u1..u3; down: cos t u1 + sin t u4, with u4 orthogonal to the up space.
    S = 1 and <S^2> - 2 = N_down - sum |<up|down>|^2 = sin^2 t; u2, u3 are the unpaired orbitals (p = 0) and
    u1 has p = cos^2 t. The dataset's Q = 0 (identical partial waves), so the plane-wave overlaps are the PAW
    ones, and the projections only have to run."""
    theta = 0.3
    lattice = 2.0 * np.eye(3)
    encut = 300.0
    n = len(W.gvectors(lattice, encut, np.zeros(3), W.STD))
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(n, 4)) + 1j * np.random.default_rng(4).normal(size=(n, 4)))
    u = q.T
    down = np.array([np.cos(theta) * u[0] + np.sin(theta) * u[3], u[1], u[2], u[3]])
    _write_wavecar(tmp_path / "WAVECAR", lattice, encut, u, down, [1, 1, 1, 0], [1, 0, 0, 0])
    ds = _dataset()
    (tmp_path / "POTCAR").write_text(_potcar_text(ds, np.zeros((2, 2))))
    (tmp_path / "POSCAR").write_text("test\n1.0\n" + "\n".join(" ".join(f"{x:.6f}" for x in row) for row in lattice)
                                     + "\nX\n1\nDirect\n0.1 0.2 0.3\n")
    res = spin_contamination(tmp_path)
    assert (res.n_up, res.n_down, res.spin) == (3, 1, 1.0)
    assert res.s2 == pytest.approx(2 + np.sin(theta) ** 2, abs=1e-6)
    assert res.max_norm_error < 1e-6 and res.max_overlap_error < 1e-6
    (kp,) = res.kpoints
    assert np.allclose(kp.p, [np.cos(theta) ** 2, 0, 0], atol=1e-6)
    assert list(kp.up_bands[kp.unpaired(2)]) == [2, 3]


def test_a_structure_with_other_species_is_refused(tmp_path):
    lattice = 2.0 * np.eye(3)
    n = len(W.gvectors(lattice, 300.0, np.zeros(3), W.STD))
    c = np.eye(4, n, dtype=complex)
    _write_wavecar(tmp_path / "WAVECAR", lattice, 300.0, c, c, [1, 1, 0, 0], [1, 0, 0, 0])
    (tmp_path / "POTCAR").write_text(_potcar_text(_dataset(), np.zeros((2, 2))))
    (tmp_path / "POSCAR").write_text("test\n1.0\n2 0 0\n0 2 0\n0 0 2\nY\n1\nDirect\n0 0 0\n")
    with pytest.raises(ValueError, match="POTCAR species"):
        spin_contamination(tmp_path)
