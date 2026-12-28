"""PAW overlaps of WAVECAR orbitals, and the spin contamination <S^2> of a spin-polarised run.

A WAVECAR holds the plane-wave (pseudo) part of each orbital. The all-electron overlap adds the augmentation
of every atom a (PAW, Bloechl 1994):

    <psi_i|psi_j> = <psi~_i|psi~_j> + sum_a sum_kl <psi~_i|p~_k^a> Q_kl^a <p~_l^a|psi~_j>,
    Q_kl^a = <phi_k^a|phi_l^a> - <phi~_k^a|phi~_l^a>   (same l and m only),

everything from the run's POTCAR:
  * Q_kl: the "augmentation charges" block under "PAW radial sets" (equal, for the same l, to the integral of
    the all-electron minus the pseudo partial waves, stored as r phi(r) on the "grid": checked for C, N, Si);
  * the projectors: the "Reciprocal Space Part" tables, T(q) = 4 pi int p(r) j_l(q r) r^2 dr at q_i = i qmax / 100
    (A^-1), i = 0..99. The POTCAR does not state qmax (about PSMAXN / 4.96: 8 pi for C and N, 19.84 A^-1 for
    Si), so :func:`table_qmax` fits it to the Bessel transform of the "Real Space Part" (r_i = i PSRMAX / 100, A).
In the plane-wave basis <G|p~_lm^a> = T_l(|k+G|) (-i)^l Y_lm(k+G) e^{-i (k+G).R_a} / sqrt(Omega), real Y_lm.

The check that all of it is right: the PAW norms of the orbitals are 1 and same-spin orbitals orthogonal
(:attr:`SpinContamination.max_norm_error`, :attr:`SpinContamination.max_overlap_error`), to ~1e-6 for NV- and
V_Si- runs of vasp_std and vasp_gam; the plane-wave parts alone have norms 0.91-1.08.

<S^2> of the Kohn-Sham determinant (S = (N_up - N_down) / 2):

    <S^2> = S(S+1) + N_down - sum_ij |<up_i|down_j>|^2,

summed over k-points with their weights (IBZKPT), occupied orbitals only. Per up orbital,
p_i = sum_j |<up_i|down_j>|^2 is its weight inside the occupied down space: 1 for a clean paired orbital,
0 for a clean unpaired one; the contamination is sum_paired (1 - p_i) - sum_unpaired p_i.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from spinlabs.vasp import wavecar as W

NTABLE = 100  # points of each POTCAR projector table (NPSNL, NPSRNL)
OCC_THRESHOLD = 0.5
BLOCK = 256  # bands converted to complex128 at a time: large cells (576 atoms, ~1e5 plane waves) fit in a few GB
ATOM_GROUP = 32  # atoms projected in one product: few enough that their projectors fit beside a block of bands


# ------------------------------------------------------------------ POTCAR


@dataclass
class PawDataset:
    """One species of a POTCAR: what the overlaps need."""

    title: str
    element: str
    l: np.ndarray  # angular momentum of each projector channel
    recip: np.ndarray  # (nchannel, NTABLE) reciprocal-space projector tables
    real: np.ndarray  # (nchannel, NTABLE) real-space projector tables
    psmaxn: float
    psrmax: float  # A, end of the real-space tables
    q_aug: np.ndarray  # (nchannel, nchannel): <phi_k|phi_l> - <phi~_k|phi~_l> (POTCAR block; use for same l)
    grid: np.ndarray  # radial grid (A) of the partial waves
    wps: np.ndarray  # (nchannel, ngrid) pseudo partial waves, r phi~(r)
    wae: np.ndarray  # (nchannel, ngrid) all-electron partial waves, r phi(r)
    qmax: float | None = None  # A^-1, q range of the reciprocal tables (table_qmax)

    def channels(self) -> list[tuple[int, int, int]]:
        """(projector, l, m) of every projector function, m = 0 .. 2l."""
        return [(i, int(l), m) for i, l in enumerate(self.l) for m in range(2 * int(l) + 1)]

    def q_matrix(self) -> np.ndarray:
        """Q over :meth:`channels`: Q_kl for the same l and m, else 0."""
        ch = self.channels()
        q = np.zeros((len(ch), len(ch)))
        for a, (i, l, m) in enumerate(ch):
            for b, (j, l2, m2) in enumerate(ch):
                if l == l2 and m == m2:
                    q[a, b] = self.q_aug[i, j]
        return q

    def q_from_partial_waves(self) -> np.ndarray:
        """Q_kl (same l) integrated from the partial waves: a check of :attr:`q_aug`."""
        from scipy.integrate import simpson

        n = len(self.l)
        q = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if self.l[i] == self.l[j]:
                    q[i, j] = simpson(self.wae[i] * self.wae[j] - self.wps[i] * self.wps[j], x=self.grid)
        return q


def _floats(lines: list[str], i: int, n: int) -> tuple[np.ndarray, int]:
    out: list[float] = []
    while len(out) < n:
        out += [float(x) for x in lines[i].split()]
        i += 1
    return np.array(out[:n]), i


def _index(lines: list[str], text: str, start: int = 0) -> int:
    return next(k for k in range(start, len(lines)) if lines[k].strip() == text)


def read_potcar(path: str | Path) -> list[PawDataset]:
    """The PAW datasets of a POTCAR, in its order. ValueError for a non-PAW dataset."""
    text = Path(path).read_text()
    out = []
    for block in text.split("End of Dataset")[:-1]:
        lines = block.strip("\n").splitlines()
        title = re.search(r"TITEL\s*=\s*(.+)", block).group(1).strip()
        if not re.search(r"LPAW\s*=\s*T", block):
            raise ValueError(f"{path}: {title} is not a PAW dataset")
        element = title.split()[1].split("_")[0]
        k = _index(lines, "local part")
        psmaxn = float(lines[k + 1])
        ls, recip, real, psrmax = [], [], [], None
        for k in [k for k, line in enumerate(lines) if line.strip() == "Non local Part"]:
            l, n, rmax = lines[k + 1].split()
            l, n, psrmax = int(l), int(n), float(rmax)
            _, j = _floats(lines, k + 2, n * n)  # the D_ij of the channel
            for _ in range(n):
                if lines[j].strip() != "Reciprocal Space Part":
                    raise ValueError(f"{path}: {title}: no reciprocal-space projector at line {j}")
                v, j = _floats(lines, j + 1, NTABLE)
                if lines[j].strip() != "Real Space Part":
                    raise ValueError(f"{path}: {title}: no real-space projector at line {j}")
                r, j = _floats(lines, j + 1, NTABLE)
                ls.append(l)
                recip.append(v)
                real.append(r)
        k = _index(lines, "PAW radial sets")
        ngrid = int(lines[k + 1].split()[0])
        k = next(k for k, line in enumerate(lines) if "augmentation charges" in line)
        nch = len(ls)
        q_aug, _ = _floats(lines, k + 1, nch * nch)
        grid, _ = _floats(lines, _index(lines, "grid") + 1, ngrid)
        wps = [_floats(lines, k + 1, ngrid)[0] for k, line in enumerate(lines) if line.strip() == "pseudo wavefunction"]
        wae = [_floats(lines, k + 1, ngrid)[0] for k, line in enumerate(lines) if line.strip() == "ae wavefunction"]
        if len(wps) != nch or len(wae) != nch:
            raise ValueError(f"{path}: {title}: {nch} projectors but {len(wps)}/{len(wae)} partial waves")
        out.append(PawDataset(title, element, np.array(ls), np.array(recip), np.array(real), psmaxn, psrmax,
                              q_aug.reshape(nch, nch), grid, np.array(wps), np.array(wae)))
    return out


def bessel_transform(r: np.ndarray, f: np.ndarray, l: int, q: np.ndarray) -> np.ndarray:
    """4 pi int f(r) j_l(q r) r^2 dr of a radial function on grid ``r`` (A), at ``q`` (A^-1)."""
    from scipy.integrate import simpson
    from scipy.special import spherical_jn

    return np.array([4 * np.pi * simpson(f * spherical_jn(l, x * r) * r**2, x=r) for x in np.atleast_1d(q)])


def table_qmax(ds: PawDataset) -> float:
    """q range (A^-1) of the reciprocal projector tables: the one on which they equal the Bessel transform of
    the real-space ones (least squares over every channel)."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize_scalar

    r = np.arange(NTABLE) * ds.psrmax / NTABLE
    fine = np.linspace(0, r[-1], 3000)
    real = [CubicSpline(r, p)(fine) for p in ds.real]
    sample = np.arange(0, NTABLE, 5)

    def misfit(qmax: float) -> float:
        q = sample * qmax / NTABLE
        return sum(np.sum((ds.recip[i][sample] - bessel_transform(fine, real[i], int(ds.l[i]), q)) ** 2)
                   / np.sum(ds.recip[i][sample] ** 2) for i in range(len(ds.l)))

    guess = ds.psmaxn / 4.958
    res = minimize_scalar(misfit, bounds=(0.95 * guess, 1.05 * guess), method="bounded", options={"xatol": 1e-5})
    if misfit(res.x) > 1e-4 * len(ds.l):
        raise ValueError(f"{ds.title}: the reciprocal projector tables match no q range of the real-space ones "
                         f"(misfit {misfit(res.x):.1e})")
    return float(res.x)


def real_ylm(l: int, v: np.ndarray) -> np.ndarray:
    """Real spherical harmonics Y_lm(v / |v|), m = 0 .. 2l: (2l + 1, len(v)); any fixed real orthonormal set
    serves, since Q couples only the same l and m. l <= 3."""
    n = np.linalg.norm(v, axis=1)
    x, y, z = (v / np.where(n > 0, n, 1.0)[:, None]).T
    if l == 0:
        return np.full((1, len(v)), 0.5 / np.sqrt(np.pi))
    if l == 1:
        return np.sqrt(3 / (4 * np.pi)) * np.array([y, z, x])
    if l == 2:
        c = 0.5 * np.sqrt(15 / np.pi)
        return np.array([c * x * y, c * y * z, 0.25 * np.sqrt(5 / np.pi) * (3 * z * z - 1), c * x * z,
                         0.5 * c * (x * x - y * y)])
    if l == 3:
        return np.array([
            0.25 * np.sqrt(35 / (2 * np.pi)) * y * (3 * x * x - y * y),
            0.5 * np.sqrt(105 / np.pi) * x * y * z,
            0.25 * np.sqrt(21 / (2 * np.pi)) * y * (5 * z * z - 1),
            0.25 * np.sqrt(7 / np.pi) * z * (5 * z * z - 3),
            0.25 * np.sqrt(21 / (2 * np.pi)) * x * (5 * z * z - 1),
            0.25 * np.sqrt(105 / np.pi) * z * (x * x - y * y),
            0.25 * np.sqrt(35 / (2 * np.pi)) * x * (x * x - 3 * y * y)])
    raise ValueError(f"l = {l}: real spherical harmonics up to l = 3 only")


# ------------------------------------------------------------------ projections and overlaps


class PawProjector:
    """The projectors of every atom of one structure: ``datasets`` in POTCAR order, ``counts`` atoms of each,
    ``frac`` their fractional positions (in the same order, as POSCAR groups them)."""

    def __init__(self, datasets: list[PawDataset], counts, frac):
        from scipy.interpolate import CubicSpline

        frac = np.asarray(frac, dtype=float)
        if sum(counts) != len(frac) or len(counts) != len(datasets):
            raise ValueError(f"{len(frac)} positions for counts {list(counts)} of {len(datasets)} species")
        self.datasets = datasets
        for ds in datasets:
            if ds.qmax is None:
                ds.qmax = table_qmax(ds)
        self._splines = [[CubicSpline(np.arange(NTABLE) * ds.qmax / NTABLE, t) for t in ds.recip] for ds in datasets]
        self.atoms = [(s, frac[k]) for s, k in zip(np.repeat(np.arange(len(datasets)), counts), range(len(frac)))]
        self.blocks = []  # (start, stop, Q) per atom in the projection columns
        start = 0
        for s, _ in self.atoms:
            q = datasets[s].q_matrix()
            self.blocks.append((start, start + len(q), q))
            start += len(q)
        self.nproj = start

    def project(self, coeffs: np.ndarray, lattice, encut: float, kpoint, storage: str) -> np.ndarray:
        """<p~_a|psi~_n> of the stored coefficients (rows) of one k-point: (nbands, nproj), columns per atom as
        :attr:`blocks`."""
        g = W.gvectors(lattice, encut, kpoint, storage)
        if coeffs.shape[1] != len(g):
            raise ValueError(f"{coeffs.shape[1]} coefficients but {len(g)} plane waves in the ENCUT sphere")
        kpoint = np.asarray(kpoint, dtype=float)
        qv = (g + kpoint) @ (2 * np.pi * np.linalg.inv(lattice).T)
        qn = np.linalg.norm(qv, axis=1)
        vol = abs(np.linalg.det(lattice))
        ylm = {l: real_ylm(l, qv) for l in {int(l) for ds in self.datasets for l in ds.l}}
        radial = {}
        for s, ds in enumerate(self.datasets):
            if qn.max() > (NTABLE - 1) / NTABLE * ds.qmax:
                raise ValueError(f"{ds.title}: plane waves up to {qn.max():.2f} A^-1, beyond its projector table")
            for i, l in enumerate(ds.l):
                radial[(s, i)] = self._splines[s][i](qn) * ((-1j) ** int(l)) / np.sqrt(vol)
        out = np.empty((coeffs.shape[0], self.nproj), dtype=np.complex128)
        kg = g + kpoint
        groups = [(a, min(a + ATOM_GROUP, len(self.atoms))) for a in range(0, len(self.atoms), ATOM_GROUP)]
        for r in range(0, coeffs.shape[0], BLOCK):  # each block of bands converted to complex128 once
            c = np.asarray(coeffs[r:r + BLOCK], dtype=np.complex128)
            for a0, a1 in groups:  # several atoms at once: one wide product instead of one per atom
                beta = np.concatenate([
                    np.array([radial[(s, i)] * ylm[l][m] for i, l, m in self.datasets[s].channels()])
                    * np.exp(-2j * np.pi * (kg @ pos)) for s, pos in self.atoms[a0:a1]])
                start, stop = self.blocks[a0][0], self.blocks[a1 - 1][1]
                if storage == W.GAM:
                    # stored c_G (G != 0) are sqrt(2) psi(G); psi(-G) = psi(G)^*, <-G|p> = <G|p>^*, so
                    # <p|psi> = psi(0) b_0^* + 2 Re sum_G psi(G) b_G^* = Re(c . w^*) + i Im(c_0 b_0^*), w = (b_0, sqrt(2) b_G)
                    g0 = np.outer(c[:, 0], beta[:, 0].conj())
                    beta[:, 1:] *= W.GAM_SCALE
                    out[r:r + BLOCK, start:stop] = np.real(c @ beta.T.conj()) + 1j * g0.imag
                else:
                    out[r:r + BLOCK, start:stop] = c @ beta.T.conj()
        return out

    def augmentation(self, pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
        """sum_a <psi~_i|p~_a> Q_a <p~_a|psi~_j> from ``pa`` rows <psi~_i|p~> and ``pb`` rows <psi~_j|p~> (the
        complex conjugates of :meth:`project`)."""
        out = np.zeros((pa.shape[0], pb.shape[0]), dtype=np.complex128)
        for start, stop, q in self.blocks:
            out += pa[:, start:stop] @ q @ pb[:, start:stop].conj().T
        return out


def _pw_inner(a: np.ndarray, b: np.ndarray, storage: str) -> np.ndarray:
    """Plane-wave overlaps <a_i|b_j>, in complex128 blocks of BLOCK bands (the inputs may stay complex64)."""
    out = np.empty((a.shape[0], b.shape[0]), dtype=np.float64 if storage == W.GAM else np.complex128)
    for j in range(0, b.shape[0], BLOCK):
        bj = np.asarray(b[j:j + BLOCK], np.complex128)
        for i in range(0, a.shape[0], BLOCK):
            out[i:i + BLOCK, j:j + BLOCK] = W._inner(np.asarray(a[i:i + BLOCK], np.complex128), bj, storage)
    return out


def paw_overlap(path: str | Path, projector: PawProjector, spin_a: int, bands_a, spin_b: int, bands_b,
                k: int = 0, table: W.BandTable | None = None) -> np.ndarray:
    """All-electron <psi_i|psi_j> of 1-based ``bands_a`` in 0-based ``spin_a`` and ``bands_b`` in ``spin_b`` at
    k-point ``k`` of a WAVECAR."""
    table = table or W.read_band_table(path)
    a = W.read_bands(path, spin_a, bands_a, k)
    b = W.read_bands(path, spin_b, bands_b, k)
    args = (table.lattice, table.encut, table.kpoints[k], table.storage)
    pa, pb = projector.project(a, *args), projector.project(b, *args)
    return _pw_inner(a, b, table.storage) + projector.augmentation(pa.conj(), pb.conj())


# ------------------------------------------------------------------ <S^2>


@dataclass
class KpointContamination:
    k: int
    weight: float
    contamination: float  # N_down - sum_ij |<up_i|down_j>|^2 at this k-point
    up_bands: np.ndarray  # 1-based occupied up bands
    up_eigenvalues: np.ndarray  # eV
    p: np.ndarray  # weight of each occupied up orbital inside the occupied down space

    def unpaired(self, n_unpaired: int) -> np.ndarray:
        """Indices (into up_bands) of the n least-paired up orbitals."""
        return np.sort(np.argsort(self.p)[:n_unpaired])


@dataclass
class SpinContamination:
    path: Path
    storage: str
    n_up: int
    n_down: int
    s2: float  # <S^2>
    kpoints: list[KpointContamination] = field(default_factory=list)
    max_norm_error: float = 0.0  # max |<psi_n|psi_n> - 1| over the occupied orbitals (PAW check)
    max_overlap_error: float = 0.0  # max |<psi_m|psi_n>|, m != n, same spin

    @property
    def spin(self) -> float:
        return (self.n_up - self.n_down) / 2

    @property
    def contamination(self) -> float:
        return self.s2 - self.spin * (self.spin + 1)


def read_structure(path: str | Path) -> tuple[list[str], list[int], np.ndarray, np.ndarray]:
    """Species, counts, fractional positions and lattice (A) of a POSCAR/CONTCAR (VASP 5 format)."""
    lines = Path(path).read_text().splitlines()
    scale = float(lines[1].split()[0])
    lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]) * scale
    species = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    i = 7
    if lines[i].strip()[:1].lower() == "s":  # selective dynamics
        i += 1
    cartesian = lines[i].strip()[:1].lower() in "ck"
    pos = np.array([[float(x) for x in lines[i + 1 + n].split()[:3]] for n in range(sum(counts))])
    if cartesian:
        pos = pos * scale @ np.linalg.inv(lattice)
    return species, counts, pos, lattice


def _kweights(folder: Path, nk: int) -> np.ndarray:
    if nk == 1:
        return np.ones(1)
    lines = (folder / "IBZKPT").read_text().splitlines()
    if int(lines[1].split()[0]) != nk or lines[2].strip()[:1].lower() not in "rk":
        raise ValueError(f"{folder / 'IBZKPT'} does not list the WAVECAR's {nk} k-points in reciprocal coordinates")
    w = np.array([float(line.split()[3]) for line in lines[3:3 + nk]])
    return w / w.sum()


def spin_contamination(folder: str | Path, wavecar: str = "WAVECAR", structure: str = "POSCAR",
                       potcar: str = "POTCAR") -> SpinContamination:
    """<S^2> of the spin-polarised run in ``folder`` from its WAVECAR, with PAW overlaps. ``structure`` must hold
    the positions the WAVECAR was computed at (a relaxation's last ionic step: its CONTCAR only if converged;
    a wrong structure shows as PAW norms away from 1)."""
    folder = Path(folder)
    path = folder / wavecar
    table = W.read_band_table(path)
    if np.asarray(table.occupations).shape[0] != 2:
        raise ValueError(f"{path}: not spin-polarised")
    species, counts, frac, lattice = read_structure(folder / structure)
    if not np.allclose(lattice, table.lattice, atol=1e-4):
        raise ValueError(f"{folder / structure}: lattice differs from the WAVECAR's")
    datasets = read_potcar(folder / potcar)
    if [d.element for d in datasets] != species:
        raise ValueError(f"POTCAR species {[d.element for d in datasets]} differ from {structure}'s {species}")
    projector = PawProjector(datasets, counts, frac)
    occ = np.asarray(table.occupations)
    weights = _kweights(folder, len(table.kpoints))
    frac_occ = (occ > 1e-3) & (occ < 1 - 1e-3)
    if frac_occ.any():
        raise ValueError(f"{path}: {int(frac_occ.sum())} fractionally occupied orbitals; integer occupations only")
    out = SpinContamination(path, table.storage, int((occ[0, 0] > OCC_THRESHOLD).sum()),
                            int((occ[1, 0] > OCC_THRESHOLD).sum()), 0.0)
    total = 0.0
    for k, w in enumerate(weights):
        up, down = [np.flatnonzero(occ[s, k] > OCC_THRESHOLD) + 1 for s in (0, 1)]
        if (len(up), len(down)) != (out.n_up, out.n_down):
            raise ValueError(f"{path}: k-point {k + 1} has {len(up)}/{len(down)} occupied orbitals, k-point 1 "
                             f"{out.n_up}/{out.n_down}")
        args = (table.lattice, table.encut, table.kpoints[k], table.storage)
        a, b = W.read_bands(path, 0, up, k), W.read_bands(path, 1, down, k)
        pa, pb = projector.project(a, *args).conj(), projector.project(b, *args).conj()  # rows <psi|p>
        saa = _pw_inner(a, a, table.storage) + projector.augmentation(pa, pa)
        sbb = _pw_inner(b, b, table.storage) + projector.augmentation(pb, pb)
        m = _pw_inner(a, b, table.storage) + projector.augmentation(pa, pb)
        for s in (saa, sbb):
            out.max_norm_error = max(out.max_norm_error, float(np.abs(np.diag(s) - 1).max()))
            out.max_overlap_error = max(out.max_overlap_error, float(np.abs(s - np.diag(np.diag(s))).max()))
        p = np.sum(np.abs(m) ** 2, axis=1)
        c = len(down) - float(p.sum())
        total += w * c
        out.kpoints.append(KpointContamination(k, float(w), c, up, np.asarray(table.eigenvalues[0][k])[up - 1], p))
    out.s2 = out.spin * (out.spin + 1) + total
    return out
