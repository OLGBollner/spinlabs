"""Read and rewrite single bands of a VASP WAVECAR, and align the unpaired down-spin orbitals to the up spin.

Used by the full spin decontamination: a spin-flipped determinant moves the electron of up band k
to down band k, which is only the same spatial orbital when the two channels chose the same basis
of a degenerate level (the NV e pair). The SCF picks that basis at random in each channel, so
:func:`align_down_pair` rotates the down-channel bands of the pair onto the up-channel ones before
the ALGO=None runs. The rotation is unitary within the pair, so the states, the density and the
energy of the SCF are unchanged.

WAVECAR layout (records of ``recl`` bytes): record 0 holds (recl, nspin, rtag), record 1
(nk, nb, encut, lattice, efermi); then per spin and k-point a header record (nplw, k, and
(eig, 0, occ) per band) followed by one record per band with its nplw plane-wave coefficients,
complex64 for rtag 45200 and complex128 for 45210.

vasp_std and vasp_gam WAVECARs are both aligned, each in its own storage (:func:`wavecar_storage`,
from each k-point's plane-wave count against the full ENCUT sphere). vasp_gam stores real orbitals
(psi(-G) = psi(G)^*) by G = 0 and one G of each +-G pair, about half the sphere, under the same
precision tag, with the G != 0 coefficients scaled by sqrt(2): stored s_0 = c_0, s_G = sqrt(2) c_G. So its
overlaps are <a|b> = a_0^* b_0 + 2 Re sum_{G != 0} a_G^* b_G = Re sum_G s_a^* s_b over the stored
coefficients, a real matrix, and the rotation is the real orthogonal one, so the rotated orbitals stay real.
(Checked on NV_64, vasp_gam 5.4.4 HSE against vasp_std PBE at the same structure: with this scaling the
lowest bands' norms agree to 1e-3 and |<HSE|PBE>| = 1.0000; read unscaled, the norms come out 1.17-2.10.
Treated as vasp_std, a vasp_gam file got a complex rotation that broke the real-wavefunction condition: the
NV_64 HSE run of 2026-11-27 had its down e pair rotated 88.6 deg that way and its ms_0 sublevels lost the
C3v symmetry. Until 2026-12-17 the overlaps here also doubled the G != 0 terms of the stored, already scaled,
coefficients: real, so the rotation stayed real, but the overlaps and the rotation were off.)
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_DTYPES = {45200: np.complex64, 45210: np.complex128}
HSQDTM = 13.605826 * 0.529177249**2  # hbar^2 / 2 m_e in eV A^2 (VASP's RYTOEV * AUTOA^2)
SPHERE_TOL = 0.01  # relative slack of the stored plane-wave count against the ENCUT sphere


@dataclass(frozen=True)
class WavecarHeader:
    recl: int
    nspin: int
    rtag: int
    nk: int
    nb: int

    @property
    def dtype(self):
        return _DTYPES[self.rtag]

    def band_record(self, spin: int, k: int, band: int) -> int:
        """Record index of 0-based ``band`` at 0-based ``spin`` and ``k``."""
        return 2 + spin * self.nk * (self.nb + 1) + k * (self.nb + 1) + 1 + band

    def k_header_record(self, spin: int, k: int) -> int:
        return 2 + spin * self.nk * (self.nb + 1) + k * (self.nb + 1)


def read_header(path: str | Path) -> WavecarHeader:
    with open(path, "rb") as f:
        recl, nspin, rtag = np.fromfile(f, dtype=np.float64, count=3).astype(int)
        if rtag not in _DTYPES:
            raise ValueError(f"{path}: unknown WAVECAR precision tag {rtag} (known: {sorted(_DTYPES)})")
        f.seek(recl)
        nk, nb = np.fromfile(f, dtype=np.float64, count=2).astype(int)
    return WavecarHeader(int(recl), int(nspin), int(rtag), int(nk), int(nb))


def sphere_count(lattice, encut: float, kpoint) -> int:
    """Plane waves G with hbar^2 |k + G|^2 / 2m < ``encut`` (eV): the full sphere vasp_std stores.

    ``lattice`` rows are the direct lattice vectors (A), ``kpoint`` is in reciprocal-lattice units.
    """
    lattice, kpoint = np.asarray(lattice, dtype=float), np.asarray(kpoint, dtype=float)
    recip = 2 * np.pi * np.linalg.inv(lattice).T  # rows b_i, a_i . b_j = 2 pi delta_ij
    gmax = np.sqrt(encut / HSQDTM)
    # |n_i + k_i| = |(k + G) . a_i| / 2 pi <= gmax |a_i| / 2 pi
    nmax = (gmax * np.linalg.norm(lattice, axis=1) / (2 * np.pi) + np.abs(kpoint)).astype(int) + 1
    n1, n2 = np.meshgrid(np.arange(-nmax[0], nmax[0] + 1), np.arange(-nmax[1], nmax[1] + 1), indexing="ij")
    plane = (n1[..., None] + kpoint[0]) * recip[0] + (n2[..., None] + kpoint[1]) * recip[1]
    count = 0
    for n3 in range(-nmax[2], nmax[2] + 1):  # one plane at a time keeps large cells cheap
        q = plane + (n3 + kpoint[2]) * recip[2]
        count += int(np.count_nonzero(HSQDTM * np.einsum("...i,...i", q, q) < encut))
    return count


STD, GAM = "std", "gam"  # vasp_std (full plane-wave sphere) and vasp_gam (half of it) storage


def wavecar_storage(path: str | Path) -> str:
    """STD when every spin and k-point of the WAVECAR stores the full ENCUT sphere (vasp_std), GAM when
    it stores about half of it at the Gamma point only (vasp_gam). ValueError for any other count."""
    path = Path(path)
    header = read_header(path)
    with open(path, "rb") as f:
        f.seek(header.recl)
        rec = np.fromfile(f, dtype=np.float64, count=12)
    encut, lattice = float(rec[2]), rec[3:12].reshape(3, 3)
    kinds = set()
    for spin in range(header.nspin):
        for k in range(header.nk):
            with open(path, "rb") as f:
                f.seek(header.k_header_record(spin, k) * header.recl)
                rec = np.fromfile(f, dtype=np.float64, count=4)
            nplw, kpoint, full = int(rec[0]), rec[1:4], sphere_count(lattice, encut, rec[1:4])
            where = f"{path}, spin {spin + 1}, k-point {k + 1}: {nplw} plane waves stored"
            if abs(nplw - full) <= SPHERE_TOL * full:
                kinds.add(STD)
            elif abs(nplw - (full + 1) / 2) <= SPHERE_TOL * full:
                if header.nk != 1 or np.any(np.abs(kpoint) > 1e-8):
                    raise ValueError(f"{where}, half the ENCUT sphere away from a single Gamma point: not a "
                                     "WAVECAR this code can read")
                kinds.add(GAM)
            else:
                raise ValueError(
                    f"{where}, but the ENCUT = {encut:g} eV sphere holds {full} (vasp_gam would store "
                    f"{(full + 1) // 2}); neither a vasp_std nor a vasp_gam WAVECAR"
                )
    if len(kinds) != 1:
        raise ValueError(f"{path}: the spins store different plane-wave sets")
    return kinds.pop()


def check_full_sphere(path: str | Path) -> None:
    """ValueError unless the WAVECAR is a vasp_std one (the full ENCUT sphere at every k-point)."""
    if wavecar_storage(path) != STD:
        raise ValueError(f"{path}: a Gamma-only (vasp_gam) WAVECAR, not vasp_std")


GAM_SCALE = np.sqrt(2.0)  # vasp_gam stores sqrt(2) c_G for every G != 0 (and c_0 as it is)


def _inner(a: np.ndarray, b: np.ndarray, storage: str) -> np.ndarray:
    """<a_i|b_j> over the full sphere from stored coefficients (rows). vasp_gam rows hold G = 0 first and
    one G of each +-G pair of a real orbital, the G != 0 ones scaled by sqrt(2) (GAM_SCALE), so
    <a|b> = a_0^* b_0 + 2 Re sum_{G != 0} a_G^* b_G is the real part of the plain sum over the stored ones."""
    if storage == STD:
        return a.conj() @ b.T
    return np.real(a.conj() @ b.T)


def _nplw(path: Path, header: WavecarHeader, spin: int, k: int) -> int:
    with open(path, "rb") as f:
        f.seek(header.k_header_record(spin, k) * header.recl)
        return int(np.fromfile(f, dtype=np.float64, count=1)[0])


def read_bands(path: str | Path, spin: int, bands, k: int = 0) -> np.ndarray:
    """Plane-wave coefficients of 1-based ``bands`` in 0-based ``spin`` at ``k``: (len(bands), nplw)."""
    path = Path(path)
    header = read_header(path)
    nplw = _nplw(path, header, spin, k)
    out = []
    with open(path, "rb") as f:
        for band in bands:
            f.seek(header.band_record(spin, k, band - 1) * header.recl)
            out.append(np.fromfile(f, dtype=header.dtype, count=nplw))
    return np.array(out)


def write_bands(path: str | Path, spin: int, bands, coeffs: np.ndarray, k: int = 0) -> None:
    """Overwrite the coefficients of 1-based ``bands`` in place (same nplw, stored in the file's precision)."""
    path = Path(path)
    header = read_header(path)
    nplw = _nplw(path, header, spin, k)
    coeffs = np.asarray(coeffs)
    if coeffs.shape != (len(bands), nplw):
        raise ValueError(f"coefficients have shape {coeffs.shape}, expected {(len(bands), nplw)}")
    with open(path, "r+b") as f:
        for band, c in zip(bands, coeffs):
            f.seek(header.band_record(spin, k, band - 1) * header.recl)
            f.write(np.ascontiguousarray(c, dtype=header.dtype).tobytes())


def pair_overlap(path: str | Path, bands, k: int = 0, storage: str | None = None) -> np.ndarray:
    """<up_i|down_j> of 1-based ``bands`` (plane-wave part, each orbital normalised), over the full sphere
    in either storage (``storage``: STD or GAM, default from the file: :func:`wavecar_storage`); real for
    vasp_gam."""
    storage = storage or wavecar_storage(path)
    up = read_bands(path, 0, bands, k).astype(np.complex128)
    dn = read_bands(path, 1, bands, k).astype(np.complex128)
    up /= np.sqrt(np.real(np.diag(_inner(up, up, storage))))[:, None]
    dn /= np.sqrt(np.real(np.diag(_inner(dn, dn, storage))))[:, None]
    return _inner(up, dn, storage)


@dataclass(frozen=True)
class PairAlignment:
    bands: tuple[int, ...]
    before: np.ndarray  # |<up_i|down_j>| before
    after: np.ndarray  # |<up_i|down_j>| after
    rotation: np.ndarray  # unitary U: new down_j = sum_i old down_i U_ij (real orthogonal for vasp_gam)
    storage: str = STD  # the WAVECAR's: STD (vasp_std) or GAM (vasp_gam)

    def angle(self, which: str = "before") -> float:
        """Rotation of a 2-band down pair against the up pair, in degrees (0 = aligned, 90 = swapped):
        arctan(|<up_1|down_2>| / |<up_1|down_1>|). The ratio drops the overall size of the overlaps,
        which stays below 1 from the PAW augmentation and the two channels' potentials."""
        m = self.before if which == "before" else self.after
        return float(np.degrees(np.arctan2(m[0, 1], m[0, 0])))


def align_down_pair(path: str | Path, bands, out: str | Path | None = None, k: int = 0) -> PairAlignment:
    """Rotate the down-channel ``bands`` (1-based) onto the up-channel ones.

    The unitary U maximises Re tr <up|down U> (polar decomposition of the overlap block
    M = <up_i|down_j>: M = W S V^H, U = V W^H), so afterwards <up_i|down'_j> = W S W^H is
    Hermitian with the largest possible diagonal. Written in place, or to a copy at ``out``.
    The band eigenvalues and occupations in the k-point header are left as they are. Returns the
    overlaps before and after. A vasp_gam WAVECAR has real overlaps (:func:`_inner`), so U is real
    orthogonal and the rotated orbitals stay real; ValueError for a WAVECAR that is neither
    (:func:`wavecar_storage`).
    """
    bands = tuple(int(b) for b in bands)
    path = Path(path)
    storage = wavecar_storage(path)
    target = Path(out) if out is not None else path
    if out is not None:
        shutil.copyfile(path, target)
    m = pair_overlap(target, bands, k, storage)
    w, _, vh = np.linalg.svd(m)
    u = vh.conj().T @ w.conj().T
    if storage == GAM:
        u = np.real(u)  # m is real, so its SVD is; dropping the zero imaginary rounding keeps psi real
    down = read_bands(target, 1, bands, k).astype(np.complex128)
    write_bands(target, 1, bands, u.T @ down, k)  # row j of the result: sum_i U_ij down_i
    return PairAlignment(bands, np.abs(m), np.abs(pair_overlap(target, bands, k, storage)), u, storage)


def read_eigenvalues(path: str | Path, spin: int, k: int = 0) -> np.ndarray:
    """Band eigenvalues (eV) of 0-based ``spin`` at ``k``, from the k-point header record."""
    path = Path(path)
    header = read_header(path)
    with open(path, "rb") as f:
        f.seek(header.k_header_record(spin, k) * header.recl)
        rec = np.fromfile(f, dtype=np.float64, count=4 + 3 * header.nb)
    return rec[4::3]


@dataclass(frozen=True)
class BandTable:
    """What a WAVECAR holds, without its coefficients: the cell, the k-points and each band's eigenvalue and
    occupation per spin and k-point (from the k-point header records)."""

    path: Path
    header: WavecarHeader
    storage: str  # STD or GAM (wavecar_storage)
    encut: float  # eV
    lattice: np.ndarray  # (3, 3) rows: the direct lattice vectors (A)
    kpoints: np.ndarray  # (nk, 3) reciprocal-lattice units
    eigenvalues: np.ndarray  # (nspin, nk, nb) eV
    occupations: np.ndarray  # (nspin, nk, nb)
    efermi: float  # eV, as the file stores it


def read_band_table(path: str | Path) -> BandTable:
    """The cell, k-points, eigenvalues and occupations of a WAVECAR (no plane-wave coefficients are read).
    ValueError for a WAVECAR that is neither vasp_std nor vasp_gam (:func:`wavecar_storage`)."""
    path = Path(path)
    header = read_header(path)
    storage = wavecar_storage(path)
    with open(path, "rb") as f:
        f.seek(header.recl)
        rec = np.fromfile(f, dtype=np.float64, count=13)
    encut, lattice, efermi = float(rec[2]), rec[3:12].reshape(3, 3).copy(), float(rec[12])
    kpoints = np.zeros((header.nk, 3))
    eig = np.zeros((header.nspin, header.nk, header.nb))
    occ = np.zeros_like(eig)
    with open(path, "rb") as f:
        for spin in range(header.nspin):
            for k in range(header.nk):
                f.seek(header.k_header_record(spin, k) * header.recl)
                rec = np.fromfile(f, dtype=np.float64, count=4 + 3 * header.nb)
                kpoints[k] = rec[1:4]
                eig[spin, k], occ[spin, k] = rec[4::3], rec[6::3]
    return BandTable(path, header, storage, encut, lattice, kpoints, eig, occ, efermi)


def _fft_index(i: int, n: int) -> int:
    """The signed frequency of FFT index ``i`` of 2 n + 1 (0, 1, ..., n, -n, ..., -1)."""
    return i - 2 * n - 1 if i > n else i


def gvectors(lattice, encut: float, kpoint, storage: str = STD) -> np.ndarray:
    """The plane waves of one k-point in the order VASP stores their coefficients: (nplw, 3) integer G in
    reciprocal-lattice units, with hbar^2 |k + G|^2 / 2m < ``encut``.

    The loop runs over G_z (outermost), G_y, G_x (innermost), each in FFT order (0, 1, ..., n, -n, ..., -1).
    vasp_gam (``storage`` GAM, Gamma only) keeps one G of each +-G pair: G_x >= 0, and for G_x = 0, G_y >= 0, and
    for G_x = G_y = 0, G_z >= 0 (VASP 5.4 and later halve x), so G = 0 comes first.
    """
    lattice, kpoint = np.asarray(lattice, dtype=float), np.asarray(kpoint, dtype=float)
    recip = 2 * np.pi * np.linalg.inv(lattice).T
    gmax = np.sqrt(encut / HSQDTM)
    nmax = (gmax * np.linalg.norm(lattice, axis=1) / (2 * np.pi) + np.abs(kpoint)).astype(int) + 1
    gz, gy, gx = np.meshgrid(*[np.array([_fft_index(i, n) for i in range(2 * n + 1)]) for n in nmax[::-1]],
                             indexing="ij")  # C order: x varies fastest, z slowest
    g = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    q = (g + kpoint) @ recip
    keep = HSQDTM * np.einsum("ij,ij->i", q, q) < encut
    if storage == GAM:
        x, y, z = g[:, 0], g[:, 1], g[:, 2]
        keep &= (x > 0) | ((x == 0) & (y > 0)) | ((x == 0) & (y == 0) & (z >= 0))
    return g[keep]


ORBITAL_SPACING = 0.18  # A: the default real-space grid spacing of an orbital (finer than the plane-wave basis needs)


def _fft_shape(g: np.ndarray, lattice: np.ndarray, spacing: float) -> tuple[int, int, int]:
    from scipy.fft import next_fast_len

    span = 2 * np.abs(g).max(axis=0) + 1  # holds every stored G (and -G) without aliasing
    want = np.ceil(np.linalg.norm(lattice, axis=1) / spacing).astype(int)
    return tuple(int(next_fast_len(int(max(s, w)))) for s, w in zip(span, want))


def orbital_grid(path: str | Path, spin: int, band: int, k: int = 0, *, centre=(0.0, 0.0, 0.0),
                 spacing: float = ORBITAL_SPACING, table: BandTable | None = None) -> np.ndarray:
    """The plane-wave part of the orbital of 1-based ``band`` in 0-based ``spin`` at ``k`` on a real-space grid
    (complex, (n1, n2, n3)): point (i, j, l) at fractional ``centre`` + ((i, j, l) - n // 2) / n, so the grid's
    middle is at ``centre`` and it covers one cell. Normalised to sum |psi|^2 dV = 1 over the cell (A^-3).

    vasp_gam orbitals come out real (the stored half of the sphere, unscaled, and its complex conjugate at -G). The grid is
    at least as fine as the plane-wave basis and about ``spacing`` (A) apart. ``table``: the file's
    :func:`read_band_table`, to skip reading it again. Without the PAW augmentation (the pseudo-orbital).
    """
    table = table or read_band_table(path)
    kpoint, lattice = table.kpoints[k], table.lattice
    g = gvectors(lattice, table.encut, kpoint, table.storage)
    coeffs = read_bands(path, spin, [band], k)[0].astype(np.complex128)
    if len(coeffs) != len(g):
        raise ValueError(f"{path}: {len(coeffs)} coefficients stored at spin {spin + 1}, k-point {k + 1}, but "
                         f"{len(g)} plane waves in the ENCUT sphere ({table.storage} storage)")
    shape = _fft_shape(g, lattice, spacing)
    centre = np.asarray(centre, dtype=float)
    coeffs = coeffs * np.exp(2j * np.pi * ((g + kpoint) @ centre))  # psi(centre + u): a shift, no interpolation
    if table.storage == GAM:  # unscale G != 0 (GAM_SCALE); psi(-G) = psi(G)^*: the other half of the sphere
        coeffs[1:] /= GAM_SCALE
        g = np.vstack([g, -g[1:]])
        coeffs = np.concatenate([coeffs, coeffs[1:].conj()])
    spectrum = np.zeros(shape, dtype=np.complex128)
    spectrum[g[:, 0] % shape[0], g[:, 1] % shape[1], g[:, 2] % shape[2]] = coeffs
    psi = np.fft.ifftn(spectrum)  # sum_G c_G exp(2 pi i G . u) / N, at u = index / n
    psi = np.fft.fftshift(psi)  # index n // 2 at u = 0: the middle at the centre
    if np.any(np.abs(kpoint) > 1e-8):  # the Bloch phase exp(i k . u) of the orbital itself
        u = np.meshgrid(*[(np.arange(n) - n // 2) / n for n in shape], indexing="ij", sparse=True)
        psi = psi * np.exp(2j * np.pi * (u[0] * kpoint[0] + u[1] * kpoint[1] + u[2] * kpoint[2]))
    if table.storage == GAM:
        psi = psi.real.astype(np.complex128)
    dv = abs(np.linalg.det(lattice)) / psi.size
    return psi / np.sqrt(np.sum(np.abs(psi) ** 2) * dv)


def real_orbital(psi: np.ndarray) -> tuple[np.ndarray, float]:
    """A complex orbital as a real one for its +- lobes: times the global phase that makes it as real as possible
    (maximising sum (Re psi)^2), and the share of |psi|^2 left in the imaginary part (0 for an orbital that is
    real up to a phase, as a non-degenerate one at Gamma is)."""
    psi = np.asarray(psi)
    if not np.iscomplexobj(psi):
        return psi.astype(float), 0.0
    theta = 0.5 * np.angle(np.sum(psi * psi))
    turned = psi * np.exp(-1j * theta)
    total = float(np.sum(np.abs(psi) ** 2))
    return turned.real, float(np.sum(turned.imag ** 2) / total) if total > 0 else 0.0


def consecutive_groups(bands) -> list[tuple[int, ...]]:
    """1-based ``bands`` split into runs of consecutive band indices."""
    groups: list[list[int]] = []
    for band in sorted(bands):
        if groups and band == groups[-1][-1] + 1:
            groups[-1].append(band)
        else:
            groups.append([band])
    return [tuple(g) for g in groups]


MIN_SPAN = 0.9  # smallest singular value of the up/down overlap block for the channels to share a level


def align_unpaired(run_dir: str | Path, min_span: float = MIN_SPAN) -> list[PairAlignment]:
    """Align the down channel to the up channel over the unpaired bands, degenerate or not.

    The unpaired bands (occupied up, empty down) come from the run's own EIGENVAL, written by the
    SCF that wrote the WAVECAR (first k-point, occupation threshold 0.5; refused when the down
    channel is the majority or a band is occupied down but empty up); each run of consecutive unpaired
    bands with two or more members is aligned in place as one set (:func:`align_down_pair`).
    There is no degeneracy condition: a displacement that splits a degenerate level (an E mode
    splitting the NV e pair) can split it in opposite order in the two channels, and the flips
    then need the down bands matched to the up ones all the same. The down unpaired orbitals are
    empty in the SCF, so the rotation leaves its state alone, and ALGO = None keeps the rotated
    orbitals. ValueError when the two channels' bands do not span the same space (smallest
    singular value of the overlap below ``min_span``): the flips would then not move an electron
    into the orbital it left, and no alignment can fix that. ValueError too for a WAVECAR that is
    neither vasp_std nor vasp_gam (:func:`wavecar_storage`).
    """
    from spinlabs.vasp.occupations import occupied_bands_from_eigenval

    run_dir = Path(run_dir)
    wavecar, eigenval = run_dir / "WAVECAR", run_dir / "EIGENVAL"
    wavecar_storage(wavecar)  # neither vasp_std nor vasp_gam: refused before anything is read
    n_up, n_dn, _, unpaired_up, unpaired_dn = occupied_bands_from_eigenval(eigenval)
    if n_up <= n_dn:
        raise ValueError(f"{eigenval}: {n_up} occupied up bands, {n_dn} down; the up channel must be the majority")
    if unpaired_dn:
        raise ValueError(f"{eigenval}: bands {sorted(unpaired_dn)} occupied down but empty up")
    unpaired = sorted(unpaired_up)
    if not unpaired:
        raise ValueError(f"no unpaired band (occupied up, empty down) in {eigenval}")
    results = []
    for group in consecutive_groups(unpaired):
        if len(group) < 2:
            continue
        span = np.linalg.svd(pair_overlap(wavecar, group), compute_uv=False)
        if span.min() < min_span:
            raise ValueError(
                f"bands {group}: the up and down channels do not span the same level "
                f"(overlap singular values {np.round(span, 3).tolist()} < {min_span})"
            )
        results.append(align_down_pair(wavecar, group))
    return results


def main(argv: list[str] | None = None) -> int:
    """``python -m spinlabs.vasp.wavecar align DIR``: align DIR/WAVECAR (see :func:`align_unpaired`)."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m spinlabs.vasp.wavecar")
    ap.add_argument("command", choices=["align"])
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    try:
        results = align_unpaired(args.run_dir)
    except (ValueError, OSError) as error:
        print(f"WAVECAR alignment failed: {error}")
        return 1
    if not results:
        print("WAVECAR: fewer than two unpaired bands, nothing to align")
    for r in results:
        line = f"aligned down bands {list(r.bands)} to up: "
        if len(r.bands) == 2:
            line += f"rotation {r.angle():.1f} -> {r.angle('after'):.2f} deg, "
        line += f"|<up_i|down_i>| {np.round(np.diag(r.before), 3).tolist()} -> {np.round(np.diag(r.after), 3).tolist()}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
