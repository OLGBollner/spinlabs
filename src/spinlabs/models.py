from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union
import numpy as np
from scipy import constants as Cn

from spinlabs.constants import CONSTANTS
from spinlabs.methods import FUNCTIONAL_HSE, normalize_functional, spin_corrected
from spinlabs.serialization import FieldSpec, SchemaError, load_npz, save_npz, _fields_from_npz, warn_unknown_keys

from spinlabs.logging_utils import get_logger

LOGGER = get_logger(__name__)


class DefectCentreError(ValueError):
    """The structure has no single defect to centre the symmetry analysis on (PhononSpectrum.defect_centre)."""

# PhononSpectrum.defect_centre per structure (lattice, positions, species): the defect it is centred on
# (a vasp.structures.DefectLocation), or the ValueError raised when there is no single one.
_DEFECT_CENTRES: dict[tuple, object] = {}

DEFECT_RADIUS_BONDS = 2.0  # defect_participation: the weight within this many bond lengths of the defect centre


def min_image_distances(frac_offsets: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Length (Angstrom) of each fractional offset at its nearest periodic image.

    Rounding the fractional coordinates finds that image only in a cell with right angles; in a
    hexagonal (120 degree) cell it can miss by a lattice vector. After rounding, the nearest image is
    among the 27 neighbouring cells.
    """
    reduced = np.asarray(frac_offsets, dtype=float)
    reduced = reduced - np.round(reduced)
    lattice = np.asarray(lattice, dtype=float)
    best = np.full(reduced.shape[:-1], np.inf)
    for shift in itertools.product((-1, 0, 1), repeat=3):
        best = np.minimum(best, np.linalg.norm((reduced + np.array(shift)) @ lattice, axis=-1))
    return best


class EnergyUnit(str, Enum):
    MHZ = "MHz"
    JOULE = "J"
    MEV = "meV"
    GHZ = "GHz"
    THZ = "THz"


def convert_energy(values: Union[float, np.ndarray], from_unit: str, to_unit: str) -> Union[float, np.ndarray]:
    """
    Converts energy / frequency values between MHz, J, meV, GHz, and THz.
    """
    if from_unit == to_unit:
        return values.copy() if isinstance(values, np.ndarray) else values

    # Convert source unit to Joules (SI)
    if from_unit == "J":
        val_j = values
    elif from_unit == "MHz":
        val_j = values * CONSTANTS["MHz2J"]
    elif from_unit == "meV":
        val_j = values * CONSTANTS["meV2J"]
    elif from_unit == "GHz":
        val_j = values * (CONSTANTS["MHz2J"] * 1e3)
    elif from_unit == "THz":
        val_j = values * (CONSTANTS["THz2meV"] * CONSTANTS["meV2J"])
    else:
        raise ValueError(f"Unsupported source unit: '{from_unit}'")

    # Convert Joules (SI) to target unit
    if to_unit == "J":
        return val_j
    elif to_unit == "MHz":
        return val_j / CONSTANTS["MHz2J"]
    elif to_unit == "meV":
        return val_j / CONSTANTS["meV2J"]
    elif to_unit == "GHz":
        return val_j / (CONSTANTS["MHz2J"] * 1e3)
    elif to_unit == "THz":
        return val_j / (CONSTANTS["THz2meV"] * CONSTANTS["meV2J"])
    else:
        raise ValueError(f"Unsupported target unit: '{to_unit}'")


# Packaged phonon spectra, one of each per defect in data/<defect>_<cell>/: the full spectrum as the
# phonon code gave it, and the mirror-aligned one (spinlabs symmetrize --align) that data packaged
# with aligned=True was displaced along.
PACKAGED_PHONON_NAME = "phonon_data.npz"
ALIGNED_PHONON_NAME = "phonon_data_aligned.npz"


def packaged_phonon_name(aligned: Optional[bool]) -> str:
    """File name of the packaged full spectrum that data with this ``aligned`` tag was displaced along."""
    return ALIGNED_PHONON_NAME if aligned else PACKAGED_PHONON_NAME

# How a perturbation run displaces the atoms along mode k (e_k: unit mass-weighted eigenvector,
# m: atomic masses, step: the tree's PERT):
#   normalized:    step * u_k / |u_k| with u_k = e_k / sqrt(m) -- every mode moves the atoms by the
#                  same Cartesian length, step (Angstrom); its normal coordinate is step * n_k
#                  with n_k = 1 / |u_k| (sqrt(amu)), see PhononSpectrum.mode_norm_factors
#   mass_weighted: step * u_k -- normal coordinate Q = step (Angstrom*sqrt(amu)), the earlier default
#   unweighted:    step * e_k -- the first NV_64 trees; Q = step * effective sqrt-mass
DISPLACEMENTS = ("normalized", "mass_weighted", "unweighted")


def displacement_convention(displacement: Optional[str], mass_weighted: bool = True) -> str:
    """The displacement convention named by ``displacement``, else the legacy ``mass_weighted`` flag."""
    if displacement is None:
        return "mass_weighted" if mass_weighted else "unweighted"
    if displacement not in DISPLACEMENTS:
        raise ValueError(f"Unknown displacement convention {displacement!r}; expected one of {DISPLACEMENTS}")
    return displacement


@dataclass
class ZFSTensor:
    """
    Represents a Zero-Field Splitting (ZFS) tensor in 3x3 Cartesian matrix form.
    Default unit is MHz.
    """

    matrix: np.ndarray  # Shape (3, 3)
    unit: str = "MHz"
    reference: Optional[np.ndarray] = None  # reference tensor (3x3) pinning the x/y axis assignment

    def __post_init__(self):
        self.matrix = np.asarray(self.matrix, dtype=float)
        if self.matrix.shape != (3, 3):
            raise ValueError(f"ZFS tensor matrix must have shape (3, 3), got {self.matrix.shape}")

    def traceless(self) -> np.ndarray:
        """Returns the traceless part of the ZFS matrix."""
        tr = np.trace(self.matrix) / 3.0
        return self.matrix - tr * np.eye(3)

    def with_reference(self, reference: np.ndarray) -> "ZFSTensor":
        """Return a copy whose axis assignment is pinned to ``reference``.

        ``reference`` is a 3x3 tensor (or principal-frame matrix) in the same
        orientation as ``self.matrix``: the returned tensor's principal axes are
        matched to those of the reference by eigenvector overlap, so that
        near-degenerate transverse axes (|D_xx| ~ |D_yy|) never swap labels
        between runs. Pass the relaxed/Q=0 tensor.
        """
        return ZFSTensor(matrix=self.matrix.copy(), unit=self.unit, reference=np.asarray(reference, dtype=float).copy())

    def principal_components(self, reference: Optional[np.ndarray] = None) -> tuple[float, float, float, np.ndarray]:
        """
        Calculates principal values (D_xx, D_yy, D_zz) and eigenvectors.

        Default convention (no reference): standard EPR convention,
        |D_zz| >= |D_yy| >= |D_xx| (with trace=0).

        If a reference tensor is given (explicitly or via ``self.reference``,
        see :meth:`with_reference`), the axes are instead matched to the
        reference's principal axes by largest eigenvector overlap, with signs
        aligned so that each axis has positive overlap with its reference
        partner. This keeps the x/y assignment continuous across runs whose
        transverse splitting |D_xx| - |D_yy| is near zero, where a magnitude
        sort can silently swap x and y (and flip the sign of E).

        Returns:
            (D_xx, D_yy, D_zz, eigenvectors)
        """
        D_tl = self.traceless()
        evals, evecs = np.linalg.eigh(D_tl)

        ref = reference if reference is not None else self.reference
        if ref is not None:
            ref_mat = np.asarray(ref, dtype=float)
            if ref_mat.shape != (3, 3):
                raise ValueError(f"reference must be a 3x3 tensor, got shape {ref_mat.shape}")
            # Reference frame: use its own principal axes (sorted convention is fine
            # here; overlap matching removes any ambiguity).
            _, _, _, R_ref = ZFSTensor(matrix=ref_mat).principal_components()
            # Greedy match each reference axis to the closest eigenvector.
            # Eigenvectors are orthonormal on both sides, so greedy is exact.
            G = np.abs(R_ref.T @ evecs)  # [ref_axis, eigvec]
            order = []
            for j in range(3):
                k = int(np.argmax(G[j]))
                order.append(k)
                G[:, k] = -1.0  # claim it
            ix, iy, iz = order
        else:
            # Sort by absolute magnitude so that |D_zz| is largest
            abs_order = np.argsort(np.abs(evals))  # [smallest, middle, largest]
            ix, iy, iz = abs_order[0], abs_order[1], abs_order[2]

        D_xx_val = evals[ix]
        D_yy_val = evals[iy]
        D_zz_val = evals[iz]

        R = np.column_stack([evecs[:, ix], evecs[:, iy], evecs[:, iz]])
        if ref is not None:
            # Sign-align each axis with its reference partner (dot > 0).
            dots = np.diag(R_ref.T @ R)
            R = R @ np.diag(np.where(dots < 0, -1.0, 1.0))
        # Ensure right-handed coordinate system for eigenvectors
        if np.linalg.det(R) < 0:
            R[:, 0] = -R[:, 0]

        return float(D_xx_val), float(D_yy_val), float(D_zz_val), R

    @property
    def D(self) -> float:
        """Axial ZFS parameter D = 3/2 * D_zz in the principal frame."""
        _, _, D_zz_val, _ = self.principal_components()
        return 1.5 * D_zz_val

    @property
    def E(self) -> float:
        """Rhombic ZFS parameter E = (D_xx - D_yy) / 2 in the principal frame."""
        D_xx_val, D_yy_val, _, _ = self.principal_components()
        return 0.5 * (D_xx_val - D_yy_val)

    @property
    def xx(self) -> float:
        return float(self.matrix[0, 0])

    @property
    def yy(self) -> float:
        return float(self.matrix[1, 1])

    @property
    def zz(self) -> float:
        return float(self.matrix[2, 2])

    @property
    def xy(self) -> float:
        return float(self.matrix[0, 1])

    @property
    def xz(self) -> float:
        return float(self.matrix[0, 2])

    @property
    def yz(self) -> float:
        return float(self.matrix[1, 2])

    def to_unit(self, target_unit: str) -> ZFSTensor:
        """Convert tensor matrix into target energy unit using convert_energy."""
        if self.unit == target_unit:
            return ZFSTensor(matrix=self.matrix.copy(), unit=self.unit, reference=self.reference)
        out_mat = convert_energy(self.matrix, self.unit, target_unit)
        return ZFSTensor(matrix=out_mat, unit=target_unit, reference=self.reference)

    def rotate(self, rotation_matrix: np.ndarray) -> ZFSTensor:
        """Rotate tensor: D' = R @ D @ R.T"""
        R = np.asarray(rotation_matrix, dtype=float)
        rotated_mat = R @ self.matrix @ R.T
        # Rotate the pinned reference frame along with the tensor, so the
        # axis assignment stays consistent with the tensor's new orientation.
        ref = None if self.reference is None else R @ np.asarray(self.reference, dtype=float) @ R.T
        return ZFSTensor(matrix=rotated_mat, unit=self.unit, reference=ref)

    @classmethod
    def decontaminated(cls, high_spin: ZFSTensor, flipped: Sequence[ZFSTensor], spin: float) -> ZFSTensor:
        """The spin-decontaminated tensor (Biktagirov) from VASP's LDMATRIX output of the sublevels.

        ``high_spin`` is the m_s = S run, ``flipped`` the m_s = S - 1 runs (one per flipped unpaired
        band), each as VASP reports it; see :func:`decontaminate_tensors`. In the unit of ``high_spin``.
        """
        unit = high_spin.unit
        matrix = decontaminate_tensors(high_spin.matrix, [t.to_unit(unit).matrix for t in flipped], spin)
        return cls(matrix=matrix, unit=unit, reference=high_spin.reference)


def check_original_indices(
    original_indices: np.ndarray,
    n_modes: int,
    n_full: Optional[int] = None,
) -> None:
    """Raise if ``original_indices`` violates the 0-based idx convention.

    It must be a 1-D integer array, one entry per kept mode, strictly
    increasing (full-spectrum order preserved), non-negative, and — when
    ``n_full`` is given — within ``[0, n_full)``.
    """
    oi = np.asarray(original_indices)
    if oi.ndim != 1 or not np.issubdtype(oi.dtype, np.integer):
        raise TypeError("original_indices must be a 1-D integer array")
    if len(oi) != n_modes:
        raise ValueError(f"original_indices has length {len(oi)} but spectrum has {n_modes} modes — inconsistent")
    if len(oi) > 1 and np.any(np.diff(oi) <= 0):
        raise ValueError("original_indices must be strictly increasing (0-based, full-spectrum order preserved)")
    if (oi < 0).any():
        raise ValueError("original_indices must be 0-based (no negative indices)")
    if n_full is not None and (oi >= n_full).any():
        raise ValueError(f"original_indices must be < n_full ({n_full}); the 0-based idx convention is broken")


def reduced_spectrum_reason(spectrum) -> Optional[str]:
    """Why ``spectrum`` is a symmetry-reduced spectrum (one mode per degenerate set), None for a full one.

    A full spectrum has every mode of the supercell, 3 per atom, each at its own index. A reduced one
    (spinlabs symmetrize, resolve_sym_phonon, filter_degenerate_partners) has fewer, with
    ``original_indices`` into the full spectrum it was reduced from (``n_full`` modes); older reduced
    files carry only the indices, or nothing but the lower mode count.
    """
    return reduced_reason(spectrum.n_modes, spectrum.n_atoms, spectrum.n_full, spectrum.original_indices)


def reduced_reason(
    n_modes: int, n_atoms: Optional[int], n_full: Optional[int] = None, original_indices=None
) -> Optional[str]:
    """reduced_spectrum_reason from the numbers alone (a phonon file's keys, without loading it):
    the mode count, the atom count (None: unknown), the recorded full size and the mode indices."""
    n = n_modes
    if n_full is not None and n_full > n:
        return f"{n} of {n_full} modes"
    if original_indices is not None and not np.array_equal(np.asarray(original_indices), np.arange(n)):
        full = n_full if n_full is not None else (3 * n_atoms if n_atoms else "more")
        return f"{n} modes, at indices into a larger spectrum of {full} modes"
    if n_atoms and n < 3 * n_atoms:
        return f"{n} modes for {n_atoms} atoms (a full spectrum has {3 * n_atoms})"
    return None


@dataclass
class PhononMode:
    """Represents a single vibrational mode."""

    index: int
    frequency_mev: float
    eigenvector: np.ndarray  # Shape (N_atoms, 3)
    symmetry: Optional[str] = None
    ipr: Optional[float] = None
    pair_id: int = -1  # index of degenerate partner mode; -1 = unknown (no spectrum)
    original_index: int = -1  # mode index in the full DFT run; -1 = unknown

    @property
    def frequency_thz(self) -> float:
        return self.frequency_mev / CONSTANTS["THz2meV"]

    @property
    def frequency_rads(self) -> float:
        return self.frequency_mev * CONSTANTS["meV2rads"]


@dataclass
class PhononSpectrum:
    """Represents a collection of phonon modes in a supercell."""

    frequencies_mev: np.ndarray  # Shape (N_modes,)
    eigenvectors: np.ndarray  # Shape (N_modes, N_atoms, 3)
    atom_frac_coords: np.ndarray  # Shape (N_atoms, 3)
    atom_symbols: list[str]  # Length N_atoms
    atomic_masses: np.ndarray  # Shape (N_atoms,)
    lattice: np.ndarray  # Shape (3, 3)
    symmetries: Optional[list[str]] = None  # Length N_modes
    iprs: Optional[np.ndarray] = None  # Shape (N_modes,)
    e_pair_complete: Optional[list[bool]] = None  # Length N_modes
    pair_ids: Optional[np.ndarray] = (
        None  # Shape (N_modes,): degenerate partner index, n_modes if unpaired (out-of-bounds sentinel)
    )
    deg_groups: Optional[list] = None  # Lists of mode indices forming complete irrep component sets
    original_indices: Optional[np.ndarray] = None  # Shape (N_modes,): mode index in the full DFT run
    n_full: Optional[int] = None  # size of the full spectrum original_indices point into
    # Whether every degenerate E set was rotated onto one mirror plane (symmetry.align_degenerate_pairs):
    # True for an aligned file, False for a symmetrized file whose sets are only classified, None unstated.
    aligned: Optional[bool] = None
    # The defect frame the modes were classified in (symmetry.defect_frame): a rotation whose columns
    # are the sigma_v1 mirror normal n, z x n and the C3 axis z, in the cell's Cartesian frame. The
    # symmetry operations, the Ex/Ey labels and the alignment mirror all follow from it.
    frame: Optional[np.ndarray] = None  # Shape (3, 3)
    frequency_unit: str = "meV"

    def __post_init__(self):
        # Symmetry labels + degeneracy groups come from the general symmetry module.
        # Stored labels are trusted; classification only runs when labels are absent.
        if self.symmetries is None and self.eigenvectors is not None and len(self.eigenvectors) > 0:
            from .symmetry import SymmetryDetectionError, classify_and_pair

            try:
                self.symmetries, self.deg_groups = classify_and_pair(self)
            except SymmetryDetectionError:
                # Structure too degenerate for spglib (synthetic test data): fall back to the
                # legacy pattern-based C3v analyzer.
                self.analyze_c3v_symmetry()
            except Exception as exc:
                # A real structure the classifier cannot handle (no character table for its point group,
                # no single defect centre), or a classifier error: leave the modes unlabelled rather than
                # guess. Parsing still works (frequencies, plots); ZFSManager reclassifies and refuses a
                # spectrum it cannot label, so no coupling is computed from unlabelled modes.
                LOGGER.warning(f"phonon modes not classified by symmetry ({type(exc).__name__}: {exc})")
        if self.e_pair_complete is None and self.symmetries is not None and len(self.frequencies_mev) > 0:
            self.check_e_pair_completeness()
        if self.original_indices is None:
            self.original_indices = np.arange(self.n_modes, dtype=int)
        if self.n_full is None:
            self.n_full = self.n_modes

    @property
    def n_modes(self) -> int:
        return len(self.frequencies_mev)

    @property
    def n_atoms(self) -> int:
        return len(self.atom_symbols)

    def check_e_pair_completeness(self, tol_mev: float = 0.05) -> list[bool]:
        """
        Determines whether each vibrational mode has both Ex and Ey pairs in the dataset.
        For A1 and A2 modes, the value is False.
        For E modes (Ex or Ey), it is True if a matching partner of opposite symmetry
        exists within frequency tolerance tol_mev, otherwise False.
        """
        if self.symmetries is None or len(self.frequencies_mev) == 0:
            self.e_pair_complete = None
            return []

        n = len(self.frequencies_mev)
        completeness = [False] * n
        matched = set()

        for i in range(n):
            sym_i = self.symmetries[i]
            if sym_i not in ("Ex", "Ey") or i in matched:  # a paired mode must not pair again
                continue

            target_sym = "Ey" if sym_i == "Ex" else "Ex"
            freq_i = self.frequencies_mev[i]

            best_j = None
            min_diff = float("inf")
            for j in range(n):
                if j == i or j in matched:
                    continue
                if self.symmetries[j] == target_sym:
                    diff = abs(self.frequencies_mev[j] - freq_i)
                    if diff < tol_mev and diff < min_diff:
                        min_diff = diff
                        best_j = j

            if best_j is not None:
                completeness[i] = True
                completeness[best_j] = True
                matched.add(i)
                matched.add(best_j)

        self.e_pair_complete = completeness
        return completeness

    def build_pair_ids(self, tol_mev: float = 0.05) -> np.ndarray:
        """Deprecated: use spinlabs.symmetry.classify_and_pair (deg_groups)."""
        """
        Builds the symmetric pair_ids mapping between degenerate E-mode partners.

        pair_ids[i] is the index of mode i's degenerate partner (Ex <-> Ey within
        tol_mev), or n_modes if unpaired — the sentinel is deliberately out of bounds
        so that unguarded indexing (e.g. freqs[pair_ids[i]]) raises IndexError instead
        of silently wrapping around to the last element (as -1 would).
        The relation must be a strict involution:
        pair_ids[i] = j implies pair_ids[j] = i. Degenerate chains (a mode whose
        partner is already paired with a different mode) raise ValueError loudly.
        """
        if self.symmetries is None:
            self.pair_ids = np.full(self.n_modes, self.n_modes, dtype=int)
            return self.pair_ids

        n = self.n_modes
        pair_ids = np.full(n, n, dtype=int)
        # General path: use degeneracy groups from the symmetry module when present.
        if self.deg_groups is not None:
            for group in self.deg_groups:
                if len(group) == 2:
                    i, j = int(group[0]), int(group[1])
                    pair_ids[i] = j
                    pair_ids[j] = i
                # groups of 1 or >2 stay unpaired (n sentinel); chains impossible by construction
            self.pair_ids = pair_ids
            return self.pair_ids

        for i in range(n):
            sym_i = self.symmetries[i]
            if sym_i not in ("Ex", "Ey") or pair_ids[i] != n:
                continue

            target_sym = "Ey" if sym_i == "Ex" else "Ex"
            freq_i = self.frequencies_mev[i]

            best_j = None
            min_diff = float("inf")
            for j in range(n):
                if j == i or pair_ids[j] != n:
                    continue
                if self.symmetries[j] == target_sym:
                    diff = abs(self.frequencies_mev[j] - freq_i)
                    if diff < tol_mev and diff < min_diff:
                        min_diff = diff
                        best_j = j

            if best_j is not None:
                # Strict involution: best_j must be unpaired here because of the
                # pair_ids[j] != n guard above, so no chains can form.
                pair_ids[i] = best_j
                pair_ids[best_j] = i

        self.pair_ids = pair_ids
        return self.pair_ids

    def validate_pair_ids(self) -> None:
        """
        Raises ValueError if pair_ids is not a strict symmetric involution
        (pair_ids[i] = j implies pair_ids[j] = i). Chains fail loudly.
        """
        if self.pair_ids is None:
            return
        n = len(self.pair_ids)
        for i, j in enumerate(self.pair_ids):
            if j >= n:
                continue
            if self.pair_ids[j] != i:
                raise ValueError(
                    f"Invalid pair_ids: mode {i} pairs with {j}, but mode {j} "
                    f"pairs with {self.pair_ids[j]}. "
                    "pair_ids must be a strict symmetric involution (no degenerate chains)."
                )

    def index_of_original(self, original_index: int) -> Optional[int]:
        """
        Maps a mode index from the full DFT run (original indexing) to its
        position in this spectrum. Returns None if the mode was dropped.
        """
        if self.original_indices is None:
            return original_index if 0 <= original_index < self.n_modes else None
        hits = np.where(self.original_indices == original_index)[0]
        return int(hits[0]) if len(hits) else None

    def infer_original_indices(self, raw_perturbations: dict[int, float], tol_rel: float = 0.05) -> bool:
        """
        Legacy fallback: reconstructs original_indices by matching raw perturbation
        amplitudes to phonon frequencies. For mass-weighted runs q = q0 * sqrt(2*omega/hbar),
        so the perturbation amplitude squared is proportional to the mode frequency and a
        rank matching (sorted pert^2 vs sorted frequency) recovers the mapping. Normalized
        and unweighted runs carry a per-mode factor w_k (q = q0 * w_k * sqrt(2*omega/hbar),
        see get_phonon_pert), so pert^2 is proportional to omega * w_k^2 and the matching
        may fail or mismatch modes on such data.

        Only runs when the raw index set clearly exceeds this spectrum's modes
        (i.e. the phonon file dropped modes without recording which). Returns True
        if a consistent mapping was found, False otherwise.

        Assumes degenerate E pairs share a frequency; ties are matched in index order.
        """
        n_raw = max(raw_perturbations) + 1 if raw_perturbations else 0
        if n_raw <= self.n_modes:
            return False

        # Fit the proportionality constant q0^2 from rank matching
        raw_sorted = sorted(raw_perturbations.items(), key=lambda kv: kv[1])
        freq_pos = np.argsort(self.frequencies_mev)
        if len(raw_sorted) != self.n_modes:
            LOGGER.warning(
                f"raw ZFS data covers {len(raw_sorted)} modes but spectrum has "
                f"{self.n_modes}; cannot infer original_indices by rank matching. "
                "Modes will be dropped loudly instead of silently mismatched."
            )
            return False

        # Check proportionality quality first
        p2 = np.array([p for _, p in raw_sorted]) ** 2
        f = self.frequencies_mev[freq_pos]
        valid = f > 0
        if valid.sum() < 2:
            return False
        c = np.corrcoef(p2[valid], f[valid])[0, 1]
        if c < 1 - tol_rel:
            LOGGER.warning(
                f"perturbation-frequency correlation is only {c:.4f}; "
                "refusing to infer original_indices from a dubious match."
            )
            return False

        q0_2 = float(np.median(p2[valid] / f[valid]))
        residuals = np.abs(p2 - q0_2 * f) / (q0_2 * f + 1e-30)
        bad = int(np.sum(residuals[valid] > tol_rel))
        if bad > 0:
            LOGGER.warning(
                f"{bad} modes deviate > {tol_rel:.0%} from the fitted "
                f"q0^2 = {q0_2:.3e}; inferred original_indices may be unreliable."
            )

        original_indices = np.full(self.n_modes, -1, dtype=int)
        # Raw indices are 1-based folders minus 1; they map in sorted-perturbation order
        # to sorted-frequency positions. Degenerate twins (same frequency) are matched
        # in raw-index order, mirroring how the perturbation folders were generated.
        for pos, (raw_idx, _) in zip(freq_pos, raw_sorted):
            original_indices[pos] = raw_idx

        self.original_indices = original_indices
        LOGGER.info(
            f"inferred original_indices for a legacy phonon file by amplitude-frequency "
            f"rank matching (corr={c:.5f}, q0^2={q0_2:.3e}). "
            "Regenerate the phonon npz with explicit original_indices for a principled mapping."
        )
        return True

    def get_mode(self, idx: int) -> PhononMode:
        sym = self.symmetries[idx] if self.symmetries is not None else None
        ipr_val = float(self.iprs[idx]) if self.iprs is not None else None
        pair = int(self.pair_ids[idx]) if self.pair_ids is not None else -1  # -1 = unknown (no spectrum attached)
        orig = int(self.original_indices[idx]) if self.original_indices is not None else idx
        return PhononMode(
            index=idx,
            frequency_mev=float(self.frequencies_mev[idx]),
            eigenvector=self.eigenvectors[idx],
            symmetry=sym,
            ipr=ipr_val,
            pair_id=pair,
            original_index=orig,
        )

    def filter_by_energy(self, min_mev: float = -np.inf, max_mev: float = np.inf) -> np.ndarray:
        """Returns mode indices within energy range [min_mev, max_mev]."""
        mask = (self.frequencies_mev >= min_mev) & (self.frequencies_mev <= max_mev)
        return np.where(mask)[0]

    def filter_by_symmetry(self, symmetry_label: str) -> np.ndarray:
        """Returns mode indices matching the given symmetry label."""
        if self.symmetries is None:
            return np.array([], dtype=int)
        return np.array([i for i, sym in enumerate(self.symmetries) if sym == symmetry_label], dtype=int)

    def frequencies_to_unit(self, target_unit: str) -> np.ndarray:
        """Convert mode frequencies from meV to target energy/frequency unit."""
        return convert_energy(self.frequencies_mev, "meV", target_unit)

    def translate_defect_to_origin(
        self, defect_pos: Optional[np.ndarray] = None, wrap: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        frac_atoms = self.atom_frac_coords
        lattice = self.lattice
        inv_lat = np.linalg.inv(lattice)

        if defect_pos is None:
            try:
                defect_frac = self.defect_centre()
            except ValueError as exc:
                LOGGER.warning(f"could not identify the defect centre ({exc}); no shift applied")
                return frac_atoms, np.zeros(3)
        else:
            defect_pos = np.asarray(defect_pos, dtype=float)
            defect_frac = defect_pos @ inv_lat

        shifted_frac = frac_atoms - defect_frac
        if wrap:
            shifted_frac = np.mod(shifted_frac, 1.0)

        return shifted_frac, defect_frac

    def analyze_c3v_symmetry(self) -> list[str]:
        """
        Analyzes C3v point group symmetry representations (A1, A2, Ex, Ey) for each phonon mode.

        Deprecated: use spinlabs.symmetry.classify_modes, which detects the
        point group and classifies via general projection. This
        legacy method is kept as a validation reference only.
        """
        import warnings

        warnings.warn(
            "analyze_c3v_symmetry is deprecated; use spinlabs.symmetry.classify_modes "
            "(general projection). Kept as a validation reference.",
            DeprecationWarning,
            stacklevel=2,
        )
        from spinlabs.utils import MathUtils

        try:
            frac_atoms, _ = self.translate_defect_to_origin()
        except Exception:
            self.symmetries = ["A1"] * self.n_modes
            return self.symmetries

        symbols = np.array(self.atom_symbols)
        freqs = self.frequencies_mev
        eigs = self.eigenvectors
        lattice = self.lattice

        if "Si" in symbols and "Cl" in symbols:
            principal_axis = [0, 0, 1]
            reflection_normal = [1, 0, 0]
        elif "C" in symbols and "N" in symbols:
            principal_axis = [1, 1, 1]
            reflection_normal = [1, -1, 0]
        else:
            principal_axis = [0, 0, 1]
            reflection_normal = [1, 0, 0]

        R_C3 = MathUtils.rotation_around_symmetry_axis(principal_axis, 3)
        R_sv = MathUtils.reflection_matrix(reflection_normal)

        inv_lat = np.linalg.inv(lattice)
        num_atoms = frac_atoms.shape[0]
        num_modes = eigs.shape[0]
        cart_atoms = frac_atoms @ lattice

        def get_mapping(R):
            mapping = np.zeros(num_atoms, dtype=int)
            rotated_cart = cart_atoms @ R.T
            rot_frac = np.mod(rotated_cart @ inv_lat, 1.0)
            orig_frac = np.mod(frac_atoms, 1.0)

            for i in range(num_atoms):
                diffs = np.mod(orig_frac - rot_frac[i] + 0.5, 1.0) - 0.5
                dists = np.linalg.norm(diffs @ lattice, axis=1)
                valid_indices = np.where(symbols == symbols[i])[0]
                if len(valid_indices) == 0:
                    mapping[i] = i
                else:
                    mapping[i] = valid_indices[np.argmin(dists[valid_indices])]
            return mapping

        map_C3 = get_mapping(R_C3)
        map_sv = get_mapping(R_sv)

        results_dict = {"idx": [], "freqs": [], "sym": [], "char_C3": [], "char_sv": []}

        for m in range(num_modes):
            eig = eigs[m]
            char_C3 = np.trace(np.dot(eig[map_C3], R_C3 @ eig.T))
            char_sv = np.trace(np.dot(eig[map_sv], R_sv @ eig.T))

            if char_C3 > 0.8:
                sym = "A1" if char_sv > 0.0 else "A2"
            else:
                sym = "Ex" if char_sv > 0.0 else "Ey"

            results_dict["idx"].append(m)
            results_dict["freqs"].append(freqs[m])
            results_dict["sym"].append(sym)
            results_dict["char_C3"].append(char_C3)
            results_dict["char_sv"].append(char_sv)

        sort_indices = np.argsort(results_dict["idx"])
        output_dict = {key: np.array(value)[sort_indices] for key, value in results_dict.items()}

        self.symmetries = [str(s) for s in output_dict["sym"]]
        return self.symmetries

    def get_phonon_pert(
        self,
        perturbation_scale_si: float = 1.0,
        perturbation_scale: Optional[float] = None,
        *,
        mass_weighted: bool = True,
        displacement: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Computes mass-weighted perturbation displacements (SI), frequencies (J), symmetries, and IPRs.

        The perturbation amplitude for each mode follows the mass-weighted
        phonon coordinate  q = Q * sqrt(2*omega/hbar), with Q the mode's normal
        coordinate for a step q0 (the scale). Modes with frequency <= 0 get None, and so do the
        rigid translations (:meth:`translation_modes`) whatever the sign of their numerical
        frequency: a translation does not change the ZFS, and the 1/sqrt(omega) of a frequency
        near zero would turn the noise of its runs into a coupling.

        ``displacement`` (else ``mass_weighted``) names how the runs were displaced
        (see DISPLACEMENTS): mass_weighted runs have Q = q0; unweighted runs (q0 * e)
        have Q = q0 times the mode's effective sqrt-mass (:meth:`effective_sqrt_mass`);
        normalized runs (a Cartesian step q0 along every mode) have Q = q0 * n_k
        (:meth:`mode_norm_factors`).
        """
        scale = perturbation_scale if perturbation_scale is not None else perturbation_scale_si
        omega_rads = self.frequencies_mev * CONSTANTS["meV2rads"]
        convention = displacement_convention(displacement, mass_weighted)
        if convention == "normalized":
            weights = self.mode_norm_factors()
        elif convention == "unweighted":
            weights = self.effective_sqrt_mass()
        else:
            weights = np.ones(self.n_modes)
        translation = self.translation_modes()
        displacements = [
            scale * w * np.sqrt(2.0 * omega / Cn.hbar) if freq > 0 and not rigid else None
            for freq, omega, w, rigid in zip(self.frequencies_mev, omega_rads, weights, translation)
        ]
        freqs_j = self.frequencies_to_unit("J")
        iprs = self.get_ipr()
        syms = self.symmetries if self.symmetries is not None else ["A1"] * self.n_modes

        return {
            "disp": displacements,
            "freqs": freqs_j,
            "sym": syms,
            "ipr": iprs,
            "eigs": self.eigenvectors,
        }

    def translation_modes(self, min_weight: float = 0.5, max_mev: float = 1.0) -> np.ndarray:
        """Per mode, whether it is a rigid translation of the whole cell (the three acoustic modes at Gamma).

        A translation along a direction is the mass-weighted uniform displacement sqrt(m_j) along it; a mode
        counts as one when more than ``min_weight`` of its (normalized, mass-weighted) eigenvector lies in
        the span of the three and its |frequency| is below ``max_mev`` (numerical noise about zero; the
        lowest real modes of the supercells lie above 10 meV). Without eigenvectors or masses no mode is flagged.
        """
        if self.eigenvectors is None or self.atomic_masses is None or len(self.eigenvectors) == 0:
            return np.zeros(self.n_modes, dtype=bool)
        eigs = np.asarray(self.eigenvectors).reshape(len(self.eigenvectors), -1, 3)
        eigs = eigs / np.linalg.norm(eigs.reshape(len(eigs), -1), axis=1)[:, None, None]
        sqrt_m = np.sqrt(np.asarray(self.atomic_masses, dtype=float))
        unit = sqrt_m / np.linalg.norm(sqrt_m)  # one translation per Cartesian direction, normalized
        weight = np.sum(np.abs(np.einsum("kja,j->ka", eigs, unit)) ** 2, axis=1)
        return (weight > min_weight) & (np.abs(np.asarray(self.frequencies_mev, dtype=float)) < max_mev)

    def effective_sqrt_mass(self) -> np.ndarray:
        """Per-mode sum_j sqrt(m_j) |e_kj|^2 / sum_j |e_kj|^2, in sqrt(amu).

        Displacing the atoms by Q * e_k (no 1/sqrt(m)) moves the mass-weighted
        normal coordinate of mode k by Q times this factor: sqrt(12.011) for
        an all-carbon mode, more where the mode moves heavier atoms.
        """
        if self.atomic_masses is None:
            raise ValueError("Phonon spectrum has no atomic masses; cannot correct non-mass-weighted perturbations")
        weight = np.sum(np.abs(np.asarray(self.eigenvectors)) ** 2, axis=2)  # (n_modes, n_atoms)
        sqrt_m = np.sqrt(np.asarray(self.atomic_masses, dtype=float))
        return (weight @ sqrt_m) / weight.sum(axis=1)

    def mode_norm_factors(self) -> np.ndarray:
        """Per-mode n_k = 1 / |e_k / sqrt(m)|, in sqrt(amu).

        A normalized run displaces the atoms by step * u_k / |u_k| with u_k = e_k / sqrt(m),
        a Cartesian length `step` for every mode; that moves the normal coordinate of mode k by
        step * n_k. sqrt(12.011) for an all-carbon mode, up to sqrt(m) of the heaviest atom.
        """
        if self.atomic_masses is None:
            raise ValueError("Phonon spectrum has no atomic masses; cannot normalise the displacements")
        eigs = np.abs(np.asarray(self.eigenvectors))
        eigs = eigs.reshape(eigs.shape[0], -1, 3)
        sqrt_m = np.sqrt(np.asarray(self.atomic_masses, dtype=float))
        return 1.0 / np.linalg.norm((eigs / sqrt_m[None, :, None]).reshape(eigs.shape[0], -1), axis=1)

    # Localization around the defect. The IPR says how few atoms a mode lives on, not where: a mode
    # concentrated on a shell 5 Angstrom out has a high IPR too. These say how near the defect it lives.
    # Weights are |e_j|^2 per atom, as for the IPR.

    def _structure_key(self) -> tuple:
        """The structure (lattice, positions, species) as a cache key (_DEFECT_CENTRES)."""
        return (
            np.asarray(self.lattice, dtype=float).tobytes(),
            np.asarray(self.atom_frac_coords, dtype=float).tobytes(),
            tuple(self.atom_symbols),
        )

    def defect_centre(self) -> np.ndarray:
        """Fractional coordinates of the defect centre, where its spin sits.

        For a defect with a vacancy (NV, ClV, the divacancy, V_Si) that is the vacancy: the centroid of
        the under-coordinated atoms around it, as find_defect reports it, not an atom substituted next
        to it. Without a vacancy, the single defect find_defect finds. Raises DefectCentreError (a
        ValueError) when there is no defect, or no single one to choose.
        """
        from spinlabs.vasp.structures import find_defect, spectrum_structure

        # find_defect takes 1-20 s (64-576 atoms) and the symmetry analysis asks for the centre several
        # times per file, also on copies (dataclasses.replace) of the same structure: cache per structure.
        key = self._structure_key()
        if key not in _DEFECT_CENTRES:
            defects = find_defect(spectrum_structure(self))
            vacancies = [d for d in defects if d.defect_class in ("vacancy", "divacancy")]
            chosen = vacancies or defects
            if len(chosen) != 1:
                found = ", ".join(sorted(d.defect_class for d in defects)) or "none"
                _DEFECT_CENTRES[key] = DefectCentreError(f"no single defect centre (find_defect found: {found})")
            else:
                _DEFECT_CENTRES[key] = chosen[0]
        defect = _DEFECT_CENTRES[key]
        if isinstance(defect, DefectCentreError):
            raise DefectCentreError(str(defect))
        return np.asarray(defect.frac_coords, dtype=float).copy()

    def vacancy_sites(self) -> tuple[list[str], np.ndarray]:
        """The missing atoms of the defect defect_centre is centred on: their elements and fractional coordinates
        (k, 3). One for a vacancy, two for a divacancy (find_defect's estimate; a site an impurity sits on left
        out), none for a defect without a vacancy. Raises DefectCentreError like defect_centre."""
        self.defect_centre()  # finds and caches the defect, or raises
        defect = _DEFECT_CENTRES.get(self._structure_key())
        sites = getattr(defect, "sites", ())
        species = [str(s) for s in getattr(defect, "site_species", ())]
        return species, np.array([np.asarray(s, dtype=float) for s in sites]).reshape(-1, 3)

    def defect_distances(self) -> np.ndarray:
        """Distance (Angstrom) of every atom from the defect centre (defect_centre), at its nearest image.

        Computed once per spectrum; the defect search is the slow part.
        """
        if getattr(self, "_defect_distances", None) is None:
            offsets = np.asarray(self.atom_frac_coords, dtype=float) - self.defect_centre()
            self._defect_distances = min_image_distances(offsets, self.lattice)
        return self._defect_distances

    def bond_length(self) -> float:
        """The host's bond length (Angstrom): the median of every atom's nearest-neighbour distance."""
        frac = np.asarray(self.atom_frac_coords, dtype=float)
        nearest = np.empty(len(frac))
        for j in range(len(frac)):
            d = min_image_distances(frac - frac[j], self.lattice)
            d[j] = np.inf
            nearest[j] = d.min()
        return float(np.median(nearest))

    def _defect_weights(self) -> np.ndarray:
        """|e_j|^2 per mode and atom, normalised per mode (NaN for an all-zero mode)."""
        w = np.sum(np.abs(np.asarray(self.eigenvectors, dtype=complex)) ** 2, axis=2)
        total = w.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return w / total

    def defect_participation_radius(self, bonds: float = DEFECT_RADIUS_BONDS) -> np.ndarray:
        """Fraction of each mode's weight within ``bonds`` bond lengths of the defect centre.

        A radius rather than a number of neighbour shells: relaxation splits a shell into symmetry
        orbits at slightly different distances, and a radius in bond lengths compares across hosts.
        """
        near = self.defect_distances() <= bonds * self.bond_length()
        return self._defect_weights()[:, near].sum(axis=1)

    @property
    def defect_participation(self) -> np.ndarray:
        """P_2bond: fraction of each mode's weight within two bond lengths of the defect centre."""
        return self.defect_participation_radius()

    @property
    def mean_defect_distance(self) -> np.ndarray:
        """<r> (Angstrom): each mode's weight-averaged distance from the defect centre."""
        return self._defect_weights() @ self.defect_distances()

    def calc_ipr(self) -> np.ndarray:
        """Calculates and caches the Inverse Participation Ratio (IPR) for all phonon modes."""
        from spinlabs.utils import MathUtils

        if self.iprs is None:
            self.iprs = MathUtils.calc_ipr(self.eigenvectors)
        return self.iprs

    def get_ipr(self) -> np.ndarray:
        """Returns the IPR array, computing it if not already present."""
        if self.iprs is None:
            return self.calc_ipr()
        return self.iprs

    def filter_sym_pairs(self, tol_mev: float = 0.01) -> "PhononSpectrum":
        """
        Removes redundant degenerate partner modes from Ex/Ey doublets.

        For every Ey mode, if an Ex mode lies within ``tol_mev`` in
        frequency, the Ey twin is dropped (the doublet is redundant — E is
        doubly degenerate, Ex and Ey span the same 2-D representation). All
        Ex modes are kept. Group-theoretic bookkeeping: for a spectrum with
        N_atoms modes, A1 + A2 + 2*E = 3*N_atoms, so after filtering
        A1 + A2 + E = 2*N_atoms + 1 modes remain. The reduced spectrum
        carries 0-based
        ``original_indices`` pointing into the *full* spectrum, so downstream
        code can map each reduced mode back to its source position.

        Requires symmetry labels: computes them if not already present.
        Validates the returned ``original_indices`` against the 0-based
        convention (see ``check_original_indices``); raises on violation.
        """
        syms = self.symmetries if self.symmetries is not None else self.analyze_c3v_symmetry()
        freqs = self.frequencies_mev
        n = self.n_modes

        ex_idx = np.array([i for i in range(n) if syms[i] == "Ex"], dtype=int)
        ex_freqs = freqs[ex_idx]
        skip_indices = set()
        for i in range(n):
            if syms[i] == "Ey" and np.any(np.abs(ex_freqs - freqs[i]) < tol_mev):
                skip_indices.add(i)

        mask = np.array([i not in skip_indices for i in range(n)])
        # 0-based indices into the ORIGINAL (full) spectrum: when this
        # spectrum is itself already reduced, map through its own indices
        original = self.original_indices
        kept = np.where(mask)[0]
        if original is not None:
            kept = np.asarray(original, dtype=int)[kept]
        reduced = PhononSpectrum(
            frequencies_mev=freqs[mask],
            eigenvectors=self.eigenvectors[mask],
            atom_frac_coords=self.atom_frac_coords,
            atom_symbols=self.atom_symbols,
            atomic_masses=self.atomic_masses,
            lattice=self.lattice,
            symmetries=[s for k, s in enumerate(syms) if mask[k]],
            iprs=self.iprs[mask] if self.iprs is not None else None,
            # 0-based indices into the ORIGINAL (full) spectrum, so downstream
            # code can map each reduced mode back to its source position.
            original_indices=kept,
            n_full=((self.n_full if self.n_full is not None else len(original)) if original is not None else n),
            frame=self.frame,
        )
        n_full = self.n_full if self.n_full is not None else (len(original) if original is not None else n)
        check_original_indices(reduced.original_indices, reduced.n_modes, n_full=n_full)
        return reduced

    SCHEMA = [
        FieldSpec(
            "frequencies_mev",
            "array",
            npz_key="frequencies",
            shape=("n_modes",),
            save_aliases=("frequencies_mev", "freqs"),
        ),
        FieldSpec("frequency_unit", "str", optional=True),
        FieldSpec("eigenvectors", "array", shape=("n_modes", "n_atoms", 3), save_aliases=("eigs",)),
        FieldSpec("atom_frac_coords", "array", shape=("n_atoms", 3)),
        FieldSpec("atom_symbols", "list_str"),
        FieldSpec("atomic_masses", "array", shape=("n_atoms",), save_aliases=("masses",)),
        FieldSpec("lattice", "array", shape=(3, 3)),
        FieldSpec("symmetries", "list_str", optional=True),
        FieldSpec("iprs", "array", shape=("n_modes",), optional=True),
        FieldSpec("e_pair_complete", "list_bool", optional=True),
        FieldSpec("pair_ids", "array", shape=("n_modes",), optional=True),
        FieldSpec("deg_groups", "array", optional=True),
        FieldSpec("original_indices", "array", shape=("n_modes",), optional=True, save_aliases=("idx",)),
        FieldSpec("n_full", "int", optional=True),
        FieldSpec("aligned", "bool", optional=True),
        FieldSpec("frame", "array", shape=(3, 3), optional=True),
    ]

    def save(self, out_path: Union[str, Path]) -> str:
        """Saves spectrum to .npz file with explicit frequency unit tag."""
        return save_npz(self, out_path, self.SCHEMA)

    @classmethod
    def load(cls, in_path: Union[str, Path]) -> PhononSpectrum:
        """Loads spectrum from .npz file, converting frequencies using explicit unit tags."""
        data = np.load(str(in_path), allow_pickle=True)

        def _pre(d: Any, kw: Dict[str, Any]) -> Dict[str, Any]:
            unit = str(d["frequency_unit"]) if "frequency_unit" in d else "meV"
            freqs_raw = d["frequencies"] if "frequencies" in d else d["frequencies_mev"]
            kw["frequencies_mev"] = convert_energy(freqs_raw, unit, "meV")
            kw["frequency_unit"] = "meV"
            if kw.get("symmetries") is not None:
                kw["symmetries"] = list(kw["symmetries"])
            return kw

        warn_unknown_keys(data.files, cls.SCHEMA)
        return load_npz(cls, in_path, cls.SCHEMA, pre_decode=_pre)


@dataclass
class PerturbationEntry:
    """Represents a single 1D or 2D perturbed calculation."""

    order: int  # 1 for 1D (dD/dq), 2 for 2D (d2D/dq_i dq_j)
    mode_indices: tuple[int, ...]
    amplitude: Union[float, tuple[float, float]]
    zfs_tensor: ZFSTensor
    energy: Optional[float] = None


def _decode_2d_array(value: Any, data: Any) -> Optional[np.ndarray]:
    """2-d coupling arrays: empty or malformed arrays come back as None."""
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.ndim == 0:
        return None
    return arr if arr.ndim >= 2 and arr.size > 0 else None


def _decode_calc_method(value: str, data: Any) -> Optional[str]:
    """The canonical method name (legacy all_bands / defect_band_approx read as AO / UO); legacy files
    may store the string "None" or "" for an absent method."""
    return normalize_calc_method(value)


def _encode_first_order(d: dict) -> dict:
    """PerturbationEntry -> plain dict; amplitude Å*sqrt(amu) -> SI when unconverted."""
    if not d:
        return None
    saved = {}
    for idx, entry in d.items():
        if isinstance(entry, PerturbationEntry):
            amp = entry.amplitude
            if isinstance(amp, (int, float)) and abs(amp) > 1e-4:  # negative for the -Q runs of central differences
                amp = amp * CONSTANTS["ang_amu2SI"]
            saved[idx] = {"tensor": entry.zfs_tensor.matrix, "unit": entry.zfs_tensor.unit, "pert": amp}
        elif isinstance(entry, dict):
            saved[idx] = entry
        else:
            raise SchemaError(f"first_order[{idx}]: unsupported entry type {type(entry).__name__}")
    return saved


def _encode_second_order(d: dict) -> dict:
    """2D entries: tuple keys -> "i_j" strings; amplitude conversion as in 1D."""
    if not d:
        return None
    saved = {}
    for idx, entry in d.items():
        key = f"{idx[0]}_{idx[1]}" if isinstance(idx, tuple) else str(idx)
        if isinstance(entry, PerturbationEntry):
            amp = entry.amplitude
            if isinstance(amp, (tuple, list)):
                amp = tuple(
                    a * CONSTANTS["ang_amu2SI"] if (isinstance(a, (int, float)) and a > 1e-4) else a for a in amp
                )
            elif isinstance(amp, (int, float)) and amp > 1e-4:
                amp = (amp * CONSTANTS["ang_amu2SI"], amp * CONSTANTS["ang_amu2SI"])
            saved[key] = {"tensor": entry.zfs_tensor.matrix, "unit": entry.zfs_tensor.unit, "pert": amp}
        elif isinstance(entry, dict):
            saved[key] = entry
        else:
            raise SchemaError(f"second_order[{key}]: unsupported entry type {type(entry).__name__}")
    return saved


def _decode_order_dict(value: Any, data: Any) -> dict:
    """Parse "i_j" string keys back into integer tuples."""
    if isinstance(value, np.ndarray):
        value = value[()]
    if not isinstance(value, dict):
        raise SchemaError(f"expected dict of perturbation entries, got {type(value).__name__}")
    out = {}
    for k, v in value.items():
        parsed = tuple(int(x) for x in k.split("_")) if isinstance(k, str) and "_" in k else k
        out[parsed] = v
    return out


# Scaling applied to UO (unpaired orbitals, ZFS_UO) tensors to correct the
# defect-band approximation: D_zz(FD) / D_zz(UO) of the defect's ground state, the
# full-decontamination tensor (ZFS_full) over the UO one (fd_spin_correction_scale;
# spinlabs.zfs_calc.uo_spin_correction finds the runs). The parser applies it at
# intake, records it (spin_correction_factor, spin_correction_source) and stores
# spin_correction_applied=True; legacy npz files (unscaled, flag=False) are scaled
# by RawZFSData.load once on load.
# Defaults for defects without a full-decontamination ground state, by spin S
# (NUPDOWN / 2): only S = 1, the NV ratio. Other spins have no confirmed default.
SPIN_CORRECTION_SCALES = {1.0: 3 / 2}
# Factor for data without a recorded spin: everything packaged before the spin was
# read from NUPDOWN is S = 1 (NV, ClV, the divacancy).
SPIN_CORRECTION_SCALE = SPIN_CORRECTION_SCALES[1.0]
# What spin_correction_source says for a factor that is one of these defaults
DEFAULT_CORRECTION_SOURCE = "default"
# The S = 3/2 default (2/3) that earlier packages were scaled with; never applied now
RETIRED_SPIN_CORRECTION_SCALES = {1.5: 2 / 3}


def spin_correction_scale(spin: Optional[float]) -> float:
    """Default defect-band-approx correction factor for spin S: 3/2 for S = 1.

    ``None`` (no spin recorded) gives the S = 1 factor. Any other spin raises: its factor
    has to come from the defect's full-decontamination ground state (fd_spin_correction_scale).
    """
    if spin is None:
        return SPIN_CORRECTION_SCALE
    for known, scale in SPIN_CORRECTION_SCALES.items():
        if np.isclose(float(spin), known):
            return scale
    raise ValueError(
        f"no default defect-band spin correction for S = {float(spin):g} "
        f"(defaults: {', '.join(f'S = {k:g}' for k in SPIN_CORRECTION_SCALES)}): the factor "
        "D_zz(FD) / D_zz(UO) needs the defect's full-decontamination ground state, <defect>/ZFS_full/ms_*"
    )


def fd_spin_correction_scale(fd: ZFSTensor, uo: ZFSTensor) -> float:
    """The defect-band-approx correction factor D_zz(FD) / D_zz(UO) of a defect's ground state.

    ``fd`` the full-decontamination tensor, ``uo`` the UO tensor as VASP reports it (uncorrected);
    D_zz the principal value of largest magnitude of each. Raises if the two have opposite signs
    or the UO one is zero.
    """
    fd_zz = fd.to_unit("MHz").principal_components()[2]
    uo_zz = uo.to_unit("MHz").principal_components()[2]
    if np.isclose(uo_zz, 0.0) or fd_zz / uo_zz <= 0:
        raise ValueError(f"no spin correction from D_zz(FD) = {fd_zz:g} MHz and D_zz(UO) = {uo_zz:g} MHz")
    return float(fd_zz / uo_zz)


def _recorded_correction(fields: dict, scaled_before: bool) -> tuple[Optional[float], Optional[str]]:
    """(factor, source) of one package's UO correction: the recorded one, else the default it got or gets.

    A package scaled before the factor was recorded (``scaled_before``) got the default of its spin then,
    the retired S = 3/2 one included; an unscaled one gets today's default (spin_correction_scale).
    """
    factor, source = fields.get("spin_correction_factor"), fields.get("spin_correction_source")
    if factor is not None:
        return float(factor), source
    spin = fields.get("spin")
    if scaled_before and spin is not None:
        for known, scale in RETIRED_SPIN_CORRECTION_SCALES.items():
            if np.isclose(float(spin), known):
                LOGGER.warning(
                    f"UO data of S = {float(spin):g} scaled by the retired default x{scale:.4g}: repackage it "
                    "with the defect's full-decontamination ground state (ZFS_full) for D_zz(FD) / D_zz(UO)"
                )
                return scale, f"retired S = {float(spin):g} default"
    return spin_correction_scale(spin), DEFAULT_CORRECTION_SOURCE


def apply_spin_correction(tensor: ZFSTensor, scale: float = SPIN_CORRECTION_SCALE) -> ZFSTensor:
    """A defect-band-approx ZFS tensor scaled by ``scale`` (see :func:`spin_correction_scale`)."""
    return ZFSTensor(matrix=tensor.matrix * scale, unit=tensor.unit)


def _group_by_sublevel(paths: Sequence[Path]) -> dict[Optional[str], list[Path]]:
    """Package files grouped by their spin_sublevel key (None for files without one)."""
    groups: dict[Optional[str], list[Path]] = {}
    for path in paths:
        with np.load(str(path), allow_pickle=True) as data:
            name = str(data["spin_sublevel"]) if "spin_sublevel" in data.files else None
        groups.setdefault(name, []).append(path)
    return groups


# --------------------------------------------------------------------------- #
# full spin decontamination (Biktagirov): the alternative to the defect-band spin correction
# --------------------------------------------------------------------------- #
def vasp_dmatrix_scale(spin: float) -> float:
    """What VASP's LDMATRIX divides the pair sum d_v by for a run whose FERWE/FERDO give spin ``spin``.

    S(2S-1) for S >= 1 (the usual D = d_v / (S(2S-1))); below S = 1 VASP reports d_v unscaled
    ("DMATRIX_CALC: WARNING: S= ... < 1/2, reporting D-matrix without 1/S/(2S-1) scaling").
    """
    return float(spin * (2 * spin - 1)) if spin >= 1 else 1.0


def decontaminate_tensors(high_spin: np.ndarray, flipped: Sequence[np.ndarray], spin: float) -> np.ndarray:
    """Spin-decontaminated D from the m_s = S and m_s = S - 1 sublevels, as VASP reports them.

    Biktagirov et al.: D^SS = d / (S(S - 1/2)) for one determinant, and the decontaminated

        D~ = (d(m_s = S) - mean d(m_s = S - 1)) / (2S - 1).

    VASP's pair sum is d_v = 2 d (its D = d_v / (S(2S - 1)) is the same D^SS), and it reports
    D_v = d_v / vasp_dmatrix_scale(S') with S' from the run's own FERWE/FERDO magnetization: S for
    the m_s = S run, S - 1 for the spin flips (unscaled for S - 1 < 1). So

        d(m_s) = vasp_dmatrix_scale(m_s) * D_v(m_s) / 2,

    which for S = 1 and S = 3/2 gives D~ = (S(S - 1/2) D_v(S) - mean D_v(S - 1) / 2) / (2S - 1).
    ``flipped`` are the m_s = S - 1 tensors, one per flipped unpaired band (2S of them).
    """
    spin = float(spin)
    if spin < 1:
        raise ValueError(f"spin decontamination needs S >= 1 (a zero-field splitting), got S = {spin:g}")
    if not len(flipped):
        raise ValueError("no m_s = S - 1 tensors to decontaminate with")
    d_high = vasp_dmatrix_scale(spin) * np.asarray(high_spin, dtype=float) / 2
    d_low = vasp_dmatrix_scale(spin - 1) * np.mean([np.asarray(t, dtype=float) for t in flipped], axis=0) / 2
    return (d_high - d_low) / (2 * spin - 1)


def _scale_correction_fields(fields: dict, scale: float = SPIN_CORRECTION_SCALE) -> dict:
    """Returns a copy of RawZFSData constructor kwargs with approx tensors scaled by ``scale``.

    Shared by RawZFSData.load (per-file, before merging) and _apply_spin_correction,
    so both paths scale identically. NOTE: PerturbationEntry objects inside the
    kwargs are mutated in place — pass copies if the caller must keep originals.
    """
    out = dict(fields)
    gs = out.get("ground_state_zfs")
    if gs is not None:
        out["ground_state_zfs"] = apply_spin_correction(gs, scale)
    for name in ("first_order", "second_order", "first_order_minus"):
        if name not in out:
            continue
        entries = dict(out.get(name) or {})
        for key, entry in entries.items():
            if isinstance(entry, PerturbationEntry):
                entry.zfs_tensor = apply_spin_correction(entry.zfs_tensor, scale)
            elif isinstance(entry, dict) and entry.get("tensor") is not None:
                entry["tensor"] = np.asarray(entry["tensor"], dtype=float) * scale
        out[name] = entries
    return out


def normalize_calc_method(m: Optional[str]) -> Optional[str]:
    """The canonical calc_method (AO, UO, full_decont) of any of its names, legacy ones included
    (all_bands -> AO, defect_band_approx -> UO, ...; spinlabs.methods)."""
    from spinlabs.methods import normalize_calc_method as normalize

    return normalize(m)


def _merge_vasp_settings(a: Optional[dict], b: Optional[dict]) -> Optional[dict]:
    """Settings of combined data: the trees of both, one ground state, all problems."""
    if not a or not b:
        return a or b
    return {
        "ground_state": a.get("ground_state") or b.get("ground_state"),
        "trees": {**a.get("trees", {}), **b.get("trees", {})},
        "problems": list(a.get("problems", [])) + [p for p in b.get("problems", []) if p not in a.get("problems", [])],
    }


def _merged_spin(spins: list, paths: list) -> Optional[float]:
    """The one spin of files loaded together (None if none records it); raises if they differ."""
    known = {float(s) for s in spins if s is not None}
    if len(known) > 1:
        raise ValueError(f"Cannot load files with different spins together ({sorted(known)}): {[str(p) for p in paths]}")
    return known.pop() if known else None


@dataclass
class RawZFSData:
    """Container for raw unperturbed and perturbed ZFS simulation data."""

    defect: str
    cell_size: int
    pert_scale: float
    calc_method: Optional[str] = None
    spin_correction_applied: bool = False
    # Defect spin S from NUPDOWN (S = NUPDOWN / 2); sets the default defect-band correction
    # factor (spin_correction_scale). None for data packaged before it was recorded.
    spin: Optional[float] = None
    # The UO factor (D_zz(FD) / D_zz(UO), or a default) and where it came from: the FD ground
    # state's folder or DEFAULT_CORRECTION_SOURCE. None for AO data and older packages.
    spin_correction_factor: Optional[float] = None
    spin_correction_source: Optional[str] = None
    # False for runs displaced by Q * e instead of Q * e / sqrt(m) (before mass
    # weighting was added); the couplings then rescale q, see PhononSpectrum.get_phonon_pert.
    mass_weighted: bool = True
    # One of DISPLACEMENTS; None for data from before the key, read through mass_weighted.
    displacement: Optional[str] = None
    # Whether the runs were displaced along mirror-aligned phonon modes (the trees' phonon file is an
    # aligned one, PhononSpectrum.aligned): the analysis then needs the aligned full spectrum,
    # phonon_data_aligned.npz. False for the classified-only spectrum; None for data from before the key.
    aligned: Optional[bool] = None
    order: Optional[int] = None
    ground_state_zfs: Optional[ZFSTensor] = None
    eigen_rotation: Optional[np.ndarray] = None
    first_order: dict[int, Union[PerturbationEntry, dict[str, Any]]] = field(default_factory=dict)
    second_order: dict[tuple[int, int], Union[PerturbationEntry, dict[str, Any]]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    # VASP settings of the ground state and of each perturbation tree, recorded by
    # ``spinlabs package`` (spinlabs.vasp.settings): {"ground_state", "trees", "problems"}.
    vasp_settings: Optional[dict[str, Any]] = None
    # First-order runs at -pert_scale (``spinlabs package --central``). With them the analysis takes
    # central differences: first order (D(Q) - D(-Q))/2Q, diagonal second order
    # (D(Q) + D(-Q) - 2 D0)/Q^2, in place of the forward pair runs in second_order.
    first_order_minus: dict[int, Union[PerturbationEntry, dict[str, Any]]] = field(default_factory=dict)
    # Full spin decontamination (calc_method full_decont): which spin sublevel's determinant these
    # tensors belong to, e.g. ms_1 or ms_0_127 (spinlabs.decont.sublevel_info). One file per sublevel.
    spin_sublevel: Optional[str] = None
    # Exchange-correlation functional of the runs (spinlabs.methods.normalize_functional): "HSE06" for HSE06 trees
    # (ZFS_<label>_HSE, <label>_HSE bases; spinlabs.vasp.hse), else "PBE"; data from before the key reads as PBE.
    functional: Optional[str] = None

    def __post_init__(self):
        # the canonical method (AO, UO, full_decont), whatever name it was given (legacy all_bands, ...)
        self.calc_method = normalize_calc_method(self.calc_method)
        self.functional = normalize_functional(self.functional)
        if self.first_order_minus and self.second_order:
            raise ValueError(
                "Cannot mix central and forward differences: the data has both -Q first-order runs "
                "(first_order_minus, central) and second-order pair runs (second_order, forward). "
                "Package either the -Q runs (--central) or the second-order trees, not both."
            )

    @property
    def is_hse(self) -> bool:
        """Whether the runs used the HSE06 hybrid functional (functional FUNCTIONAL_HSE)."""
        return self.functional == FUNCTIONAL_HSE

    def check_central(self) -> None:
        """Raise when there are -Q runs but no +Q runs to take central differences with."""
        if self.first_order_minus and not self.first_order:
            raise ValueError("first_order_minus (-Q runs) without first_order (+Q runs): no central difference")

    @property
    def displacement_convention(self) -> str:
        """How the runs were displaced (one of DISPLACEMENTS); legacy data falls back on mass_weighted."""
        return displacement_convention(self.displacement, self.mass_weighted)

    @property
    def is_central(self) -> bool:
        """Whether the data holds -Q first-order runs, so the analysis takes central differences."""
        return len(self.first_order_minus) > 0

    @property
    def has_second_order(self) -> bool:
        """Returns True if second-order data is present: pair runs, or the -Q runs of the central differences."""
        return len(self.second_order) > 0 or self.is_central

    @property
    def has_first_order(self) -> bool:
        """Returns True if first-order perturbation data is present and non-empty."""
        return len(self.first_order) > 0

    @property
    def combined_order(self) -> int:
        """Effective order: 2 if second-order data is present, else order or 1."""
        return 2 if self.has_second_order else (self.order or 1)

    @property
    def order_suffix(self) -> str:
        """Filename suffix showing which orders are present: '1d', '2d', '12d' (both) or 'central' (+-Q runs)."""
        if self.is_central:  # both orders too, but never to overwrite a forward 12d package of the same step
            return "central"
        if self.has_first_order and self.has_second_order:
            return "12d"
        return f"{self.combined_order}d"

    def combine(self, other: RawZFSData) -> RawZFSData:
        """
        Combines two RawZFSData containers (e.g. 1D and 2D datasets).

        Verifies that metadata (defect, cell_size, pert_scale, calc_method) matches.
        Raises ValueError if there is any metadata mismatch.
        """
        if not isinstance(other, RawZFSData):
            raise TypeError(f"Cannot combine RawZFSData with object of type {type(other)}")

        # 1. Verify defect
        d1 = self.defect if self.defect not in (None, "None", "") else None
        d2 = other.defect if other.defect not in (None, "None", "") else None
        if d1 is not None and d2 is not None and d1 != d2:
            raise ValueError(f"Cannot combine RawZFSData: defect mismatch ('{d1}' != '{d2}').")

        # 2. Verify cell_size
        c1 = self.cell_size if self.cell_size not in (None, 0) else None
        c2 = other.cell_size if other.cell_size not in (None, 0) else None
        if c1 is not None and c2 is not None and c1 != c2:
            raise ValueError(f"Cannot combine RawZFSData: cell_size mismatch ({c1} != {c2}).")

        # 3. Verify pert_scale
        p1 = self.pert_scale if self.pert_scale not in (None, 0.0) else None
        p2 = other.pert_scale if other.pert_scale not in (None, 0.0) else None
        if p1 is not None and p2 is not None and not np.isclose(p1, p2, rtol=1e-3, atol=1e-5):
            raise ValueError(f"Cannot combine RawZFSData: pert_scale mismatch ({p1} != {p2}).")

        # 4. Verify calc_method
        m1 = normalize_calc_method(self.calc_method)
        m2 = normalize_calc_method(other.calc_method)
        if m1 is not None and m2 is not None and m1 != m2:
            raise ValueError(f"Cannot combine RawZFSData: calc_method mismatch ('{m1}' != '{m2}').")

        # 5. Verify common metadata dictionary keys
        if self.metadata and other.metadata:
            for k in set(self.metadata.keys()) & set(other.metadata.keys()):
                if k in ("sim_path", "source_file", "source_files", "order", "calc_method"):
                    continue
                v1, v2 = self.metadata[k], other.metadata[k]
                if v1 is not None and v2 is not None and v1 != v2:
                    raise ValueError(f"Cannot combine RawZFSData: metadata mismatch for '{k}' ({v1} != {v2}).")

        # 6. Verify ground state ZFS if both have it
        gs = self.ground_state_zfs
        if gs is None and other.ground_state_zfs is not None:
            gs = other.ground_state_zfs
        elif gs is not None and other.ground_state_zfs is not None:
            gs_self_mhz = gs.to_unit("MHz")
            gs_other_mhz = other.ground_state_zfs.to_unit("MHz")
            if not np.allclose(gs_self_mhz.matrix, gs_other_mhz.matrix, rtol=1e-2, atol=1e-1):
                raise ValueError("Cannot combine RawZFSData: ground_state_zfs tensor mismatch.")

        # 7. Merge perturbation entries
        merged_first = dict(self.first_order)
        merged_first.update(other.first_order)

        merged_second = dict(self.second_order)
        merged_second.update(other.second_order)

        merged_minus = dict(self.first_order_minus)
        merged_minus.update(other.first_order_minus)

        eff_order = 2 if (merged_second or merged_minus) else (self.order or other.order or 1)
        merged_defect = d1 or d2 or "defect"
        merged_cell = c1 or c2 or 0
        merged_scale = p1 or p2 or 0.0
        merged_method = m1 or m2 or self.calc_method or other.calc_method
        if self.spin_sublevel != other.spin_sublevel:
            raise ValueError(
                f"Cannot combine RawZFSData of different spin sublevels ({self.spin_sublevel} != {other.spin_sublevel})."
            )
        merged_rotation = self.eigen_rotation if self.eigen_rotation is not None else other.eigen_rotation
        # Never re-scale a merged dataset: if either part already carries the
        # 3/2 correction, mark the combination as corrected (see _apply_spin_correction).
        merged_correction = self.spin_correction_applied or other.spin_correction_applied
        if self.spin_correction_applied != other.spin_correction_applied:
            raise ValueError(
                "Cannot combine datasets with inconsistent spin-correction flags: "
                "one part is spin-corrected and the other is not. Scaling the "
                "merged tensors would silently mix corrected and uncorrected values. "
                "Correct the raw dataset first (RawZFSData.load with apply_corrections=True)."
            )

        if self.spin is not None and other.spin is not None and not np.isclose(self.spin, other.spin):
            raise ValueError(f"Cannot combine RawZFSData: spin mismatch (S = {self.spin:g} != {other.spin:g}).")
        merged_spin = self.spin if self.spin is not None else other.spin
        factors = (self.spin_correction_factor, other.spin_correction_factor)
        if None not in factors and not np.isclose(*factors):
            raise ValueError(
                f"Cannot combine RawZFSData: spin-correction factor mismatch (x{factors[0]:.4g} != x{factors[1]:.4g})."
            )
        first_known = self if self.spin_correction_factor is not None else other

        if self.displacement_convention != other.displacement_convention:
            raise ValueError(
                f"Cannot combine {self.displacement_convention} and {other.displacement_convention} perturbation "
                "datasets: their perturbation amplitudes differ per mode."
            )
        if bool(self.aligned) != bool(other.aligned):
            raise ValueError(
                "Cannot combine perturbation datasets displaced along aligned and along unaligned phonon modes: "
                "their E modes are different vectors."
            )
        if self.is_hse != other.is_hse:
            raise ValueError("Cannot combine PBE and HSE06 perturbation datasets: their tensors differ.")

        merged_metadata = dict(self.metadata)
        for k, v in other.metadata.items():
            if k == "sim_path":
                p_existing = merged_metadata.get("sim_path")
                if p_existing:
                    if isinstance(p_existing, list):
                        merged_metadata["sim_path"] = p_existing + [v]
                    else:
                        merged_metadata["sim_path"] = [p_existing, v]
                else:
                    merged_metadata["sim_path"] = v
            elif k not in merged_metadata or merged_metadata[k] is None:
                merged_metadata[k] = v

        return RawZFSData(
            defect=merged_defect,
            cell_size=merged_cell,
            pert_scale=merged_scale,
            calc_method=merged_method,
            spin_correction_applied=merged_correction,
            spin=merged_spin,
            spin_correction_factor=first_known.spin_correction_factor,
            spin_correction_source=first_known.spin_correction_source,
            mass_weighted=self.mass_weighted,
            displacement=self.displacement,
            aligned=self.aligned if self.aligned is not None else other.aligned,
            order=eff_order,
            ground_state_zfs=gs,
            eigen_rotation=merged_rotation,
            first_order=merged_first,
            second_order=merged_second,
            metadata=merged_metadata,
            vasp_settings=_merge_vasp_settings(self.vasp_settings, other.vasp_settings),
            first_order_minus=merged_minus,
            spin_sublevel=self.spin_sublevel,
            functional=self.functional or other.functional,
        )

    def __add__(self, other: RawZFSData) -> RawZFSData:
        return self.combine(other)

    def with_minus(self, minus: RawZFSData) -> RawZFSData:
        """This +Q dataset with the first-order runs of ``minus`` (its -Q partner) as first_order_minus.

        ``minus`` is the first-order dataset parsed from the pert_-<p> tree: its step must be the
        negative of this one's, and every other check of combine applies.
        """
        if minus.second_order:
            raise ValueError("the -Q dataset holds second-order runs; only its first-order runs are used")
        if not np.isclose(minus.pert_scale, -self.pert_scale, rtol=1e-3, atol=1e-5) or self.pert_scale <= 0:
            raise ValueError(
                f"central differences need steps +p and -p: got {self.pert_scale:g} and {minus.pert_scale:g}"
            )
        as_minus = replace(minus, pert_scale=self.pert_scale, first_order={}, first_order_minus=dict(minus.first_order))
        return self.combine(as_minus)

    def to_unit(self, target_unit: str) -> RawZFSData:
        """Converts all tensors in the container to the specified unit."""
        new_gs = self.ground_state_zfs.to_unit(target_unit) if self.ground_state_zfs else None

        def converted(entries: dict) -> dict:
            out = {}
            for k, v in entries.items():
                if isinstance(v, PerturbationEntry):
                    out[k] = PerturbationEntry(
                        order=v.order,
                        mode_indices=v.mode_indices,
                        amplitude=v.amplitude,
                        zfs_tensor=v.zfs_tensor.to_unit(target_unit),
                        energy=v.energy,
                    )
                elif isinstance(v, dict) and "tensor" in v:
                    curr_unit = v.get("unit", "J")
                    new_v = dict(v)
                    new_v["tensor"] = convert_energy(v["tensor"], curr_unit, target_unit)
                    new_v["unit"] = target_unit
                    out[k] = new_v
                else:
                    out[k] = v
            return out

        new_first = converted(self.first_order)
        new_second = converted(self.second_order)

        return RawZFSData(
            defect=self.defect,
            cell_size=self.cell_size,
            pert_scale=self.pert_scale,
            calc_method=self.calc_method,
            spin_correction_applied=self.spin_correction_applied,
            spin=self.spin,
            spin_correction_factor=self.spin_correction_factor,
            spin_correction_source=self.spin_correction_source,
            mass_weighted=self.mass_weighted,
            displacement=self.displacement,
            aligned=self.aligned,
            order=self.order,
            ground_state_zfs=new_gs,
            eigen_rotation=self.eigen_rotation.copy() if self.eigen_rotation is not None else None,
            first_order=new_first,
            second_order=new_second,
            metadata=dict(self.metadata),
            vasp_settings=self.vasp_settings,
            first_order_minus=converted(self.first_order_minus),
            spin_sublevel=self.spin_sublevel,
            functional=self.functional,
        )

    def enrich_with_spectrum(self, spectrum: PhononSpectrum) -> None:
        """
        Enriches first_order and second_order entries with mode-dependent SI displacements,
        C3v symmetries, and IPRs from the given phonon spectrum.
        """
        pert_SI = (self.pert_scale or 1.0) * CONSTANTS["ang_amu2SI"]
        phonon_pert = spectrum.get_phonon_pert(pert_SI, displacement=self.displacement_convention)
        disps = phonon_pert.get("disp", [])
        syms = phonon_pert.get("sym", [])
        iprs = phonon_pert.get("ipr", [])

        signed = [(1, e) for e in self.first_order.items()] + [(-1, e) for e in self.first_order_minus.items()]
        for sign, (idx, entry) in signed:
            disp = disps[idx] if idx < len(disps) else None
            if disp is not None:  # None for modes with frequency <= 0 (acoustic)
                disp = sign * disp
            sym = syms[idx] if idx < len(syms) else None
            ipr = iprs[idx] if idx < len(iprs) else None
            if isinstance(entry, PerturbationEntry):
                if disp is not None:
                    entry.amplitude = disp
            elif isinstance(entry, dict):
                if disp is not None:
                    entry["pert"] = disp
                if sym is not None:
                    entry["symmetry"] = sym
                if ipr is not None:
                    entry["ipr"] = ipr

        for (i, j), entry in list(self.second_order.items()):
            disp_i = disps[i] if i < len(disps) else None
            disp_j = disps[j] if j < len(disps) else None
            sym_i = syms[i] if i < len(syms) else None
            sym_j = syms[j] if j < len(syms) else None
            ipr_i = iprs[i] if i < len(iprs) else None
            ipr_j = iprs[j] if j < len(iprs) else None
            pair_disp = (disp_i, disp_j) if (disp_i is not None and disp_j is not None) else None
            if isinstance(entry, PerturbationEntry):
                if pair_disp is not None:
                    entry.amplitude = pair_disp
            elif isinstance(entry, dict):
                if pair_disp is not None:
                    entry["pert"] = pair_disp
                if sym_i is not None and sym_j is not None:
                    entry["symmetry"] = (sym_i, sym_j)
                if ipr_i is not None and ipr_j is not None:
                    entry["ipr"] = (ipr_i, ipr_j)

    def _default_name(self):
        sublevel = f"_{self.spin_sublevel}" if self.spin_sublevel else ""
        functional = "_HSE" if self.is_hse else ""  # the method's HSE06 folders carry the same suffix
        return (f"{self.defect}_{self.cell_size}_raw_zfs_data_{self.calc_method}{functional}{sublevel}_"
                f"{self.order_suffix}.npz")

    SCHEMA = [
        FieldSpec("defect", "str"),
        FieldSpec("cell_size", "int"),
        FieldSpec("pert_scale", "float"),
        FieldSpec("calc_method", "str", optional=True, decode=_decode_calc_method),
        FieldSpec("spin_correction_applied", "bool", optional=True),
        FieldSpec("spin", "float", optional=True),
        FieldSpec("spin_correction_factor", "float", optional=True),
        FieldSpec("spin_correction_source", "str", optional=True),
        FieldSpec("mass_weighted", "bool", optional=True),
        FieldSpec("displacement", "str", optional=True),
        FieldSpec("aligned", "bool", optional=True),
        FieldSpec("order", "int", optional=True),
        FieldSpec("ground_state_zfs", "zfstensor", optional=True, legacy_keys=("zfs_relaxed",)),
        FieldSpec("eigen_rotation", "array", optional=True),
        FieldSpec(
            "first_order",
            "dict",
            optional=True,
            legacy_keys=("zfs_tensors",),
            encode=_encode_first_order,
            decode=_decode_order_dict,
        ),
        FieldSpec(
            "second_order",
            "dict",
            optional=True,
            legacy_keys=("zfs_tensors_2d",),
            encode=_encode_second_order,
            decode=_decode_order_dict,
        ),
        FieldSpec("first_order_minus", "dict", optional=True, encode=_encode_first_order, decode=_decode_order_dict),
        FieldSpec("spin_sublevel", "str", optional=True),
        FieldSpec("functional", "str", optional=True),
        FieldSpec(
            "vasp_settings",
            "str",
            optional=True,
            encode=lambda v: json.dumps(v, sort_keys=True),
            decode=lambda v, _: json.loads(str(v)),
        ),
    ]

    def save(
        self,
        out_path: Optional[Union[str, Path]] = None,
        spectrum: Optional[PhononSpectrum] = None,
    ) -> str:
        """Saves RawZFSData to a .npz file with latest naming conventions and explicit unit metadata."""
        self.check_central()
        if spectrum is not None:
            self.enrich_with_spectrum(spectrum)

        # Effective order derived from which perturbation dicts are present
        eff_order = self.order
        if self.has_first_order and self.has_second_order:
            eff_order = 12  # combined 1d+2d data: unified order marker everywhere
        elif eff_order is None or eff_order == 1:
            if self.second_order:
                eff_order = 2
            elif self.first_order:
                eff_order = 1

        return save_npz(
            self, self._default_name() if out_path is None else out_path, self.SCHEMA, overrides={"order": eff_order}
        )

    @classmethod
    def load(
        cls,
        in_path: Union[str, Path, Sequence[Union[str, Path]]],
        apply_corrections: bool = True,
    ) -> RawZFSData:
        """
        Loads RawZFSData from one or more .npz files.
        Maintains backward compatibility with legacy keys (zfs_tensors, zfs_tensors_2d, zfs_relaxed).
        If apply_corrections is True (default), UO tensors are scaled exactly once on load by
        their recorded factor, else the default of their spin (spin_correction_scale); files
        already carrying the correction are skipped.

        A full-decontamination set loads as one dataset: given its folder (what the registry
        returns for it), or its per-sublevel files, the files are grouped by their spin_sublevel
        key and combined with :meth:`decontaminated`.
        """
        if isinstance(in_path, (list, tuple)):
            paths = [Path(p) for p in in_path]
        else:
            paths = [Path(in_path)]
        paths = [f for p in paths for f in (sorted(p.glob("*.npz")) if p.is_dir() else [p])]
        if not paths:
            raise FileNotFoundError(f"no .npz files in {in_path}")
        by_sublevel = _group_by_sublevel(paths)
        if len(by_sublevel) > 1:
            if None in by_sublevel:
                raise ValueError(f"cannot load spin-sublevel files together with other packages: {in_path}")
            sets = {name: cls.load(files, apply_corrections=apply_corrections) for name, files in by_sublevel.items()}
            return cls.decontaminated(sets).to_unit("J")

        raw_data = [np.load(str(p), allow_pickle=True) for p in paths]
        warn_unknown_keys(raw_data[0].files, cls.SCHEMA)

        # Scale EACH file before merging, based on that file's own method and
        # flag. Scaling the merged object once would mis-handle mixed inputs:
        # a corrected file could be scaled again, an uncorrected one missed.
        def _per_file(npz: np.lib.npyio.NpzFile, strict: bool) -> tuple[dict, bool]:
            fields = _fields_from_npz(npz, cls, cls.SCHEMA, strict=strict)
            uo = spin_corrected(fields.get("calc_method"))
            if fields.get("spin_correction_applied"):
                fields["spin_correction_applied"] = True
                if uo:
                    factor, source = _recorded_correction(fields, scaled_before=True)
                    fields["spin_correction_factor"], fields["spin_correction_source"] = factor, source
                return fields, False
            fields["spin_correction_applied"] = False
            if not apply_corrections or not uo:
                return fields, False
            factor, source = _recorded_correction(fields, scaled_before=False)
            fields["spin_correction_factor"], fields["spin_correction_source"] = factor, source
            scaled = _scale_correction_fields(
                {
                    "ground_state_zfs": fields.get("ground_state_zfs"),
                    "first_order": fields.get("first_order"),
                    "second_order": fields.get("second_order"),
                    "first_order_minus": fields.get("first_order_minus"),
                },
                factor,
            )
            fields.update(scaled)
            fields["spin_correction_applied"] = True
            return fields, True

        scaled_pairs = [_per_file(d, i == 0) for i, d in enumerate(raw_data)]
        scaled_fields = [f for f, _ in scaled_pairs]

        base = scaled_fields[0]
        first_order = dict(base.get("first_order") or {})
        second_order = dict(base.get("second_order") or {})
        first_order_minus = dict(base.get("first_order_minus") or {})

        for fields in scaled_fields[1:]:
            for k, v in (fields.get("first_order") or {}).items():
                first_order.setdefault(k, v)
            for k, v in (fields.get("second_order") or {}).items():
                second_order.setdefault(k, v)
            for k, v in (fields.get("first_order_minus") or {}).items():
                first_order_minus.setdefault(k, v)

        # Files without the keys predate them and were mass-weighted.
        conventions = {
            displacement_convention(f.get("displacement"), f.get("mass_weighted") is not False) for f in scaled_fields
        }
        if len(conventions) > 1:
            raise ValueError(f"Cannot load perturbation files with different displacements together: {conventions}")
        convention = conventions.pop()
        alignments = {bool(f.get("aligned")) for f in scaled_fields}
        if len(alignments) > 1:
            raise ValueError("Cannot load files displaced along aligned and along unaligned phonon modes together")
        aligned = alignments.pop() if any(f.get("aligned") is not None for f in scaled_fields) else None
        sublevels = {f.get("spin_sublevel") for f in scaled_fields}
        if len(sublevels) > 1:
            raise ValueError(f"Cannot load files of different spin sublevels together: {sorted(map(str, sublevels))}")
        factors = {round(float(f["spin_correction_factor"]), 12) for f in scaled_fields
                   if f.get("spin_correction_factor") is not None}
        if len(factors) > 1:
            raise ValueError(f"Cannot load files with different spin-correction factors together: {sorted(factors)}")
        corrected = next((f for f in scaled_fields if f.get("spin_correction_factor") is not None), {})
        functionals = {normalize_functional(f.get("functional")) for f in scaled_fields}
        if len(functionals) > 1:
            raise ValueError("Cannot load PBE and HSE06 perturbation files together")

        order = base.get("order")
        if second_order or first_order_minus:
            order = 2
        elif order is None:
            order = 1 if first_order else None

        obj = cls(
            defect=base["defect"],
            cell_size=base["cell_size"],
            pert_scale=base["pert_scale"],
            calc_method=base.get("calc_method"),
            # all(): if some files are uncorrected (only possible with
            # apply_corrections=False), never report the merge as corrected.
            spin_correction_applied=all(f.get("spin_correction_applied") for f in scaled_fields),
            spin=_merged_spin([f.get("spin") for f in scaled_fields], paths),
            spin_correction_factor=corrected.get("spin_correction_factor"),
            spin_correction_source=corrected.get("spin_correction_source"),
            mass_weighted=convention != "unweighted",
            displacement=convention,
            aligned=aligned,
            order=order,
            ground_state_zfs=base.get("ground_state_zfs"),
            eigen_rotation=base.get("eigen_rotation"),
            first_order=first_order,
            second_order=second_order,
            first_order_minus=first_order_minus,
            spin_sublevel=base.get("spin_sublevel"),
            functional=functionals.pop(),
        )
        for fields in scaled_fields:
            obj.vasp_settings = _merge_vasp_settings(obj.vasp_settings, fields.get("vasp_settings"))
        for p, (fields, scaled_now) in zip(paths, scaled_pairs):
            if apply_corrections and scaled_now:
                LOGGER.info(f"applied spin correction (UO, x{fields['spin_correction_factor']:.4g}, "
                            f"{fields['spin_correction_source']}): {p}")
        return obj.to_unit("J")

    @classmethod
    def decontaminated(cls, sublevels: dict[str, RawZFSData]) -> RawZFSData:
        """One full-decontamination dataset from a set of per-sublevel datasets (spinlabs.decont).

        ``sublevels`` maps sublevel names (ms_1, ms_0_127, ...; spinlabs.decont.sublevel_info) to
        their RawZFSData, e.g. from spinlabs.decont.load_sublevel_set. The m_s = S set is the high-spin
        one; every m_s = S - 1 set is a spin flip. The ground state and every perturbation entry
        present in all of them are combined with ZFSTensor.decontaminated (see decontaminate_tensors).
        The result is calc_method "full_decont" with no spin_sublevel, in MHz, ready for the analysis
        like any other package.
        """
        from spinlabs.decont import sublevel_info

        if not sublevels:
            raise ValueError("no sublevels to decontaminate")
        ms = {name: sublevel_info(name)[0] for name in sublevels}
        spin = max(ms.values())
        highs = [n for n, m in ms.items() if m == spin]
        lows = [n for n, m in ms.items() if np.isclose(m, spin - 1)]
        if len(highs) != 1:
            raise ValueError(f"expected one m_s = {spin:g} sublevel, got {highs}")
        if len(lows) != round(2 * spin):
            raise ValueError(f"expected {round(2 * spin)} m_s = {spin - 1:g} sublevels for S = {spin:g}, got {lows}")
        sets = {n: raw.to_unit("MHz") for n, raw in sublevels.items()}
        high = sets[highs[0]]
        for name, raw in sets.items():
            if bool(raw.aligned) != bool(high.aligned):
                raise ValueError(f"sublevel {name}: aligned {raw.aligned} != {high.aligned}")
            for attr in ("defect", "cell_size", "pert_scale", "displacement_convention", "functional"):
                if getattr(raw, attr) != getattr(high, attr):
                    raise ValueError(f"sublevel {name}: {attr} {getattr(raw, attr)} != {getattr(high, attr)}")
        if high.spin is not None and not np.isclose(high.spin, spin):
            raise ValueError(f"the high-spin set says S = {high.spin:g}, its name m_s = {spin:g}")

        def tensor(entry) -> np.ndarray:
            return entry.zfs_tensor.matrix if isinstance(entry, PerturbationEntry) else np.asarray(entry["tensor"])

        def combine(attr: str) -> dict:
            keys = set(getattr(high, attr))
            for raw in sets.values():
                keys &= set(getattr(raw, attr))
            out = {}
            for key in sorted(keys, key=str):
                hs = getattr(high, attr)[key]
                matrix = decontaminate_tensors(tensor(hs), [tensor(getattr(sets[n], attr)[key]) for n in lows], spin)
                if isinstance(hs, PerturbationEntry):
                    out[key] = PerturbationEntry(order=hs.order, mode_indices=hs.mode_indices, amplitude=hs.amplitude,
                                                 zfs_tensor=ZFSTensor(matrix=matrix, unit="MHz"), energy=hs.energy)
                else:
                    out[key] = {**hs, "tensor": matrix, "unit": "MHz"}
            return out

        if any(raw.ground_state_zfs is None for raw in sets.values()):
            raise ValueError("every sublevel needs its ground-state tensor")
        ground = ZFSTensor.decontaminated(high.ground_state_zfs, [sets[n].ground_state_zfs for n in lows], spin)
        return replace(
            high,
            calc_method="full_decont",
            spin=spin,
            spin_sublevel=None,
            spin_correction_applied=False,
            ground_state_zfs=ground,
            first_order=combine("first_order"),
            second_order=combine("second_order"),
            first_order_minus=combine("first_order_minus"),
            metadata={**high.metadata, "decontaminated_from": sorted(sublevels)},
        )

    def _apply_spin_correction(self) -> None:
        """Scales UO tensors exactly once, by ``self.spin_correction_factor`` (D_zz(FD) / D_zz(UO), set
        by the parser) or, when that is None, the default of ``self.spin`` (spin_correction_scale).

        npz files written before the correction moved into the loader/parser
        store unscaled tensors and carry spin_correction_applied=False; they
        are scaled here. Files written after carry the flag=True and are
        skipped (the parser applies the correction at intake). AO
        data is never scaled.
        """
        if self.spin_correction_applied:
            return
        if not spin_corrected(self.calc_method):
            return
        scaled = _scale_correction_fields(
            {
                "ground_state_zfs": self.ground_state_zfs,
                "first_order": self.first_order,
                "second_order": self.second_order,
                "first_order_minus": self.first_order_minus,
            },
            scale := (self.spin_correction_factor if self.spin_correction_factor is not None
                      else spin_correction_scale(self.spin)),
        )
        if self.spin_correction_factor is None:
            self.spin_correction_factor, self.spin_correction_source = scale, DEFAULT_CORRECTION_SOURCE
        self.ground_state_zfs = scaled["ground_state_zfs"]
        self.first_order = scaled["first_order"]
        self.second_order = scaled["second_order"]
        self.first_order_minus = scaled["first_order_minus"]
        self.spin_correction_applied = True
        LOGGER.info(f"applied spin correction (UO, S = {self.spin}, x{scale:.4g}, {self.spin_correction_source})")


@dataclass
class SpinPhononCouplingData:
    """
    Container for calculated spin-phonon coupling coefficients (V-tensors),
    finite-difference derivatives, and frequencies with explicit unit tracking.
    """

    order: int
    defect: str
    cell_size: int
    pert_scale: float
    calc_method: Optional[str] = None
    frequencies: np.ndarray = field(default_factory=lambda: np.array([]))
    frequency_unit: str = "J"
    V_0_0: np.ndarray = field(default_factory=lambda: np.array([]))
    V_p_m: np.ndarray = field(default_factory=lambda: np.array([]))
    V_0_pm: np.ndarray = field(default_factory=lambda: np.array([]))
    coupling_unit: str = "J"
    ground_state_zfs: Optional[ZFSTensor] = None
    zfs_derivs: Optional[np.ndarray] = None
    derivs_unit: str = "J"
    symmetries: Optional[list[str]] = None
    iprs: Optional[np.ndarray] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Second-order (2D) coupling coefficients, optional — used when the run
    # combines first- and second-order data (1d + 2d perturbation sets).
    V2_0_0: Optional[np.ndarray] = None
    V2_p_m: Optional[np.ndarray] = None
    V2_0_pm: Optional[np.ndarray] = None
    zfs_2nd_derivs: Optional[np.ndarray] = None
    # Defect spin S (RawZFSData.spin, from NUPDOWN): the levels m = S..-S of the rates (TransitionRate).
    # None for data without a recorded spin, which the rates treat as S = 1.
    spin: Optional[float] = None

    @property
    def has_second_order(self) -> bool:
        """Returns True if valid 2nd-order coupling data is present (non-None and non-empty)."""
        if self.V2_0_0 is None:
            return False
        arr = np.asarray(self.V2_0_0)
        return arr.ndim >= 2 and arr.size > 0

    @property
    def combined_order(self) -> int:
        """Effective order for combined runs: 2 when 2d data present, else order."""
        return 2 if self.has_second_order else self.order

    def to_unit(self, target_unit: str) -> SpinPhononCouplingData:
        """
        Returns a new instance with coupling coefficients (V_0_0, V_p_m, V_0_pm, zfs_derivs)
        and ground_state_zfs converted to target_unit.
        """
        if self.coupling_unit == target_unit:
            new_v00 = self.V_0_0.copy()
            new_vpm = self.V_p_m.copy()
            new_v0pm = self.V_0_pm.copy()
        else:
            new_v00 = convert_energy(self.V_0_0, self.coupling_unit, target_unit)
            new_vpm = convert_energy(self.V_p_m, self.coupling_unit, target_unit)
            new_v0pm = convert_energy(self.V_0_pm, self.coupling_unit, target_unit)

        new_derivs = None
        if self.zfs_derivs is not None:
            # Check for numpy 0-d object array holding None
            if not (getattr(self.zfs_derivs, "shape", None) == () and self.zfs_derivs.item() is None):
                new_derivs = convert_energy(self.zfs_derivs, self.derivs_unit, target_unit)

        new_gs = self.ground_state_zfs.to_unit(target_unit) if self.ground_state_zfs else None

        return SpinPhononCouplingData(
            order=self.order,
            defect=self.defect,
            cell_size=self.cell_size,
            pert_scale=self.pert_scale,
            calc_method=self.calc_method,
            frequencies=self.frequencies.copy(),
            frequency_unit=self.frequency_unit,
            V_0_0=new_v00,
            V_p_m=new_vpm,
            V_0_pm=new_v0pm,
            coupling_unit=target_unit,
            ground_state_zfs=new_gs,
            zfs_derivs=new_derivs,
            derivs_unit=target_unit,
            symmetries=list(self.symmetries) if self.symmetries is not None else None,
            iprs=self.iprs.copy() if self.iprs is not None else None,
            metadata=dict(self.metadata),
            V2_0_0=convert_energy(self.V2_0_0, self.coupling_unit, target_unit) if self.V2_0_0 is not None else None,
            V2_p_m=convert_energy(self.V2_p_m, self.coupling_unit, target_unit) if self.V2_p_m is not None else None,
            V2_0_pm=convert_energy(self.V2_0_pm, self.coupling_unit, target_unit) if self.V2_0_pm is not None else None,
            zfs_2nd_derivs=convert_energy(self.zfs_2nd_derivs, self.derivs_unit, target_unit)
            if self.zfs_2nd_derivs is not None
            else None,
            spin=self.spin,
        )

    def frequencies_to_unit(self, target_unit: str) -> SpinPhononCouplingData:
        """Returns a new instance with mode frequencies converted to target_unit."""
        if self.frequency_unit == target_unit:
            new_freqs = self.frequencies.copy()
        else:
            new_freqs = convert_energy(self.frequencies, self.frequency_unit, target_unit)

        return SpinPhononCouplingData(
            order=self.order,
            defect=self.defect,
            cell_size=self.cell_size,
            pert_scale=self.pert_scale,
            calc_method=self.calc_method,
            frequencies=new_freqs,
            frequency_unit=target_unit,
            V_0_0=self.V_0_0.copy(),
            V_p_m=self.V_p_m.copy(),
            V_0_pm=self.V_0_pm.copy(),
            coupling_unit=self.coupling_unit,
            ground_state_zfs=self.ground_state_zfs,
            zfs_derivs=self.zfs_derivs.copy() if self.zfs_derivs is not None else None,
            derivs_unit=self.derivs_unit,
            symmetries=list(self.symmetries) if self.symmetries is not None else None,
            iprs=self.iprs.copy() if self.iprs is not None else None,
            metadata=dict(self.metadata),
            V2_0_0=self.V2_0_0.copy() if self.V2_0_0 is not None else None,
            V2_p_m=self.V2_p_m.copy() if self.V2_p_m is not None else None,
            V2_0_pm=self.V2_0_pm.copy() if self.V2_0_pm is not None else None,
            zfs_2nd_derivs=self.zfs_2nd_derivs.copy() if self.zfs_2nd_derivs is not None else None,
            spin=self.spin,
        )

    SCHEMA = [
        FieldSpec("order", "int", optional=True),
        FieldSpec("defect", "str", optional=True),
        FieldSpec("cell_size", "int", optional=True),
        FieldSpec("pert_scale", "float", optional=True),
        FieldSpec("calc_method", "str", optional=True, decode=_decode_calc_method),
        FieldSpec("frequencies", "array", legacy_keys=("freqs",)),
        FieldSpec("frequency_unit", "str", optional=True),
        FieldSpec("V_0_0", "array"),
        FieldSpec("V_p_m", "array"),
        FieldSpec("V_0_pm", "array"),
        FieldSpec("coupling_unit", "str", optional=True),
        FieldSpec("ground_state_zfs", "zfstensor", optional=True),
        FieldSpec("zfs_derivs", "array", optional=True),
        FieldSpec("derivs_unit", "str", optional=True),
        FieldSpec("symmetries", "list_str", optional=True, legacy_keys=("sym",), save_aliases=("sym",)),
        FieldSpec("iprs", "array", optional=True, legacy_keys=("ipr",), save_aliases=("ipr",)),
        FieldSpec("V2_0_0", "array", optional=True, decode=_decode_2d_array),
        FieldSpec("V2_p_m", "array", optional=True, decode=_decode_2d_array),
        FieldSpec("V2_0_pm", "array", optional=True, decode=_decode_2d_array),
        FieldSpec("zfs_2nd_derivs", "array", optional=True, decode=_decode_2d_array),
        FieldSpec("spin", "float", optional=True),
    ]

    def save(self, out_path: Union[str, Path]) -> str:
        """Saves coupling data to .npz file with explicit unit metadata and legacy keys."""
        gs_d_joule = self.ground_state_zfs.to_unit("J").D if self.ground_state_zfs else 0.0
        return save_npz(
            self,
            out_path,
            self.SCHEMA,
            extras={"zfs": gs_d_joule},  # legacy scalar D in Joules
        )

    @classmethod
    def load(cls, in_path: Union[str, Path]) -> SpinPhononCouplingData:
        """Loads SpinPhononCouplingData from a .npz file, parsing explicit units."""
        data = np.load(str(in_path), allow_pickle=True)
        warn_unknown_keys(data.files, cls.SCHEMA, extra_ignore=("zfs",))

        def _pre(d, kwargs):
            # Legacy frequency unit inference when the tag is absent
            if kwargs.get("frequency_unit") is None:
                freqs = kwargs.get("frequencies")
                freqs_pos = freqs[freqs > 0] if freqs is not None and getattr(freqs, "ndim", 0) else []
                kwargs["frequency_unit"] = "J" if len(freqs_pos) and float(np.mean(freqs_pos)) < 1e-15 else "meV"
            kwargs["coupling_unit"] = kwargs.get("coupling_unit") or "J"
            kwargs["derivs_unit"] = kwargs.get("derivs_unit") or kwargs["coupling_unit"]

            # Legacy 2d files stored their coefficients under the first-order
            # keys with order=2 (no V2_* present). Detect and remap.
            if kwargs.get("V2_0_0") is None and "V2_0_0" not in d and int(d.get("order", 1)) == 2:
                kwargs["V2_0_0"] = kwargs.get("V_0_0")
                kwargs["V2_p_m"] = kwargs.get("V_p_m")
                kwargs["V2_0_pm"] = kwargs.get("V_0_pm")
                kwargs["zfs_2nd_derivs"] = kwargs.get("zfs_2nd_derivs") or kwargs.get("zfs_derivs")

            # Legacy scalar D in Joules -> diagonal ZFSTensor
            if kwargs.get("ground_state_zfs") is None and "zfs" in d:
                d_val_j = float(d["zfs"])
                kwargs["ground_state_zfs"] = ZFSTensor(
                    matrix=np.diag([-d_val_j / 3.0, -d_val_j / 3.0, 2.0 * d_val_j / 3.0]), unit="J"
                )

            # Legacy defaults for base fields
            if kwargs.get("defect") is None:
                kwargs["defect"] = "unknown"
            if kwargs.get("cell_size") is None:
                kwargs["cell_size"] = 0
            if kwargs.get("pert_scale") is None:
                kwargs["pert_scale"] = 0.0
            if kwargs.get("order") is None:
                kwargs["order"] = 1
            return kwargs

        return load_npz(cls, in_path, cls.SCHEMA, pre_decode=_pre)
