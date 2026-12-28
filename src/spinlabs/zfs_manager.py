from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional
import numpy as np

from spinlabs.constants import CONSTANTS
from spinlabs.symmetry import twin_of, _build_groups_from_labels
from spinlabs.methods import spin_corrected
from spinlabs.models import ZFSTensor, PhononSpectrum, PerturbationEntry, RawZFSData, SpinPhononCouplingData, normalize_calc_method
from spinlabs.utils import MathUtils
from spinlabs.zfs_response import (
    SHAPE_FLOOR_MHZ,
    SYMMETRY_TOL,
    ZFSResponseCheck,
    response_point_group,
    verify_zfs_response,
)

from spinlabs.logging_utils import get_logger

LOGGER = get_logger(__name__)

# Healthy second-order entries have alpha ~ 0 (|alpha| < 0.05 for NV_64): the
# curvature is far below the linear response at the perturbation amplitude.
# Over-displaced runs give alpha ~ 1 or more; runs whose change cancels the
# linear response (wrong state or geometry) give alpha ~ -1. Both are excluded.
INCONSISTENT_ALPHA = 0.5
SYMMETRY_LIST_MAX = 20  # run folders listed in a symmetry-mismatch warning (all of them at DEBUG, -v)
# alpha is the remainder relative to the expected change; below this size (Frobenius
# norm, MHz) the expected change is too small for that ratio to mean anything, so
# the entry is not judged.
MIN_EXPECTED_MHZ = 0.05
# Mirror projection of forward second differences (see calculate_second_order_derivatives): a mode
# counts as mirror-odd when its overlap with its best sigma_v (symmetry.mirror_parities) is at most
# minus this. Every E partner reaches |chi| >= 0.866 with one of the three planes, A modes +-1.
MIRROR_MIN_OVERLAP = 0.8
# Central second differences are projected for every mode aligned with its mirror to at least this
# |overlap|, whatever its parity (see _mirror_project_central). For a mode rotated inside its degenerate
# pair the projection also cuts real coupling, by about 1 - |overlap|; the threshold keeps that below 1 %.
MIRROR_MIN_OVERLAP_CENTRAL = 0.99
# Computed off-diagonal pairs (i, j) are projected onto their s_i s_j parity part when both modes are aligned with
# one mirror at least this well (see _mirror_project_pair); the same bound as for central diagonals.
MIRROR_MIN_OVERLAP_PAIR = MIRROR_MIN_OVERLAP_CENTRAL


class ZFSManager:
    """
    Manages Zero-Field Splitting (ZFS) tensor calculations, coordinate transformations,
    finite-difference derivatives (1st and 2nd order), and spin-phonon coupling coefficients (V-tensors).
    Operates directly on the PhononSpectrum dataclass.
    """

    def __init__(
        self,
        spectrum: Optional[PhononSpectrum] = None,
        raw_data: Optional[RawZFSData] = None,
        exclude_inconsistent_pairs: bool = False,
        degenerate_pairs_from_symmetry: bool = False,
        offdiag_from_diagonal: bool = False,
        mirror_projection: bool = False,
    ):
        # spectrum is the primary dataclass
        if spectrum is not None:
            # Always reclassify fresh via the general projection method and
            # cross-check against labels stored in the phonon npz (they are
            # legacy/baked-in and may predate the current classification).
            # When the structure cannot be symmetry-detected (e.g. synthetic
            # test fixtures with all atoms at the origin), fall back to the
            # stored labels rather than failing the whole pipeline.
            from .models import DefectCentreError
            from .symmetry import SymmetryDetectionError, classify_and_pair

            stored_syms = list(spectrum.symmetries) if spectrum.symmetries is not None else None
            try:
                fresh_labels, deg_groups = classify_and_pair(spectrum, force=True)
            except (SymmetryDetectionError, NotImplementedError, DefectCentreError) as exc:
                # NotImplementedError: point group detected but no character
                # table; SymmetryDetectionError: no symmetry found at all;
                # DefectCentreError: no single defect to centre the operations on.
                # All mean "cannot classify this structure" — a genuine bug
                # in the classifier must NOT be caught here. Without stored labels
                # there is nothing to fall back on: the couplings need the labels.
                if stored_syms is None:
                    raise ValueError(
                        f"the phonon modes have no symmetry labels and cannot be classified ({exc}); "
                        "the couplings need them"
                    ) from exc
                LOGGER.warning(f"symmetry classification of the phonon modes failed ({exc}); using the stored labels")
                fresh_labels = stored_syms
                # Stored labels are trusted as-is here, so sym_check cannot be
                # verified (no detectable point group to build characters
                # from) and stays None for this spectrum.
                deg_groups = _build_groups_from_labels(spectrum, stored_syms, 0.01)
            if stored_syms is not None and fresh_labels is not stored_syms:
                mismatched = [i for i, (a, b) in enumerate(zip(stored_syms, fresh_labels)) if a != b]
                if mismatched:
                    LOGGER.warning(
                        f"{len(mismatched)} stored symmetry label(s) differ from a fresh classification "
                        f"(modes {', '.join(str(i + 1) for i in mismatched[:10])}"
                        f"{', ...' if len(mismatched) > 10 else ''}); the fresh labels are used"
                    )
            spectrum.symmetries = fresh_labels
            spectrum.deg_groups = deg_groups
            # An incomplete spectrum (missing degenerate E twins) must be rejected:
            # the ZFS pipeline needs all 3*N_atoms modes. Regenerate the phonon npz
            # from the full calculation instead.
            if spectrum.e_pair_complete is None:
                spectrum.check_e_pair_completeness()
            incomplete = [
                i for i, ok in enumerate(spectrum.e_pair_complete or []) if not ok and fresh_labels[i] in ("Ex", "Ey")
            ]
            if incomplete:
                raise ValueError(
                    f"Phonon spectrum is missing the degenerate partners of "
                    f"{len(incomplete)} E modes (positions {incomplete[:10]}"
                    f"{'...' if len(incomplete) > 10 else ''}). The ZFS pipeline "
                    f"requires a complete phonon file with all 3*N_atoms modes; "
                    f"regenerate it from the full calculation (e.g. phonon_data.npz) "
                    f"rather than the symmetry-adapted subset."
                )
            self.spectrum = spectrum
        else:
            self.spectrum = None
        # Point group for the ZFS symmetry checks (None without a spectrum: not checked).
        self.point_group = response_point_group(spectrum) if spectrum is not None else None

        self.raw_data = raw_data
        # The package or folder the data came from (set by pipeline.coupling_manager): named in the warnings
        self.source: Optional[str] = None
        # Symmetry checks of the current pass: (run folder, check) of each mismatch, and how many were judged
        self._symmetry_mismatches: list[tuple[str, ZFSResponseCheck]] = []
        self._symmetry_judged = 0

        # Defect metadata
        self.defect: Optional[str] = raw_data.defect if raw_data else None
        self.cell_size: Optional[int] = raw_data.cell_size if raw_data else None
        self.pert_scale: Optional[float] = raw_data.pert_scale if raw_data else None
        self.calc_method: Optional[str] = normalize_calc_method(
            raw_data.calc_method or raw_data.metadata.get("calc_method") if raw_data else None
        )
        # How the runs were displaced (spinlabs.models.DISPLACEMENTS); sets each mode's amplitude q.
        self.displacement: str = raw_data.displacement_convention if raw_data else "mass_weighted"
        self.mass_weighted: bool = self.displacement != "unweighted"
        self.exclude_inconsistent_pairs = exclude_inconsistent_pairs
        # Second-order entries failing the linear-response check, as
        # (i, j, alpha, |remainder| in MHz) with 0-based modes; see calculate_second_order_derivatives.
        self.inconsistent_pairs: list[tuple[int, int, float, float]] = []
        # Replace each degenerate Ex-Ey second-order coupling by its symmetry value
        # from the Ex-Ex curvature; see _degenerate_pairs_from_symmetry.
        self.degenerate_pairs_from_symmetry = degenerate_pairs_from_symmetry
        # (Ex, Ey) pairs, 0-based, whose couplings were replaced that way.
        self.symmetry_derived_pairs: list[tuple[int, int]] = []
        # Fill every second-order pair (i, j), i != j, that no run or symmetry rule gave with the
        # geometric mean of the two diagonal couplings; see _offdiag_from_diagonal.
        self.offdiag_from_diagonal = offdiag_from_diagonal
        # Whether that fill gives the A x E pairs their mixed-type root (False: they stay zero; the
        # no_axe pair treatment, which leaves every A x E pair out).
        self.fill_a_x_e = True
        # Whether that fill takes V_00 from the local part of the diagonal: the signed diagonal V_00 minus a
        # background common to all modes (see _fill_background); the sqrt-bg pair treatments.
        self.fill_background = False
        self.fill_background_beta: float | None = None  # the background (J), set by the fill
        self.fill_v00_local: np.ndarray | None = None  # |s_i - beta| per mode (J), set by the fill
        self.n_offdiag_filled = 0  # pairs (i < j) filled that way
        self.n_offdiag_filled_a_x_e = 0  # of which A x E pairs, filled by the mixed-type root
        self.computed_pairs: set[tuple[int, int]] | None = None  # (i, j), i <= j, set by second order
        # Remove the odd-in-Q error of forward diagonal second differences by the mode's mirror
        # symmetry; see calculate_second_order_derivatives. 0-based modes, filled per call:
        self.mirror_projection = mirror_projection
        self.mirror_projected: list[int] = []  # mirror-odd modes whose d2D was projected
        self.mirror_projected_central: list[int] = []  # aligned modes whose central d2D was projected
        self.mirror_inherited: list[tuple[int, int]] = []  # (even partner, odd twin) taking the twin's couplings
        self.mirror_uncorrected: list[int] = []  # forward E diagonals neither projected nor inherited
        self.mirror_projected_pairs: list[tuple[int, int]] = []  # computed pairs (i < j) projected on s_i s_j
        # {mode: (mirror matrix in the cell frame, overlap)}, computed on first use; None until then.
        self._mirror_parity: Optional[dict[int, tuple[np.ndarray, float]]] = None
        # ([the three mirrors in the cell frame], s[mode, k] = <e|sigma_k e> / <e|e>), computed on first use
        self._mirror_overlap: Optional[tuple[list[np.ndarray], np.ndarray]] = None
        if self.displacement != "mass_weighted":
            if spectrum is None:
                raise ValueError(
                    f"{self.displacement} perturbation data needs the phonon spectrum (eigenvectors and masses) "
                    "to get each mode's perturbation amplitude"
                )
            if self.displacement == "unweighted":
                LOGGER.info("displacements: not mass-weighted; q scaled by each mode's effective sqrt(mass)")
            else:
                LOGGER.info("displacements: normalized (same Cartesian step per mode); q scaled by each mode's n_k")

        # Processed ZFS data in defect principal frame
        self.zfs_relaxed: Optional[np.ndarray] = None  # Shape (3, 3) in J
        self.eigen_rotation: Optional[np.ndarray] = None  # Shape (3, 3)
        self.first_order: dict[int, dict[str, Any]] = {}  # 1D perturbations
        # 1D perturbations at -Q: with them first order and the diagonal second order are central differences
        self.first_order_minus: dict[int, dict[str, Any]] = {}
        self.second_order: dict[tuple[int, int], dict[str, Any]] = {}  # 2D perturbations
        self.treated_modes: set[int] = set()

        if raw_data is not None:
            self._ingest_raw_data(raw_data)

    @property
    def zfs_tensors(self) -> dict[int, dict[str, Any]]:
        """Backward-compatible alias for first_order perturbations."""
        return self.first_order

    @zfs_tensors.setter
    def zfs_tensors(self, val: dict[int, dict[str, Any]]):
        self.first_order = val

    @property
    def zfs_tensors_2d(self) -> dict[tuple[int, int], dict[str, Any]]:
        """Backward-compatible alias for second_order perturbations."""
        return self.second_order

    @zfs_tensors_2d.setter
    def zfs_tensors_2d(self, val: dict[tuple[int, int], dict[str, Any]]):
        self.second_order = val

    @property
    def nmodes(self) -> int:
        if self.spectrum is not None:
            return self.spectrum.n_modes
        return 0

    def get_phonon_frequencies(self) -> np.ndarray:
        if self.spectrum is not None:
            return self.spectrum.frequencies_mev
        return np.array([])

    def get_phonon_pert(self, pert_scale_si: float) -> Optional[dict[str, Any]]:
        if self.spectrum is not None:
            return self.spectrum.get_phonon_pert(pert_scale_si, displacement=self.displacement)
        return None

    def _ingest_raw_data(self, raw: RawZFSData):
        """Populates internal arrays and applies principal frame rotation from RawZFSData."""
        # Derivatives, couplings and thresholds here are in J. RawZFSData.load already
        # converts, but data parsed from simulation folders arrives in MHz.
        raw = raw.to_unit("J")
        self.defect = raw.defect
        self.cell_size = raw.cell_size
        self.pert_scale = raw.pert_scale
        # the data's own method (a full-decont set combined on load has it only there), the metadata as fallback
        self.calc_method = normalize_calc_method(raw.calc_method or raw.metadata.get("calc_method")) or "calc"

        if raw.ground_state_zfs is not None:
            D_xx, D_yy, D_zz, R = raw.ground_state_zfs.principal_components()
            self.eigen_rotation = R
            self.zfs_relaxed = np.diag([D_xx, D_yy, D_zz])

        # eigen_rotation columns are the ground-state principal-frame eigenvectors,
        # so rotating into that frame is R.T @ tensor @ R (NOT R @ tensor @ R.T).
        eigen_rot = self.eigen_rotation if self.eigen_rotation is not None else np.eye(3)
        eigen_rot_t = eigen_rot.T

        pert_SI = self.pert_scale * CONSTANTS["ang_amu2SI"]
        phonon_pert = self.get_phonon_pert(pert_SI)
        # Remap raw perturbation indices (full DFT-run indexing) to spectrum positions.
        # The spectrum owns mode identity: original_indices records which DFT modes were kept.
        spectrum = self.spectrum
        # Legacy fallback: if raw indices clearly exceed the spectrum and the spectrum
        # has no recorded original_indices, infer the mapping from perturbation amplitudes
        # vs frequencies. This replaces the old silent index truncation (raw idx >= n_modes
        # were dropped or misaligned) with an explicit, validated remap.
        raw_idx_set = set(raw.first_order.keys()) | {i for i, j in raw.second_order.keys()}
        identity = (
            spectrum is not None
            and spectrum.original_indices is not None
            and np.array_equal(spectrum.original_indices, np.arange(spectrum.n_modes))
        )
        if (
            spectrum is not None
            and raw_idx_set
            and max(raw_idx_set) >= spectrum.n_modes
            and (spectrum.original_indices is None or identity)
        ):
            pert_amps = {}
            for idx, entry in list(raw.first_order.items()) + list((k[0], v) for k, v in raw.second_order.items()):
                pert = entry.get("pert") if isinstance(entry, dict) else None
                if pert is None:
                    continue
                amp = pert[0] if isinstance(pert, (list, tuple, np.ndarray)) else pert
                if amp is not None:
                    pert_amps[idx] = float(amp)
            if pert_amps and spectrum.infer_original_indices(pert_amps):
                pass
        remap_needed = (
            spectrum is not None
            and spectrum.original_indices is not None
            and not np.array_equal(spectrum.original_indices, np.arange(spectrum.n_modes))
        )
        n_phon = spectrum.n_modes if spectrum is not None else None
        dropped = []

        def remap(idx: int) -> Optional[int]:
            """Raw DFT index -> spectrum position; logs and returns None if dropped."""
            if not remap_needed:
                return idx if n_phon is None or idx < n_phon else None
            mapped = spectrum.index_of_original(idx)
            if mapped is None:
                dropped.append(idx)
            return mapped

        def signed(disp: Optional[float], sign: int) -> Optional[float]:
            """The run's displacement at sign * pert_scale; None (a mode with frequency <= 0) stays None."""
            return None if disp is None else sign * disp

        def ingest_first(entries: dict, sign: int) -> dict[int, dict[str, Any]]:
            """First-order runs at sign * pert_scale, rotated into the defect frame, keyed by spectrum position."""
            out = {}
            for idx, entry in entries.items():
                sp = remap(idx)
                if sp is None:
                    continue
                if isinstance(entry, PerturbationEntry):
                    tensor_mhz = entry.zfs_tensor.matrix
                    rotated = eigen_rot_t @ tensor_mhz @ eigen_rot if self.eigen_rotation is not None else tensor_mhz
                    tensor_j = rotated
                    out[sp] = {
                        "tensor": tensor_j,
                        "symmetry": phonon_pert["sym"][sp] if phonon_pert else None,
                        "pert": signed(phonon_pert["disp"][sp], sign) if phonon_pert else None,
                        "ipr": phonon_pert["ipr"][sp] if phonon_pert else None,
                        "original_index": idx,
                    }
                elif isinstance(entry, dict):
                    # Loaded from saved raw_zfs_data .npz: rotate into the defect
                    # eigenframe with R.T @ tensor @ R, exactly as the
                    # PerturbationEntry branch does above, otherwise the derivative
                    # subtraction mixes frames and A1/A1 modes become non-diagonal.
                    enriched = dict(entry)
                    tensor = np.asarray(enriched.get("tensor"), dtype=float)
                    rotated = eigen_rot_t @ tensor @ eigen_rot if self.eigen_rotation is not None else tensor
                    enriched["tensor"] = rotated
                    # When phonon data is available, always update symmetry/pert/ipr
                    # so that mode-dependent SI displacements q_i = q0 * w_i * sqrt(2*omega/hbar)
                    # are used for derivatives instead of a raw pert_scale (w_i by the displacement
                    # convention, see PhononSpectrum.get_phonon_pert).
                    if phonon_pert is not None:
                        if phonon_pert.get("sym") is not None and sp < len(phonon_pert["sym"]):
                            enriched["symmetry"] = phonon_pert["sym"][sp]
                        if phonon_pert.get("disp") is not None and sp < len(phonon_pert["disp"]):
                            enriched["pert"] = signed(phonon_pert["disp"][sp], sign)
                        if phonon_pert.get("ipr") is not None and sp < len(phonon_pert["ipr"]):
                            enriched["ipr"] = phonon_pert["ipr"][sp]
                    enriched["original_index"] = idx
                    out[sp] = enriched
            return out

        raw.check_central()
        if raw.first_order:
            self.first_order = ingest_first(raw.first_order, 1)
        if raw.first_order_minus:
            self.first_order_minus = ingest_first(raw.first_order_minus, -1)
            self.second_order = self._central_diagonal_entries()

        if raw.second_order:
            self.second_order = {}
            for (i, j), entry in raw.second_order.items():
                si, sj = remap(i), remap(j)
                if si is None or sj is None:
                    continue
                if isinstance(entry, PerturbationEntry):
                    tensor_mhz = entry.zfs_tensor.matrix
                    rotated = eigen_rot_t @ tensor_mhz @ eigen_rot if self.eigen_rotation is not None else tensor_mhz
                    tensor_j = rotated
                    self.second_order[(si, sj)] = {
                        "tensor": tensor_j,
                        "symmetry": (phonon_pert["sym"][si], phonon_pert["sym"][sj]) if phonon_pert else None,
                        "pert": (phonon_pert["disp"][si], phonon_pert["disp"][sj]) if phonon_pert else None,
                        "ipr": (phonon_pert["ipr"][si], phonon_pert["ipr"][sj]) if phonon_pert else None,
                        "original_index": (i, j),
                    }
                elif isinstance(entry, dict):
                    # Loaded from saved raw_zfs_data .npz: rotate into the defect
                    # eigenframe with R.T @ tensor @ R, exactly as the
                    # PerturbationEntry branch does above.
                    enriched = dict(entry)
                    tensor = np.asarray(enriched.get("tensor"), dtype=float)
                    rotated = eigen_rot_t @ tensor @ eigen_rot if self.eigen_rotation is not None else tensor
                    enriched["tensor"] = rotated
                    if phonon_pert is not None:
                        if (
                            phonon_pert.get("sym") is not None
                            and si < len(phonon_pert["sym"])
                            and sj < len(phonon_pert["sym"])
                        ):
                            enriched["symmetry"] = (phonon_pert["sym"][si], phonon_pert["sym"][sj])
                        if (
                            phonon_pert.get("disp") is not None
                            and si < len(phonon_pert["disp"])
                            and sj < len(phonon_pert["disp"])
                        ):
                            enriched["pert"] = (phonon_pert["disp"][si], phonon_pert["disp"][sj])
                        if (
                            phonon_pert.get("ipr") is not None
                            and si < len(phonon_pert["ipr"])
                            and sj < len(phonon_pert["ipr"])
                        ):
                            enriched["ipr"] = (phonon_pert["ipr"][si], phonon_pert["ipr"][sj])
                    enriched["original_index"] = (i, j)
                    self.second_order[(si, sj)] = enriched

        if dropped:
            LOGGER.warning(
                f"{self.data_label}: {len(dropped)} raw mode indices have no partner in the phonon spectrum ({n_phon} modes kept) "
                f"and are skipped: {sorted(set(dropped))[:10]}{'...' if len(set(dropped)) > 10 else ''}; "
                "their couplings are inherited through degeneracy groups where available"
            )

        self.treated_modes = self._get_symmetry_factor()

    def _get_symmetry_factor(self) -> set[int]:
        total_modes = self.nmodes
        n_1d = len(self.zfs_tensors)
        n_2d = len(self.zfs_tensors_2d)
        if self.first_order_minus:  # central: the diagonal entries are built from the first-order runs
            treated = self.zfs_tensors.keys()
        else:
            treated = self.zfs_tensors.keys() if (0 < n_1d <= n_2d or n_2d == 0) else self.zfs_tensors_2d.keys()
        mode_set = {x for item in treated for x in (item if isinstance(item, tuple) else (item,))}
        LOGGER.info(
            f"ZFS tensors: {n_1d} first order, {n_2d} second order; {len(mode_set)} of {total_modes} modes treated"
        )
        return mode_set

    def _central_diagonal_entries(self) -> dict[tuple[int, int], dict[str, Any]]:
        """The (i, i) second-order entries of the central differences, one per mode run at +Q and -Q.

        Each holds the +Q tensor and, as ``tensor_minus``, the -Q one; calculate_second_order_derivatives
        takes (D(Q) + D(-Q) - 2 D0)/Q^2 from them. A mode without its -Q run gets no diagonal entry.
        """
        entries = {}
        for i, plus in self.first_order.items():
            minus = self.first_order_minus.get(i)
            if minus is None:
                continue
            entries[(i, i)] = {
                "tensor": plus["tensor"],
                "tensor_minus": minus["tensor"],
                "central": True,
                "pert": (plus.get("pert"), plus.get("pert")),
                "symmetry": (plus.get("symmetry"), plus.get("symmetry")),
                "ipr": (plus.get("ipr"), plus.get("ipr")),
                "original_index": (plus.get("original_index"), plus.get("original_index")),
            }
        missing = sorted(set(self.first_order) - set(self.first_order_minus))
        if missing:
            LOGGER.warning(
                f"{self.data_label}: central differences: {len(missing)} modes have no -Q run, so no diagonal second-order coupling "
                "and a forward first-order derivative: "
                + ", ".join(str(self.first_order[i].get("original_index", i) + 1) for i in missing[:20])
                + (", ..." if len(missing) > 20 else "")
            )
        extra = sorted(set(self.first_order_minus) - set(self.first_order))
        if extra:
            LOGGER.warning(f"{self.data_label}: central differences: {len(extra)} -Q runs without their +Q run are not used")
        return entries

    def calculate_first_order_derivatives(self, ipr_thresh: Optional[float] = None):
        """
        Calculates 1st order finite difference derivatives dD/dq and spin-phonon coupling coefficients.
        """
        n_modes = self.nmodes

        zfs_deriv = np.zeros((n_modes, 3, 3))
        V_0_0 = np.zeros(n_modes)
        V_0_pm = np.zeros(n_modes)
        V_p_m = np.zeros(n_modes)

        # The V formulas are rotationally invariant in the xy-plane, so the
        # Ex/Ey ordering convention of the eigenvectors does not affect them;
        # no per-defect/cell-size switch is needed.

        inherit_coefficients = False
        spectrum = self.spectrum
        if len(self.treated_modes) < n_modes and spectrum is not None:
            inherit_coefficients = True
            LOGGER.debug("Degenerate modes inherit coefficients")

        for i, item in sorted(self.zfs_tensors.items()):
            if i not in self.treated_modes:
                continue

            if ipr_thresh is not None and item.get("ipr", 0) < ipr_thresh:
                continue

            D_i = item["tensor"]
            q = item["pert"]
            if q is None:
                continue
            sym = item.get("symmetry")
            if sym is None:
                continue

            minus = self.first_order_minus.get(i)
            if minus is not None:
                # central: (D(Q) - D(-Q)) / 2Q, free of D0 and of the Q^2 term
                dD = (D_i - minus["tensor"]) / 2
            else:
                dD = D_i - self.zfs_relaxed
            self._check_symmetry(dD, [sym], i, kind="displacement")

            dD_dq = dD / q
            zfs_deriv[i] = dD_dq

            trace_in_plane = dD_dq[0, 0] + dD_dq[1, 1]
            diff_in_plane = dD_dq[0, 0] - dD_dq[1, 1]
            off_diag_in_plane = dD_dq[0, 1]

            if sym == "A1":
                # Appendix A.1 Eq. A.5:
                # Traceless projection: dD_zz - 0.5 * (dD_xx + dD_yy) = 1.5 * d\tilde{D}_zz
                # V_00 = 0.5 * d\tilde{D}_zz = 1/3 * (dD_zz - 0.5 * (dD_xx + dD_yy))
                V_0_0[i] = np.abs(dD_dq[2, 2] - 0.5 * trace_in_plane) / 3.0
            elif sym in ("Ex", "Ey"):
                # Appendix A.1 Eq. A.6 & A.7 (rotationally invariant in xy-plane):
                # V_+- = 0.5 * sqrt((dD_xx - dD_yy)^2 + 4 * dD_xy^2)
                # V_0+- = sqrt(dD_xz^2 + dD_yz^2) / sqrt(2)
                V_p_m[i] = 0.5 * np.sqrt(diff_in_plane**2 + 4.0 * off_diag_in_plane**2)
                V_0_pm[i] = np.sqrt(dD_dq[0, 2] ** 2 + dD_dq[1, 2] ** 2) / np.sqrt(2)

            # Inherit V-coefficients for the degenerate twin via pair_id.
            # The spectrum owns the pairing (strict involution); no frequency guessing.
            # Fill-only: never overwrite a twin's own non-zero coefficients (Ex
            # yields V_pm, Ey yields V_0pm; both are real data on a complete file).
            if inherit_coefficients:
                twin = twin_of(spectrum.deg_groups, i)
                if twin is not None and twin != i:
                    V_0_pm[twin] = np.where(V_0_pm[twin] == 0, V_0_pm[i], V_0_pm[twin])
                    V_p_m[twin] = np.where(V_p_m[twin] == 0, V_p_m[i], V_p_m[twin])

            if LOGGER.isEnabledFor(logging.DEBUG):
                self._debug_derivs(
                    dD_dq / CONSTANTS["MHz2J"],
                    q,
                    sym,
                    i + 1,
                    V_0_0[i] / CONSTANTS["MHz2J"],
                    V_0_pm[i] / CONSTANTS["MHz2J"],
                    V_p_m[i] / CONSTANTS["MHz2J"],
                )

        self._report_symmetry("first-order")
        LOGGER.info(
            f"first-order couplings (nonzero): V_00 {np.sum(V_0_0 > 0)}, V_pm {np.sum(V_p_m > 0)}, "
            f"V_0pm {np.sum(V_0_pm > 0)}"
        )

        return zfs_deriv, V_0_0, V_p_m, V_0_pm

    def calculate_second_order_derivatives(self, zfs_1d_derivs: np.ndarray, ipr_thresh: Optional[float] = None):
        """
        Calculates 2nd order finite difference derivatives d2D/dqi dqj and 2-phonon coupling coefficients.
        """
        n_modes = self.nmodes
        phonon_energies = self.get_phonon_frequencies()

        zfs_2nd_derivs = np.zeros((n_modes, n_modes, 3, 3))
        V_0_0_2nd = np.zeros((n_modes, n_modes))
        V_p_m_2nd = np.zeros((n_modes, n_modes))
        V_0_pm_2nd = np.zeros((n_modes, n_modes))

        no_first_order = []
        self.mirror_projected, self.mirror_inherited, self.mirror_uncorrected = [], [], []
        self.mirror_projected_central = []
        self.mirror_projected_pairs = []
        n_offdiag_computed = 0
        forward_diagonal: set[int] = set()  # modes whose (i, i) came from a forward (pair) run
        diagonal_done: set[int] = set()  # modes whose own (i, i) coupling was computed
        computed_pairs: set[tuple[int, int]] = set()  # (i, j), i <= j, whose coupling came from a run
        # Entries with content outside the exact Gi x Gj rule (MHz of that content), for the summary.
        outside_strict: list[float] = []
        n_judged = 0
        for (i, j), item in sorted(self.zfs_tensors_2d.items()):
            # The curvature subtracts both modes' first-order response; a mode without one
            # (derivative 0) would leave its linear change in d2D as a spurious coupling.
            if i not in self.treated_modes or j not in self.treated_modes:
                if i in self.treated_modes or j in self.treated_modes:
                    no_first_order.append((i, j))
                continue

            if ipr_thresh is not None:
                ipr_i, ipr_j = item["ipr"]
                if ipr_i < ipr_thresh and ipr_j < ipr_thresh:
                    continue

            (q_i, q_j) = item["pert"]
            if q_i is None or q_j is None or q_i == 0 or q_j == 0:
                continue

            dD_qi = zfs_1d_derivs[i]
            dD_qj = zfs_1d_derivs[j]
            sym_i, sym_j = item["symmetry"]
            sym = MathUtils.calc_symmetry(sym_i, sym_j)

            D_qi_qj = item["tensor"]
            if item.get("central"):
                # (D(Q) + D(-Q) - 2 D0) / Q^2 from the +-Q first-order runs: no pair run, nothing to check it against
                d2D_dqidqj = (D_qi_qj + item["tensor_minus"] - 2 * self.zfs_relaxed) / (q_i * q_j)
            else:
                d2D_dqidqj = (D_qi_qj - self.zfs_relaxed) / (q_i * q_j) - dD_qi / q_j - dD_qj / q_i

            # The pair displaces Q_i + Q_j, so its ZFS change is expected to be the
            # single-mode changes dD_i q_i + dD_j q_j plus a small remainder (the
            # cross curvature). An A2 mode cannot change D linearly (C3v), so its
            # single-mode change is pure curvature, which grows as Q^2: along 2Q
            # (the diagonal pair) it is 4x the change at Q, not 2x. A remainder that
            # is a sizeable multiple of the expectation (|alpha| > INCONSISTENT_ALPHA)
            # means the response is strongly nonlinear at this Q, or the run was
            # displaced too far or is stale; the geometry check tells these apart.
            if i in self.treated_modes and j in self.treated_modes and not item.get("central"):
                if i == j and sym_i == "A2":
                    expected = 4.0 * dD_qi * q_i
                else:
                    expected = dD_qi * q_i + dD_qj * q_j
                remainder = (D_qi_qj - self.zfs_relaxed) - expected
                norm = np.sum(expected * expected)
                if norm > (MIN_EXPECTED_MHZ * CONSTANTS["MHz2J"]) ** 2:
                    alpha = float(np.sum(remainder * expected) / norm)
                    if abs(alpha) > INCONSISTENT_ALPHA:
                        self.inconsistent_pairs.append(
                            (i, j, alpha, float(np.linalg.norm(remainder) / CONSTANTS["MHz2J"]))
                        )
                        if self.exclude_inconsistent_pairs:
                            continue

            check = self._check_symmetry(d2D_dqidqj * q_i * q_j, [sym_i, sym_j], (i, j), kind="derivative")
            if check is not None and check.size_mhz >= SHAPE_FLOOR_MHZ:
                n_judged += 1
                if check.strict_forbidden > SYMMETRY_TOL:
                    outside_strict.append(check.strict_forbidden * check.size_mhz)

            if i == j and not item.get("central"):
                forward_diagonal.add(i)
                if self.mirror_projection:
                    d2D_dqidqj = self._mirror_project(i, d2D_dqidqj)
            elif i == j and self.mirror_projection:
                d2D_dqidqj = self._mirror_project_central(i, d2D_dqidqj)
            elif i != j:
                n_offdiag_computed += 1
                if self.mirror_projection:
                    d2D_dqidqj = self._mirror_project_pair(i, j, d2D_dqidqj)

            zfs_2nd_derivs[i, j] = d2D_dqidqj
            zfs_2nd_derivs[j, i] = d2D_dqidqj

            trace_in_plane = d2D_dqidqj[0, 0] + d2D_dqidqj[1, 1]
            diff_in_plane = d2D_dqidqj[0, 0] - d2D_dqidqj[1, 1]
            off_diag_in_plane = d2D_dqidqj[0, 1]

            # d2D_dqidqj is the full second derivative (the forward first-order derivative carries the
            # 1/2 D_ii q_i that the subtraction removes), and H2 = 1/2 sum_ij d2D_ij q_i q_j. Every V2 is
            # therefore the first-order formula times the Taylor 1/2: V_00 / 6, V_0pm / (2 sqrt 2), V_pm 1/4.
            # sym is the pair product, so A1 x A1 and A2 x A2 (both A1) take the first branch.
            if sym == ["A1"]:
                V_0_0_2nd[i, j] = np.abs(d2D_dqidqj[2, 2] - 0.5 * trace_in_plane) / 6.0
            elif {sym_i, sym_j} == {"Ex"}:
                V_0_0_2nd[i, j] = np.abs(d2D_dqidqj[2, 2] - 0.5 * trace_in_plane) / 6.0
                V_0_pm_2nd[i, j] = np.sqrt(d2D_dqidqj[0, 2] ** 2 + d2D_dqidqj[1, 2] ** 2) / (2.0 * np.sqrt(2))
                V_p_m_2nd[i, j] = 0.25 * np.sqrt(diff_in_plane**2 + 4.0 * off_diag_in_plane**2)
            elif {sym_i, sym_j} == {"Ey"}:
                V_0_0_2nd[i, j] = np.abs(d2D_dqidqj[2, 2] - 0.5 * trace_in_plane) / 6.0
                V_0_pm_2nd[i, j] = np.sqrt(d2D_dqidqj[0, 2] ** 2 + d2D_dqidqj[1, 2] ** 2) / (2.0 * np.sqrt(2))
                V_p_m_2nd[i, j] = 0.25 * np.sqrt(diff_in_plane**2 + 4.0 * off_diag_in_plane**2)
            elif {sym_i, sym_j} == {"Ex", "Ey"}:
                # The D_xy part of Ex x Ey is the E partner of the D_xx - D_yy part of Ex x Ex, of equal
                # size, so the same factors apply.
                V_0_pm_2nd[i, j] = np.sqrt(d2D_dqidqj[0, 2] ** 2 + d2D_dqidqj[1, 2] ** 2) / (2.0 * np.sqrt(2))
                V_p_m_2nd[i, j] = 0.25 * np.sqrt(diff_in_plane**2 + 4.0 * off_diag_in_plane**2)
            elif {sym_i, sym_j} & {"A1", "A2"} and {sym_i, sym_j} & {"Ex", "Ey"}:
                # A x E = E: a pure E curvature, shaped like a first-order E derivative, so no V_00.
                V_0_pm_2nd[i, j] = np.sqrt(d2D_dqidqj[0, 2] ** 2 + d2D_dqidqj[1, 2] ** 2) / (2.0 * np.sqrt(2))
                V_p_m_2nd[i, j] = 0.25 * np.sqrt(diff_in_plane**2 + 4.0 * off_diag_in_plane**2)

            if i == j:
                diagonal_done.add(i)
            computed_pairs.add((min(i, j), max(i, j)))

            V_0_0_2nd[j, i] = V_0_0_2nd[i, j]
            V_p_m_2nd[j, i] = V_p_m_2nd[i, j]
            V_0_pm_2nd[j, i] = V_0_pm_2nd[i, j]

            if LOGGER.isEnabledFor(logging.DEBUG):
                self._debug_derivs(
                    d2D_dqidqj / CONSTANTS["MHz2J"],
                    item["pert"],
                    item["symmetry"],
                    (i + 1, j + 1),
                    V_0_0_2nd[i, j] / CONSTANTS["MHz2J"],
                    V_0_pm_2nd[i, j] / CONSTANTS["MHz2J"],
                    V_p_m_2nd[i, j] / CONSTANTS["MHz2J"],
                )

        if self.mirror_projection:
            self._mirror_inherit(forward_diagonal, V_0_0_2nd, V_p_m_2nd, V_0_pm_2nd)
            if n_offdiag_computed:
                left = n_offdiag_computed - len(self.mirror_projected_pairs)
                LOGGER.info(
                    f"mirror projection: {len(self.mirror_projected_pairs)} of {n_offdiag_computed} computed "
                    "off-diagonal pairs projected on their s_i s_j parity part"
                    + (f"; {left} left as they are (a mode not aligned with a mirror shared by both, "
                       f"|overlap| < {MIRROR_MIN_OVERLAP_PAIR})" if left else "")
                )
            central_e = [
                i for i in diagonal_done - forward_diagonal
                if self.spectrum is not None and str(self.spectrum.symmetries[i]) in ("Ex", "Ey")
            ]
            if central_e or self.mirror_projected_central:
                projected_e = set(central_e) & set(self.mirror_projected_central)
                skipped = len(set(central_e) - projected_e)
                n_a = len(self.mirror_projected_central) - len(projected_e)
                LOGGER.info(
                    f"mirror projection: {len(projected_e)} central E diagonals projected (the noise in their "
                    f"mirror-forbidden part removed)" + (f", and {n_a} central A diagonals" if n_a else "")
                    + (f"; {skipped} central E diagonals not aligned with a mirror "
                       f"(|overlap| < {MIRROR_MIN_OVERLAP_CENTRAL}) left as they are" if skipped else "")
                )

        # A degenerate twin without its own diagonal run inherits its partner's diagonal
        # coupling (the spectrum owns the pairing). Fill-only, as for first order: a twin
        # with its own computed (i, i) keeps it, whatever order the entries came in.
        if len(self.treated_modes) < n_modes and len(phonon_energies) == n_modes and self.spectrum is not None:
            for i in sorted(diagonal_done):
                twin = twin_of(self.spectrum.deg_groups, i)
                if twin is not None and twin not in diagonal_done:
                    for V in (V_0_0_2nd, V_0_pm_2nd, V_p_m_2nd):
                        V[twin, twin] = V[i, i]

        if self.degenerate_pairs_from_symmetry:
            self._degenerate_pairs_from_symmetry(zfs_2nd_derivs, V_0_0_2nd, V_p_m_2nd, V_0_pm_2nd)
            computed_pairs.update((min(x, y), max(x, y)) for x, y in self.symmetry_derived_pairs)

        # The pairs whose coupling came from a run (or symmetry): every other off-diagonal entry is either
        # zero or filled from the diagonal, and denoised_couplings refills those from the denoised diagonal.
        self.computed_pairs = computed_pairs
        if self.offdiag_from_diagonal:
            self._offdiag_from_diagonal(computed_pairs, V_0_0_2nd, V_p_m_2nd, V_0_pm_2nd, zfs_2nd_derivs)

        if outside_strict:
            LOGGER.debug(
                f"second-order symmetry: {len(outside_strict)} of {n_judged} entries hold content outside "
                f"Gi x Gj (median {np.median(outside_strict):.2f} MHz, max {np.max(outside_strict):.2f} MHz); "
                "expected O(q D''') finite-difference terms, warned about only beyond those"
            )

        self._report_symmetry("second-order")
        if no_first_order:
            LOGGER.warning(
                f"{self.data_label}: {len(no_first_order)} second-order entries skipped: a mode has no first-order derivative, so "
                "its linear response cannot be removed; run folders "
                + ", ".join(f"{i + 1}_{j + 1}" for i, j in no_first_order[:20])
                + (", ..." if len(no_first_order) > 20 else "")
            )

        if self.inconsistent_pairs:
            if self.exclude_inconsistent_pairs:
                action, hint = "excluded (--exclude-inconsistent-pairs)", ""
            else:
                action = "kept"
                hint = "; check the geometry with compare_displacement.py, --exclude-inconsistent-pairs drops them"
            LOGGER.warning(
                f"{self.data_label}: {len(self.inconsistent_pairs)} of {len(self.zfs_tensors_2d)} second-order "
                f"entries {action}: "
                f"their ZFS change departs from the one expected from the first-order runs by a multiple of it "
                f"(|alpha| > {INCONSISTENT_ALPHA}: strongly nonlinear at this Q, or an over-displaced or stale "
                f"run{hint}); run folders "
                + ", ".join(f"{i + 1}_{j + 1} (alpha={a:.2f})" for i, j, a, _ in self.inconsistent_pairs)
            )

        LOGGER.info(
            f"second-order couplings (nonzero): V_00 {np.sum(V_0_0_2nd > 0)}, V_pm {np.sum(V_p_m_2nd > 0)}, "
            f"V_0pm {np.sum(V_0_pm_2nd > 0)}"
        )

        return zfs_2nd_derivs, V_0_0_2nd, V_p_m_2nd, V_0_pm_2nd

    def _mirror_parities(self) -> dict[int, tuple[np.ndarray, float]]:
        """{mode: (mirror, overlap)} of symmetry.mirror_parities, computed once; {} where it cannot apply.

        Needs a C3v structure: the mirrors come from the spectrum's geometry. Elsewhere the
        projection is skipped with a warning (no mode counts as mirror-odd).
        """
        if self._mirror_parity is None:
            self._mirror_parity = {}
            if self.spectrum is None:
                return self._mirror_parity
            from spinlabs.symmetry import SymmetryDetectionError, detect_point_group_from_spectrum, mirror_parities

            # The structure itself must be C3v (self.point_group may only be implied by the labels).
            try:
                symbol = detect_point_group_from_spectrum(self.spectrum).symbol
            except (SymmetryDetectionError, ValueError) as exc:
                symbol, reason = None, str(exc)
            else:
                reason = f"point group {symbol}"
            if symbol != "3m":
                LOGGER.warning(
                    f"{self.data_label}: mirror projection needs a C3v structure in the phonon spectrum ({reason}); "
                    "the diagonal second differences (forward and central) are left as they are"
                )
                return self._mirror_parity
            try:
                self._mirror_parity = mirror_parities(self.spectrum)
            except (SymmetryDetectionError, NotImplementedError, ValueError) as exc:
                LOGGER.warning(f"{self.data_label}: mirror projection skipped: no mirrors from the structure ({exc})")
        return self._mirror_parity

    def _mirror_project(self, i: int, d2D: np.ndarray) -> np.ndarray:
        """The forward diagonal second derivative of mode i without its odd-in-Q error, if i is mirror-odd.

        The forward difference (D(2Q) - 2 D(Q) + D0) / Q^2 = D'' + Q D''' + ... carries every odd
        power of Q beyond the linear one. For a mode its mirror M maps onto -Q, D(-Q) = M D(Q) M,
        so the even terms (D'') are M-symmetric and the odd ones (D''', ...) M-antisymmetric:
        (d2D + M d2D M) / 2 keeps D'' and drops them exactly. Central differences have no odd
        terms and never come here. Mirror-even modes are returned unchanged: their odd terms are
        M-symmetric too and cannot be told apart (_mirror_inherit gives them the odd twin's value).
        """
        parity = self._mirror_parities().get(i)
        if parity is None or parity[1] > -MIRROR_MIN_OVERLAP:
            return d2D
        rot = self.eigen_rotation if self.eigen_rotation is not None else np.eye(3)
        M = rot.T @ parity[0] @ rot  # the stored tensors are in the D0 principal frame (R.T D R)
        self.mirror_projected.append(i)
        return 0.5 * (d2D + M @ d2D @ M.T)

    def _mirror_project_central(self, i: int, d2D: np.ndarray) -> np.ndarray:
        """The central diagonal second derivative of mode i without the noise in its mirror-forbidden part.

        A mode aligned with a mirror M (|overlap| >= MIRROR_MIN_OVERLAP_CENTRAL) is mapped by it onto +Q
        or -Q, so its true second derivative obeys D'' = M D'' M whatever its parity. The central
        difference (D(Q) + D(-Q) - 2 D0) / Q^2 has no odd terms, so its M-antisymmetric part is the
        SCF noise of the runs alone (for E modes, one of the two components of Delta1 and of Delta2,
        which the magnitudes |p|, |w| would otherwise add in quadrature); (d2D + M d2D M) / 2 drops it.
        Modes rotated inside their degenerate pair (phonon files that are not mirror-aligned) are left
        as they are: there the projection would also cut real coupling.
        """
        parity = self._mirror_parities().get(i)
        if parity is None or abs(parity[1]) < MIRROR_MIN_OVERLAP_CENTRAL:
            return d2D
        rot = self.eigen_rotation if self.eigen_rotation is not None else np.eye(3)
        M = rot.T @ parity[0] @ rot
        self.mirror_projected_central.append(i)
        return 0.5 * (d2D + M @ d2D @ M.T)

    def _mirror_overlap_table(self) -> Optional[tuple[list[np.ndarray], np.ndarray]]:
        """([the three C3v mirrors in the cell frame], s) with s[mode, k] = <e|sigma_k e> / <e|e>, computed once.

        None where the projection cannot apply (no C3v structure: _mirror_parities is empty and has warned).
        """
        if self._mirror_overlap is None:
            if not self._mirror_parities():
                return None
            from spinlabs.symmetry import defect_frame_operations, mirror_overlaps

            ops = defect_frame_operations(self.spectrum)
            mirrors = [np.asarray(R, dtype=float) for R in ops if np.linalg.det(R) < 0]
            s, _ = mirror_overlaps(self.spectrum)
            self._mirror_overlap = (mirrors, np.asarray(s, dtype=float))
        return self._mirror_overlap

    def _mirror_project_pair(self, i: int, j: int, d2D: np.ndarray) -> np.ndarray:
        """A computed off-diagonal second derivative d2D/dq_i dq_j on its symmetry-allowed parity part.

        A mirror M that maps mode i onto s_i Q_i and mode j onto s_j Q_j (s = +-1) maps the cross derivative
        onto s_i s_j times itself: M D_ij M^T = s_i s_j D_ij. (d2D + s_i s_j M d2D M^T) / 2 keeps that part and
        drops the rest, the SCF noise in the forbidden part and, for forward pair runs (D(Q_i + Q_j) less the
        single-mode changes), the odd-in-Q terms q_i D_iij (parity s_j) and q_j D_ijj (parity s_i) wherever
        their parity differs from s_i s_j: both for an odd x odd pair, the odd mode's partner term for an odd x
        even pair, none for even x even. The mirror is the one of the three both modes are best aligned with;
        the pair is left as it is unless both |overlap| >= MIRROR_MIN_OVERLAP_PAIR (a mode rotated inside its
        degenerate pair has no parity, and projecting it would also cut real coupling).
        """
        table = self._mirror_overlap_table()
        if table is None:
            return d2D
        mirrors, s = table
        both = np.minimum(np.abs(s[i]), np.abs(s[j]))
        if not np.isfinite(both).any():  # a zero eigenvector has no overlaps (NaN): no parity to project by
            return d2D
        k = int(np.nanargmax(both))
        if both[k] < MIRROR_MIN_OVERLAP_PAIR:
            return d2D
        parity = float(np.sign(s[i, k]) * np.sign(s[j, k]))
        rot = self.eigen_rotation if self.eigen_rotation is not None else np.eye(3)
        M = rot.T @ mirrors[k] @ rot  # the stored tensors are in the D0 principal frame (R.T D R)
        self.mirror_projected_pairs.append((min(i, j), max(i, j)))
        return 0.5 * (d2D + parity * (M @ d2D @ M.T))

    def _mirror_inherit(
        self, forward_diagonal: set[int], V_0_0_2nd: np.ndarray, V_p_m_2nd: np.ndarray, V_0_pm_2nd: np.ndarray
    ) -> None:
        """Give each forward mirror-even E partner the diagonal couplings of its projected odd twin.

        Within an E pair the diagonal second-order response has one A1 and one E constant, so both
        partners have the same V_00, V_+- and V_0+- (as the fill-only twin inheritance assumes); the
        odd twin's are free of the forward error, the even partner's are not. E diagonals with no
        projected twin are listed in mirror_uncorrected. Only the V-coefficients are replaced.
        """
        projected = set(self.mirror_projected)
        labels = list(self.spectrum.symmetries) if self.spectrum is not None and self.spectrum.symmetries else []
        for i in sorted(forward_diagonal - projected):
            twin = twin_of(self.spectrum.deg_groups, i) if self.spectrum is not None else None
            if twin is not None and twin in projected:
                for V in (V_0_0_2nd, V_p_m_2nd, V_0_pm_2nd):
                    V[i, i] = V[twin, twin]
                self.mirror_inherited.append((i, twin))
            elif i < len(labels) and str(labels[i]) in ("Ex", "Ey"):
                self.mirror_uncorrected.append(i)
        if not forward_diagonal:
            return
        overlaps = [abs(self._mirror_parities()[i][1]) for i in self.mirror_projected]
        LOGGER.info(
            f"mirror projection: {len(self.mirror_projected)} mirror-odd forward diagonals projected"
            + (f" (overlap with their mirror {min(overlaps):.3f} to {max(overlaps):.3f})" if overlaps else "")
            + f", {len(self.mirror_inherited)} mirror-even E partners took their odd twin's couplings"
        )
        if self.mirror_uncorrected:
            LOGGER.warning(
                f"{self.data_label}: mirror projection: {len(self.mirror_uncorrected)} forward E diagonals keep their odd-in-Q error "
                "(mirror-even, and their odd twin has no forward diagonal run); modes "
                + ", ".join(str(i + 1) for i in self.mirror_uncorrected[:20])
                + (", ..." if len(self.mirror_uncorrected) > 20 else "")
            )

    def _degenerate_pairs_from_symmetry(
        self, zfs_2nd_derivs: np.ndarray, V_0_0_2nd: np.ndarray, V_p_m_2nd: np.ndarray, V_0_pm_2nd: np.ndarray
    ) -> None:
        """Replace the coupling of each degenerate Ex-Ey pair by its C3v value from the Ex-Ex curvature.

        Within one E pair the quadratic terms Qx^2, Qy^2, QxQy span A1 + E, so the
        second-order response has one constant per irrep of D (A1, and the two E
        parts), all of them present in d2D/dQx^2. For any orientation of the pair
        in its degenerate subspace this gives |w_xy| = |w_xx| and |p_xy| = |p_xx|,
        with w = (D_xx - D_yy) + 2i D_xy and p = D_xz + i D_yz, while the A1 part of
        d2D/dQxdQy vanishes. The Ex-Ey V-coefficients therefore follow from the
        Ex-Ex derivative alone, so the Ex-Ey runs are not needed. Only the
        V-coefficients are replaced; zfs_2nd_derivs keeps the computed tensors.
        Pairs without an Ex-Ex derivative (not run, or excluded) keep their values.
        """
        spectrum = self.spectrum
        if spectrum is None or spectrum.deg_groups is None or spectrum.symmetries is None:
            LOGGER.warning(f"{self.data_label}: degenerate Ex-Ey pairs from symmetry need the phonon spectrum; option ignored")
            return

        syms = list(spectrum.symmetries)
        n_pairs = 0
        self.symmetry_derived_pairs = []
        for group in spectrum.deg_groups:
            if len(group) != 2 or {syms[k] for k in group} != {"Ex", "Ey"}:
                continue
            n_pairs += 1
            x, y = group if syms[group[0]] == "Ex" else group[::-1]
            d2D_xx = zfs_2nd_derivs[x, x]
            if not np.any(d2D_xx):
                continue

            diff_in_plane = d2D_xx[0, 0] - d2D_xx[1, 1]
            off_diag_in_plane = d2D_xx[0, 1]
            # The Ex-Ey formulas of calculate_second_order_derivatives, with |w| and |p| of the Ex-Ex derivative.
            V_0_0_2nd[x, y] = V_0_0_2nd[y, x] = 0.0
            V_p_m_2nd[x, y] = V_p_m_2nd[y, x] = 0.25 * np.sqrt(diff_in_plane**2 + 4.0 * off_diag_in_plane**2)
            V_0_pm_2nd[x, y] = V_0_pm_2nd[y, x] = np.sqrt(d2D_xx[0, 2] ** 2 + d2D_xx[1, 2] ** 2) / (
                2.0 * np.sqrt(2)
            )
            self.symmetry_derived_pairs.append((int(x), int(y)))

        n_kept = n_pairs - len(self.symmetry_derived_pairs)
        LOGGER.info(
            f"degenerate Ex-Ey couplings from symmetry: {len(self.symmetry_derived_pairs)} of {n_pairs} pairs"
            + (f" ({n_kept} without an Ex-Ex derivative keep their computed values)" if n_kept else "")
        )

    def _offdiag_from_diagonal(
        self, computed: set[tuple[int, int]], V_0_0_2nd: np.ndarray, V_p_m_2nd: np.ndarray, V_0_pm_2nd: np.ndarray,
        zfs_2nd_derivs: np.ndarray | None = None,
    ) -> None:
        """Approximate each second-order pair (i, j), i != j, that was not computed, from the diagonal.

        With fill_background (the sqrt-bg pair treatments) the V_00 of the diagonal is replaced, wherever the fill
        uses it, by its local part |s_i - beta| (_fill_background): a curvature common to all atoms adds beta to
        every diagonal but nothing off it, so it does not belong in the root.

        From the diagonal couplings (the (i, i) runs, inherited by degenerate twins), and only for
        the types the pair's symmetry allows, by the same rules as the computed pairs in
        calculate_second_order_derivatives. Same-type pairs take the root of the same coupling type,
        V_T(i, j) = sqrt(V_T(i, i) V_T(j, j)): A1 x A1 and A2 x A2 give V_00; Ex x Ex and Ey x Ey give
        V_00, V_0pm and V_pm; Ex x Ey gives V_0pm and V_pm.

        A x E pairs (A1 x E = A2 x E = E) are allowed V_0pm and V_pm, but an A mode has no diagonal
        V_0pm or V_pm, so that root would be zero. They take the mixed-type root instead,
        V_T(a, e) = sqrt(V_00(a, a) V_T(e, e)), and no V_00: how strongly the A mode modulates D,
        with how strongly the E mode flips the spin. Any other pair (A1 x A2) gets nothing.

        Both roots are heuristics: neither follows from symmetry, and pair by pair they scatter by a
        factor of about ten. In NV_64, where every pair is computed, the fill without the A x E pairs
        gives a T1 2.5-4.4x the all-pairs one (100-500 K, sigma 1-7.5 meV); with them 0.74-1.46x. Both
        figures predate the Taylor 1/2 in the second-order V_00 (2026-11-11), which halves the A x E fill.
        Since then, kept on the computed pairs (AO, sigma 3.5 meV, 100-500 K), the fill gives
        1.18-2.08x the computed T1 in NV_64 (0.73-1.34x before) and 1.07-1.46x in DiV_128 (0.64-0.80x).
        Pairs in ``computed`` (run, or derived by symmetry) keep their values.
        """
        n = V_0_0_2nd.shape[0]
        labels = list(self.spectrum.symmetries) if self.spectrum is not None and self.spectrum.symmetries else []
        if len(labels) != n:
            LOGGER.warning(f"{self.data_label}: off-diagonal couplings from the diagonal need the modes' symmetry labels; option ignored")
            return
        v00_local = None
        if self.fill_background:
            if zfs_2nd_derivs is None:
                raise ValueError("fill_background needs the second-derivative tensors")
            v00_local = self._fill_background(zfs_2nd_derivs, V_0_0_2nd)
        self.n_offdiag_filled, self.n_offdiag_filled_a_x_e, n_kept = fill_offdiag_from_diagonal(
            labels, computed, V_0_0_2nd, V_p_m_2nd, V_0_pm_2nd, a_x_e=self.fill_a_x_e, v00_local=v00_local
        )
        LOGGER.info(
            f"off-diagonal couplings from the diagonal, symmetry-allowed types only: {self.n_offdiag_filled} "
            f"pairs filled ({self.n_offdiag_filled_a_x_e} A x E by sqrt(V00_aa V_ee), the rest by sqrt(V_ii V_jj)), "
            f"{n_kept} computed off-diagonal pairs kept"
        )

    def _fill_background(self, zfs_2nd_derivs: np.ndarray, V_0_0_2nd: np.ndarray) -> np.ndarray:
        """The local part |s_i - beta| of each mode's diagonal V_00 (unit of V_0_0_2nd), for the background fill.

        s_i = (d2D_zz - (d2D_xx + d2D_yy) / 2) / 6, the signed diagonal V_00 (calculate_second_order_derivatives);
        a degenerate twin without its own diagonal run takes its partner's (the A1 part is shared). beta = median
        s_i over the delocalized half of the modes: those with the smaller weight f_i = sum |e_ia|^2 on the atoms
        next to the vacancy (coordination below 4 within 1.2 bond lengths); every mode if none are found. A mode
        with a diagonal V_00 but no tensor gets |V_00| - beta signed as beta (never seen: a run always has one).
        Sets fill_background_beta and fill_v00_local.
        """
        n = V_0_0_2nd.shape[0]
        T = np.asarray(zfs_2nd_derivs)[np.arange(n), np.arange(n)]
        have = np.abs(T).sum((1, 2)) > 0
        s = (T[:, 2, 2] - 0.5 * (T[:, 0, 0] + T[:, 1, 1])) / 6.0
        if self.spectrum is not None:
            for i in np.flatnonzero(~have):
                twin = twin_of(self.spectrum.deg_groups, int(i))
                if twin is not None and have[twin]:
                    s[i], have[i] = s[twin], True
        delocalized = have.copy()
        spec = self.spectrum
        if spec is not None and spec.eigenvectors is not None and spec.atom_frac_coords is not None:
            from spinlabs.models import min_image_distances
            frac = np.asarray(spec.atom_frac_coords, dtype=float)
            cut = 1.2 * spec.bond_length()
            coord = np.array([np.count_nonzero(min_image_distances(frac - frac[a], spec.lattice) < cut) - 1
                              for a in range(len(frac))])
            neighbours = np.flatnonzero(coord < 4)
            if len(neighbours) and np.asarray(spec.eigenvectors).shape[0] == n:
                f = (np.asarray(spec.eigenvectors, dtype=float)[:, neighbours] ** 2).sum((1, 2))
                delocalized = have & (f < np.median(f[have]))
        beta = float(np.median(s[delocalized])) if delocalized.any() else 0.0
        diag = np.abs(np.diag(V_0_0_2nd))
        local = np.where(have, np.abs(s - beta), np.abs(diag - abs(beta)))
        self.fill_background_beta, self.fill_v00_local = beta, local
        LOGGER.info(
            f"background fill: beta = {beta / CONSTANTS['MHz2J']:.4g} MHz (median signed diagonal V_00 of "
            f"{int(delocalized.sum())} delocalized modes); diagonal V_00 median {np.median(diag[have]) / CONSTANTS['MHz2J']:.4g} "
            f"MHz, its local part {np.median(local[have]) / CONSTANTS['MHz2J']:.4g} MHz"
        )
        return local

    def process_first_order_perturbations(self, output_filename: Optional[str] = None) -> list[str]:
        if not self.zfs_tensors:
            raise ValueError("First order ZFS data not loaded.")

        pert_SI = self.pert_scale * CONSTANTS["ang_amu2SI"]
        phonon_pert = self.get_phonon_pert(pert_SI)
        zfs_derivs, V_0_0, V_p_m, V_0_pm = self.calculate_first_order_derivatives()

        save_name = (
            f"{output_filename}.npz"
            if output_filename
            else f"derivatives/{self.defect}_{self.cell_size}_zfs_coefficients_"
            f"{self.calc_method}_{self.pert_scale}_.npz"
        )

        save_path = self.save_data(
            save_name,
            zfs=1.5 * self.zfs_relaxed[2, 2],
            zfs_derivs=zfs_derivs,
            V_0_0=V_0_0,
            V_p_m=V_p_m,
            V_0_pm=V_0_pm,
            freqs=phonon_pert["freqs"],
            sym=phonon_pert["sym"],
            ipr=phonon_pert["ipr"],
        )
        return [save_path]

    def process_second_order_perturbations(
        self, first_order: Optional[SpinPhononCouplingData] = None, output_filename: Optional[str] = None
    ) -> list[str]:
        if not self.zfs_tensors_2d:
            raise ValueError("Second order ZFS data not loaded.")

        save_name = (
            f"{output_filename}.npz"
            if output_filename
            else f"derivatives/{self.defect}_{self.cell_size}_zfs2d_coefficients_"
            f"{self.calc_method}_{self.pert_scale}_.npz"
        )

        # Second-order couplings are built on the first-order derivatives, so with
        # 1d tensors loaded this is the combined analysis: one file, V_* + V2_*.
        if self.zfs_tensors:
            return self.process_both_orders(output_filename=save_name[: -len(".npz")])
        if first_order is None or first_order.zfs_derivs is None:
            raise ValueError("First order ZFS data not loaded (need 1d perturbation set or first_order coupling data).")

        if first_order.coupling_unit != "J" or first_order.derivs_unit != "J":
            raise ValueError("first_order coupling data must be in J (coupling_unit and derivs_unit).")
        zfs_1d_derivs = first_order.zfs_derivs
        zfs_2nd_derivs, V2_0_0, V2_p_m, V2_0_pm = self.calculate_second_order_derivatives(zfs_1d_derivs)

        pert_SI = self.pert_scale * CONSTANTS["ang_amu2SI"]
        phonon_pert = self.get_phonon_pert(pert_SI)

        # Keep the first-order couplings from first_order under V_*; the
        # second-order ones go under V2_* so the two never share keys.
        save_path = self.save_data(
            save_name,
            second_order=True,
            zfs=1.5 * self.zfs_relaxed[2, 2],
            zfs_derivs=zfs_1d_derivs,
            V_0_0=first_order.V_0_0,
            V_p_m=first_order.V_p_m,
            V_0_pm=first_order.V_0_pm,
            V2_0_0=V2_0_0,
            V2_p_m=V2_p_m,
            V2_0_pm=V2_0_pm,
            zfs_2nd_derivs=zfs_2nd_derivs,
            freqs=phonon_pert["freqs"],
            sym=phonon_pert["sym"],
            ipr=phonon_pert["ipr"],
        )
        return [save_path]

    def process_both_orders(
        self,
        output_filename: Optional[str] = None,
        ipr_thresh_first: Optional[float] = None,
        ipr_thresh_second: Optional[float] = None,
    ) -> list[str]:
        """
        Calculates first- AND second-order derivatives/couplings in one go and
        saves them together in a single SpinPhononCouplingData .npz with both
        V_* (first order) and V2_* (second order) coefficient keys.

        The later transition-rate and T_1 stages need both orders, so a combined
        run_dir output is the natural container: one file, all couplings.
        """
        if not self.zfs_tensors:
            raise ValueError("First order ZFS data not loaded (need 1d perturbation set).")
        if not self.zfs_tensors_2d:
            raise ValueError("Second order ZFS data not loaded (need 2d perturbation set).")

        pert_SI = self.pert_scale * CONSTANTS["ang_amu2SI"]
        phonon_pert = self.get_phonon_pert(pert_SI)
        if phonon_pert is None:
            raise ValueError(
                "Phonon data (frequencies/symmetry/ipr) is required for combined 1d+2d analysis. "
                "Provide --phonon_file (phonon_data.npz or phonopy.yaml)."
            )

        # 1) First order
        zfs_derivs, V_0_0, V_p_m, V_0_pm = self.calculate_first_order_derivatives(ipr_thresh=ipr_thresh_first)

        # 2) Second order (needs 1d derivs)
        zfs_2nd_derivs, V2_0_0, V2_p_m, V2_0_pm = self.calculate_second_order_derivatives(
            zfs_derivs, ipr_thresh=ipr_thresh_second
        )

        save_name = (
            f"{output_filename}.npz"
            if output_filename
            else f"derivatives/{self.defect}_{self.cell_size}_zfs_coupling_"
            f"{self.calc_method}_{self.pert_scale}_both.npz"
        )
        save_path = self.save_data(
            save_name,
            second_order=True,
            zfs=1.5 * self.zfs_relaxed[2, 2],
            zfs_derivs=zfs_derivs,
            V_0_0=V_0_0,
            V_p_m=V_p_m,
            V_0_pm=V_0_pm,
            V2_0_0=V2_0_0,
            V2_p_m=V2_p_m,
            V2_0_pm=V2_0_pm,
            zfs_2nd_derivs=zfs_2nd_derivs,
            freqs=phonon_pert["freqs"],
            sym=phonon_pert["sym"],
            ipr=phonon_pert["ipr"],
        )
        return [save_path]

    def save_data(self, save_name: str, **kwargs) -> str:
        """
        Saves simulation or derivative datasets using structured dataclasses
        with explicit unit metadata.
        """
        if not save_name.endswith(".npz"):
            save_name += ".npz"
        Path(save_name).parent.mkdir(parents=True, exist_ok=True)

        # 1. If saving calculated coupling coefficients (SpinPhononCouplingData)
        if "V_0_0" in kwargs:
            gs_tensor = ZFSTensor(matrix=self.zfs_relaxed, unit="J") if self.zfs_relaxed is not None else None
            coupling_obj = SpinPhononCouplingData(
                order=kwargs.get("order", 2 if kwargs.get("second_order", False) or "2nd" in save_name else 1),
                defect=self.defect,
                cell_size=self.cell_size,
                pert_scale=self.pert_scale,
                calc_method=self.calc_method,
                frequencies=kwargs.get("freqs", np.array([])),
                frequency_unit=kwargs.get("frequency_unit", "J"),
                V_0_0=kwargs["V_0_0"],
                V_p_m=kwargs.get("V_p_m", np.array([])),
                V_0_pm=kwargs.get("V_0_pm", np.array([])),
                coupling_unit=kwargs.get("coupling_unit", "J"),
                ground_state_zfs=gs_tensor,
                zfs_derivs=kwargs.get("zfs_derivs"),
                derivs_unit=kwargs.get("derivs_unit", "J"),
                symmetries=kwargs.get("sym"),
                iprs=kwargs.get("ipr"),
                V2_0_0=kwargs.get("V2_0_0"),
                V2_p_m=kwargs.get("V2_p_m"),
                V2_0_pm=kwargs.get("V2_0_pm"),
                zfs_2nd_derivs=kwargs.get("zfs_2nd_derivs"),
                spin=self.raw_data.spin if self.raw_data is not None else None,
            )
            out = coupling_obj.save(save_name)
            LOGGER.info(f"saved coupling data: {out}")
            return out

        # 2. If saving raw dataset (RawZFSData)
        first = kwargs.get("first_order", kwargs.get("zfs_tensors"))
        second = kwargs.get("second_order", kwargs.get("zfs_tensors_2d"))
        if first is not None or second is not None:
            gs_tensor = ZFSTensor(matrix=self.zfs_relaxed, unit="J") if self.zfs_relaxed is not None else None
            raw_obj = RawZFSData(
                defect=self.defect,
                cell_size=self.cell_size,
                pert_scale=self.pert_scale,
                calc_method=self.calc_method,
                # Tensors stored on the manager were ingested via parse/load,
                # which apply the 3/2 correction for approx data at intake.
                spin_correction_applied=spin_corrected(self.calc_method),
                mass_weighted=self.mass_weighted,
                displacement=self.displacement,
                order=kwargs.get("order", 1 if first is not None else 2),
                ground_state_zfs=gs_tensor,
                eigen_rotation=self.eigen_rotation,
                first_order=first or {},
                second_order=second or {},
            )
            out = raw_obj.save(save_name)
            LOGGER.info(f"saved raw ZFS data: {out}")
            return out

        # 3. Fallback for generic arrays
        metadata = {
            "defect": self.defect,
            "cell_size": self.cell_size,
            "calc_method": self.calc_method,
            "pert_scale": self.pert_scale,
        }
        np.savez(save_name, **metadata, **kwargs)
        LOGGER.info(f"saved ZFS arrays: {save_name}")
        return save_name

    def _check_symmetry(self, change: np.ndarray, labels: list[str], idx: Any, kind: str) -> Optional[ZFSResponseCheck]:
        """Warn when a ZFS change (J, at the displacement) has symmetry its modes forbid.

        The check shared with the cluster runs and packaging (zfs_response.verify_zfs_response):
        first-order entries are raw displacement changes, second-order ones curvature terms
        d2D/dQi dQj * qi * qj (Gi x Gj plus the finite difference's O(q D''') terms).
        """
        if self.zfs_relaxed is None:  # no ground state: no defect frame to check in
            return None
        check = verify_zfs_response(
            change / CONSTANTS["MHz2J"], labels, kind=kind, point_group=self.point_group, reference=self.zfs_relaxed
        )
        self._symmetry_judged += 1
        if check.problem:  # per folder at DEBUG; one warning per pass (_report_symmetry)
            folder = "_".join(str(k + 1) for k in idx) if isinstance(idx, tuple) else str(idx + 1)
            LOGGER.debug(f"{self.data_label}: symmetry mismatch in run folder {folder}: {check.problem}; {check.line}")
            self._symmetry_mismatches.append((folder, check))
        return check

    @property
    def data_label(self) -> str:
        """What the warnings name: defect, cell, method, step, spin sublevel and the package, e.g.
        ``NV_512 AO step 0.05 (NV_512_raw_zfs_data_all_bands_12d.npz)``."""
        parts = [f"{self.defect or '?'}_{self.cell_size}" if self.cell_size else str(self.defect or "?")]
        if self.calc_method:
            parts.append(str(self.calc_method))
        if self.pert_scale is not None:
            parts.append(f"step {self.pert_scale:g}")
        sublevel = getattr(self.raw_data, "spin_sublevel", None)
        if sublevel:
            parts.append(str(sublevel))
        label = " ".join(parts)
        return f"{label} ({self.source})" if self.source else label

    def _report_symmetry(self, order: str) -> None:
        """One warning for the symmetry mismatches of a pass (first or second order), then start over."""
        found, judged = self._symmetry_mismatches, self._symmetry_judged
        self._symmetry_mismatches, self._symmetry_judged = [], 0
        if not found:
            return
        shown = ", ".join(f"{folder} ({check.forbidden:.2f})" for folder, check in found[:SYMMETRY_LIST_MAX])
        more = f", ... ({len(found) - SYMMETRY_LIST_MAX} more)" if len(found) > SYMMETRY_LIST_MAX else ""
        LOGGER.warning(
            f"{self.data_label}: symmetry mismatch in {len(found)} of {judged} {order} run folders: their ZFS change "
            "has a share its modes' symmetry forbids (wrong state or geometry, or a mislabelled mode if this "
            f"repeats across runs; -v for each folder's dD); run folders (forbidden share) {shown}{more}"
        )

    def _debug_derivs(self, dD, q, symmetry, idx, V_0_0, V_0_pm, V_p_m):
        max_val = np.max(np.abs(dD))
        col_width = 12
        total_width = (col_width * 3) + 10
        double_line = "=" * total_width

        freqs = self.get_phonon_frequencies()
        if isinstance(idx, tuple):
            energy = (freqs[idx[0] - 1], freqs[idx[1] - 1]) if len(freqs) >= max(idx) else (0, 0)
        else:
            energy = freqs[idx - 1] if len(freqs) >= idx else 0

        LOGGER.debug(f"{double_line}\n DEBUG DERIVATIVES\n{'-' * total_width}")
        LOGGER.debug(
            f" Mode: {idx}\n"
            f" Symmetry: {symmetry}\n"
            f" Energy: {energy}\n"
            f" Perturbation: {MathUtils.fmt(q)}\n"
            f"{double_line}\n"
            f" Max Value: {max_val:<10.6f}\n"
            f" V_0_0: {V_0_0}\n"
            f" V_0_pm: {V_0_pm}\n"
            f" V_p_m: {V_p_m}"
        )
        LOGGER.debug(" Tensor Structure (3x3):\n")
        for row in dD:
            formatted_row = "  ".join(f"{val:>{col_width}.6f}" for val in row)
            LOGGER.debug(f"  [ {formatted_row} ]")
        LOGGER.debug(f"{double_line}\n")


def fill_offdiag_from_diagonal(
    labels, computed, V_0_0: np.ndarray, V_p_m: np.ndarray, V_0_pm: np.ndarray, *, a_x_e: bool = True,
    v00_local: np.ndarray | None = None,
) -> tuple[int, int, int]:
    """Fill, in place, the symmetry-allowed off-diagonal second-order couplings not in ``computed``.

    The rules of ZFSManager._offdiag_from_diagonal (see there), from the diagonals of V_0_0, V_p_m and
    V_0_pm in whatever unit they are in. Entries in ``computed`` ((i, j) pairs, either order) and the
    diagonal are left alone; ``a_x_e`` False leaves the A x E pairs unfilled as well. ``v00_local`` (per mode,
    the unit of V_0_0) replaces |diag V_0_0| wherever the fill uses it (V_00 pairs and the A side of A x E):
    the background fill (ZFSManager._fill_background). Returns (pairs filled, of them A x E, computed
    off-diagonal pairs kept).
    """
    n = V_0_0.shape[0]
    irrep = np.array([str(s).upper() for s in labels])
    is_ex, is_ey = irrep == "EX", irrep == "EY"
    same = irrep[:, None] == irrep[None, :]
    a_pair = same & np.isin(irrep, ["A1", "A2"])[:, None]  # A1 x A1, A2 x A2: product A1
    e_same = same & (is_ex | is_ey)[:, None]  # Ex x Ex, Ey x Ey
    e_mixed = (is_ex[:, None] & is_ey[None, :]) | (is_ey[:, None] & is_ex[None, :])  # Ex x Ey
    is_a, is_e = np.isin(irrep, ["A1", "A2"]), is_ex | is_ey
    a_x_e_pair = (is_a[:, None] & is_e[None, :]) | (is_e[:, None] & is_a[None, :])  # A1 x E, A2 x E
    if not a_x_e:
        a_x_e_pair = np.zeros_like(a_x_e_pair)
    allowed = {"V_00": a_pair | e_same, "V_pm": e_same | e_mixed, "V_0pm": e_same | e_mixed}

    keep = np.eye(n, dtype=bool)
    for i, j in computed:
        keep[i, j] = keep[j, i] = True
    v00_diag = np.abs(np.diag(V_0_0)) if v00_local is None else np.abs(np.asarray(v00_local, dtype=float))
    for name, V in (("V_00", V_0_0), ("V_pm", V_p_m), ("V_0pm", V_0_pm)):
        diag = v00_diag if name == "V_00" else np.abs(np.diag(V))
        fill = ~keep & allowed[name]
        V[fill] = np.sqrt(np.outer(diag, diag))[fill]
        if name != "V_00":  # A x E: the A mode's V_00 with the E mode's spin-flip coupling
            a_side, e_side = np.where(is_a, v00_diag, 0.0), np.where(is_e, diag, 0.0)
            fill = ~keep & a_x_e_pair
            V[fill] = np.sqrt(np.outer(a_side, e_side) + np.outer(e_side, a_side))[fill]
    any_allowed = allowed["V_00"] | allowed["V_pm"] | a_x_e_pair
    return (
        int(np.count_nonzero(np.triu(~keep & any_allowed, 1))),
        int(np.count_nonzero(np.triu(~keep & a_x_e_pair, 1))),
        int(np.count_nonzero(np.triu(keep, 1))),
    )
