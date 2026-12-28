"""The ZFS of one SCF/ZFS run folder from its OUTCAR(s), by method (``spinlabs calc zfs``).

AO: the folder's OUTCAR tensor as VASP reports it. UO: the same, with the defect-band spin correction
D_zz(FD) / D_zz(UO) from the full-decontamination ground state beside it (uo_spin_correction); without
one only S = 1 has a default, x3/2 (models.spin_correction_scale; S = NUPDOWN/2 from the INCAR).
full_decont: the ms_*/OUTCAR tensors of its spin sublevels combined into the decontaminated tensor
(Biktagirov; ZFSTensor.decontaminated), S from the high-spin sublevel's name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from spinlabs.methods import HSE_SUFFIX, METHODS, ground_state_dir, normalize_calc_method
from spinlabs.models import (
    DEFAULT_CORRECTION_SOURCE,
    ZFSTensor,
    apply_spin_correction,
    fd_spin_correction_scale,
    spin_correction_scale,
)
from spinlabs.parsers import parse_outcar_zfs

# folder names the ground-state ZFS runs have (spinlabs init zfs): each method's, its legacy and its HSE06 one
_FOLDER_METHODS = {name: m.key for m in METHODS.values()
                   for name in (m.ground_state, *m.legacy_ground_state, m.hse_ground_state)}


@dataclass
class ZFSResult:
    """The ZFS of a run folder: ``tensor`` (MHz) by ``method``; ``parts`` the OUTCAR tensors it came from."""

    folder: Path
    method: str
    spin: float | None
    tensor: ZFSTensor
    parts: dict[str, ZFSTensor] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """The numbers, JSON-ready (MHz)."""
        d_xx, d_yy, d_zz, axes = self.tensor.principal_components()
        return {
            "folder": str(self.folder), "method": self.method, "spin": self.spin,
            "D_MHz": self.tensor.D, "E_MHz": self.tensor.E,
            "principal_values_MHz": [d_xx, d_yy, d_zz], "principal_z_axis": axes[:, 2].tolist(),
            "tensor_MHz": self.tensor.matrix.tolist(),
            "trace_MHz": float(self.tensor.matrix.trace()),
            "parts": {name: {"D_MHz": t.D, "E_MHz": t.E, "trace_MHz": float(t.matrix.trace()),
                             "tensor_MHz": t.matrix.tolist()}
                      for name, t in self.parts.items()},
            "notes": list(self.notes),
        }


def _sublevel_folders(folder: Path) -> dict[str, Path]:
    """ms_* subfolders with a valid sublevel name (decont.sublevel_info)."""
    from spinlabs.decont import sublevel_info

    found = {}
    for path in sorted(folder.glob("ms_*")):
        if path.is_dir():
            try:
                sublevel_info(path.name)
            except ValueError:
                continue
            found[path.name] = path
    return found


def method_of(folder: Path) -> str | None:
    """The method a run folder is for: full_decont with ms_* sublevel folders, else from its name (ZFS_AO,
    ZFS_UO, ZFS_full and the legacy ZFS_hyp, ZFS_occup); None when it cannot tell."""
    if _sublevel_folders(folder):
        return "full_decont"
    return _FOLDER_METHODS.get(folder.name)


def _spin_from_incar(folder: Path) -> float | None:
    incar = folder / "INCAR"
    if not incar.is_file():
        return None
    values = re.findall(r"^\s*NUPDOWN\s*=\s*([-+0-9.eE]+)", incar.read_text(), re.M | re.I)
    return float(values[-1]) / 2 if values else None


def _outcar_tensor(folder: Path) -> ZFSTensor:
    outcar = folder / "OUTCAR"
    if not outcar.is_file():
        raise ValueError(f"no OUTCAR in {folder}")
    tensor = parse_outcar_zfs(outcar)
    if tensor is None:
        raise ValueError(f"{outcar} has no ZFS block (run not finished, or LDMATRIX off)")
    return tensor.to_unit("MHz")


def compute_zfs(folder: str | Path, method: str | None = None) -> ZFSResult:
    """The ZFS of ``folder`` by ``method`` (AO, UO, full_decont; any spelling; None: method_of the folder).

    ValueError when the method cannot be told, an OUTCAR or its ZFS block is missing, or a full-decont
    folder does not have the m_s = S sublevel and its 2S spin flips.
    """
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"not a folder: {folder}")
    key = normalize_calc_method(method) if method else method_of(folder)
    if key is None:
        raise ValueError(f"cannot tell the method of {folder} from its contents or name: give --method")
    if key not in METHODS:
        raise ValueError(f"unknown method {method!r}")

    if key == "full_decont":
        return _decontaminated(folder)
    raw = _outcar_tensor(folder)
    spin = _spin_from_incar(folder)
    if not METHODS[key].spin_corrected:
        return ZFSResult(folder, key, spin, raw, parts={"OUTCAR": raw})
    correction = uo_spin_correction(folder.parent, raw, spin, hse=folder.name.endswith(HSE_SUFFIX))
    notes = []
    parts = {"OUTCAR": raw}
    if correction.fd is not None:
        parts[correction.fd.folder.name] = correction.fd.tensor
        notes.append(f"defect-band spin correction x{correction.scale:.4g} = D_zz(FD) / D_zz(UO), "
                     f"FD from {correction.source}")
    else:
        if spin is None:
            notes.append("no NUPDOWN in the INCAR: S = 1 assumed for the spin correction")
        notes.append(f"defect-band spin correction x{correction.scale:.4g} (default for S = "
                     f"{spin if spin is not None else 1:g}; no full-decontamination ground state beside it)")
    return ZFSResult(folder, key, correction.spin, apply_spin_correction(raw, correction.scale), parts=parts,
                     notes=notes)


@dataclass
class SpinCorrection:
    """The UO correction factor of a defect: ``scale``, its ``source`` (the FD ground-state folder or
    models.DEFAULT_CORRECTION_SOURCE), the spin and, when it came from one, the FD ground state ``fd``."""

    scale: float
    source: str
    spin: float | None
    fd: ZFSResult | None = None


def fd_ground_state(defect_folder: str | Path, hse: bool = False) -> ZFSResult | None:
    """The full-decontamination ground state <defect>/ZFS_full (HSE06: ZFS_FD_HSE), None when the folder
    has no ms_* sublevel folders. ValueError when its sublevels are incomplete or unfinished."""
    folder = ground_state_dir(Path(defect_folder), "full_decont", hse=hse)
    if not _sublevel_folders(folder):
        return None
    return _decontaminated(folder.resolve())


def uo_spin_correction(defect_folder: str | Path, uo: ZFSTensor, spin: float | None,
                       hse: bool = False) -> SpinCorrection:
    """The defect-band correction of a defect's UO tensors: D_zz(FD) / D_zz(UO) of its ground state.

    ``uo`` the UO ground-state tensor as VASP reports it, ``spin`` S from NUPDOWN (None if unknown).
    With a full-decontamination ground state in ``defect_folder`` (fd_ground_state) the factor is its
    ratio, and its spin must match ``spin``; without one the default of the spin
    (models.spin_correction_scale), which raises for any S but 1.
    """
    fd = fd_ground_state(defect_folder, hse=hse)
    if fd is None:
        return SpinCorrection(spin_correction_scale(spin), DEFAULT_CORRECTION_SOURCE, spin)
    if spin is not None and not np.isclose(spin, fd.spin):
        raise ValueError(f"{fd.folder}: the full-decontamination ground state is S = {fd.spin:g}, "
                         f"NUPDOWN says S = {spin:g}")
    return SpinCorrection(fd_spin_correction_scale(fd.tensor, uo), str(fd.folder), fd.spin, fd)


def _decontaminated(folder: Path) -> ZFSResult:
    from spinlabs.decont import high_spin, sublevel_info

    levels = _sublevel_folders(folder)
    if not levels:
        raise ValueError(f"{folder} has no ms_* sublevel folders: not a full-decontamination run")
    tensors = {name: _outcar_tensor(path) for name, path in levels.items()}
    high = high_spin(tensors)
    spin, _ = sublevel_info(high)
    flips = [name for name in tensors if sublevel_info(name)[0] == spin - 1 and sublevel_info(name)[1] is not None]
    if len(flips) != round(2 * spin):
        raise ValueError(f"{folder}: S = {spin:g} needs 2S = {round(2 * spin)} spin-flip sublevels "
                         f"ms_{spin - 1:g}_<band>, found {len(flips)} ({', '.join(flips) or 'none'})")
    tensor = ZFSTensor.decontaminated(tensors[high], [tensors[name] for name in flips], spin)
    parts = {name: tensors[name] for name in [high, *flips]}
    notes = [f"decontaminated from {high} and {', '.join(flips)} (Biktagirov; VASP's per-sublevel scaling undone)"]
    return ZFSResult(folder, "full_decont", spin, tensor, parts=parts, notes=notes)
