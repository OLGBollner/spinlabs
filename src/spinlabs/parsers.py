from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

try:
    from yaml import CLoader as Loader
except ImportError:
    from yaml import Loader


from spinlabs.constants import CONSTANTS
from spinlabs.methods import FUNCTIONAL_HSE, FUNCTIONAL_PBE
from spinlabs.models import PerturbationEntry, PhononSpectrum, RawZFSData, ZFSTensor, normalize_calc_method

from spinlabs.logging_utils import get_logger

LOGGER = get_logger(__name__)

ZFS_REGEX = re.compile(
    r"Spin-spin contribution to zero-field splitting tensor \(MHz\)\s*-+\s*"
    r"D_xx\s+D_yy\s+D_zz\s+D_xy\s+D_xz\s+D_yz\s*-+\s*([\s\d\.\-]+?)(?=\s*-{3,})",
    re.MULTILINE | re.DOTALL,
)

ENERGY_REGEX = re.compile(
    r"free  energy   TOTEN  =\s+([\-\d\.]+)\s+eV",
    re.MULTILINE,
)


_ZFS_HEADER = "Spin-spin contribution to zero-field splitting tensor (MHz)"
_ENERGY_HEADER = "free  energy   TOTEN  ="


def _zfs_match(content: str):
    """ZFS_REGEX.search(content), started at the first literal header (str.find): the same match, without
    running the regex over the megabytes before it."""
    start = content.find(_ZFS_HEADER)
    if start < 0:
        return None
    return ZFS_REGEX.match(content, start) or ZFS_REGEX.search(content, start + 1)


def _last_energy(content: str) -> str | None:
    """The last ENERGY_REGEX match's value (as ENERGY_REGEX.findall(content)[-1]), from the last literal header."""
    start = content.rfind(_ENERGY_HEADER)
    if start < 0:
        return None
    match = ENERGY_REGEX.match(content, start)
    if match:
        return match.group(1)
    matches = ENERGY_REGEX.findall(content)
    return matches[-1] if matches else None


def split_defect_folder_name(name: str) -> tuple[str, int | None]:
    """Split a defect folder name like ``NV_512`` or ``V_Si_128``.

    Returns ``(defect, cell_size)`` where ``defect`` is everything up to the
    trailing underscore-separated cell size, so multi-part names like
    ``V_Si_128`` keep their full label (``V_Si``) instead of truncating to
    ``V``.
    """
    match = re.match(r"^(?P<defect>.+?)_(?P<cell>\d+)(?:_.*)?$", name)
    if match:
        return match.group("defect"), int(match.group("cell"))
    return name, None


def parse_outcar_zfs(outcar_path: str | Path) -> ZFSTensor | None:
    """
    Parses the dipole-dipole spin-spin ZFS tensor from a VASP OUTCAR file.
    Returns ZFSTensor in MHz, or None if not found.
    """
    path = Path(outcar_path)
    if not path.is_file():
        return None

    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None

    return zfs_from_text(content)


def zfs_from_text(content: str) -> ZFSTensor | None:
    """The ZFS tensor (MHz) of an OUTCAR's text (parse_outcar_zfs on text already read), or None."""
    match = _zfs_match(content)
    if not match:
        return None

    try:
        raw_values = match.group(1).split()
        values = [float(v) for v in raw_values]
        if len(values) < 6:
            return None

        # VASP outputs: D_xx, D_yy, D_zz, D_xy, D_xz, D_yz
        D_xx, D_yy, D_zz, D_xy, D_xz, D_yz = values[:6]
        matrix = np.array(
            [
                [D_xx, D_xy, D_xz],
                [D_xy, D_yy, D_yz],
                [D_xz, D_yz, D_zz],
            ],
            dtype=float,
        )

        return ZFSTensor(matrix=matrix, unit="MHz")
    except (ValueError, IndexError):
        return None


def parse_outcar_energy(outcar_path: str | Path) -> float | None:
    """
    Parses the final free energy TOTEN (in eV) from a VASP OUTCAR file.
    """
    path = Path(outcar_path)
    if not path.is_file():
        return None

    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None

    return energy_from_text(content)


def energy_from_text(content: str) -> float | None:
    """The final TOTEN (eV) of an OUTCAR's text (parse_outcar_energy on text already read), or None."""
    value = _last_energy(content)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _dedupe_phonon_qpoints(raw_data: dict, path: Path) -> None:
    """Deduplicate repeated q-points in raw phonopy yaml data in place.

    Some phonopy runs append the same band twice (e.g. a restart
    concatenates output). Keep only the first occurrence of each
    q-position and warn about duplicates.
    """
    q_entries = raw_data.get("phonon", [])
    if len(q_entries) <= 1:
        return
    seen: dict[tuple, int] = {}
    keep: list[int] = []
    for i, entry in enumerate(q_entries):
        q = tuple(entry.get("q-position", [None, None, None]))
        if q in seen:
            LOGGER.warning(f"duplicate q-point {q} in {path} (blocks {seen[q]} and {i}); the first one is used")
        else:
            seen[q] = i
            keep.append(i)
    if len(keep) != len(q_entries):
        raw_data["phonon"] = [q_entries[i] for i in keep]


def parse_phonopy_yaml(yaml_path: str | Path, poscar_path: str | Path | None = None) -> PhononSpectrum:
    """
    Parses phonon vibrational frequencies, eigenvectors, and structure from a phonopy.yaml file.
    """
    path = Path(yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"phonopy file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw_data = yaml.load(f, Loader=Loader)

    # Deduplicate q-points: some phonopy runs append the same band twice
    # (e.g. a restart concatenates output). Keep only the first occurrence
    # of each q-position, and warn about duplicates.
    _dedupe_phonon_qpoints(raw_data, path)
    phonon_data = raw_data["phonon"][0]
    n_phonon = len(phonon_data["band"])
    n_lattice = len(phonon_data["band"][0]["eigenvector"])

    # Frequencies converted to meV
    mode_freqs_mev = np.array([d["frequency"] for d in phonon_data["band"]]) * CONSTANTS["THz2meV"]

    # Eigenvectors: real part at Gamma
    mode_eigenvectors = np.zeros((n_phonon, n_lattice, 3), dtype=float)
    for i in range(n_phonon):
        mode_eigenvectors[i] = np.array([[comp[0] for comp in atom] for atom in phonon_data["band"][i]["eigenvector"]])

    # Structure data
    struct = None
    from pymatgen.core import Structure  # here, not at import: pymatgen costs ~0.6 s per process

    if poscar_path and Path(poscar_path).is_file():
        struct = Structure.from_file(str(poscar_path))
    else:
        points = raw_data.get("points", [])
        if not points:
            # Fall back to a POSCAR next to the phonopy file, like the old
            # PhononManager.load_all_data did.
            sibling = path.parent / "POSCAR"
            if sibling.is_file():
                sibling_struct = Structure.from_file(str(sibling))
                if len(sibling_struct) != n_lattice:
                    raise ValueError(
                        f"Geometry mismatch: {len(sibling_struct)} atoms in POSCAR "
                        f"({sibling}) vs {n_lattice} atoms in eigenvectors "
                        f"of {path}"
                    )
                LOGGER.debug(f"structure of {path.name} from {sibling}")
                struct = sibling_struct

    if struct is not None:
        frac_coords = struct.frac_coords
        symbols = [site.specie.symbol for site in struct]
        masses = np.array([site.specie.atomic_mass for site in struct], dtype=float)
        lattice = struct.lattice.matrix
    else:
        points = raw_data.get("points", [])
        if points:
            frac_coords = np.array([p["coordinates"] for p in points], dtype=float)
            symbols = [p.get("symbol", "X") for p in points]
            masses = np.array([p.get("mass", 1.0) for p in points], dtype=float)
        else:
            frac_coords = np.zeros((n_lattice, 3), dtype=float)
            symbols = ["X"] * n_lattice
            masses = np.ones(n_lattice, dtype=float)
            LOGGER.warning(
                f"no structure data in {path} and no POSCAR in {path.parent}: using degenerate defaults "
                "(identity lattice, all atoms at the origin, symbol X, mass 1.0), so symmetry analysis will fail; "
                "place a matching POSCAR next to the file or run write_full_phonopy_yaml()"
            )

        lattice = np.array(raw_data.get("lattice", np.eye(3)), dtype=float)

    return PhononSpectrum(
        frequencies_mev=mode_freqs_mev,
        eigenvectors=mode_eigenvectors,
        atom_frac_coords=frac_coords,
        atom_symbols=symbols,
        atomic_masses=masses,
        lattice=lattice,
    )


def _dedupe_text_qpoints(text_lines: list[str]) -> int:
    """Remove duplicate q-point blocks from phonopy yaml text in place.

    A q-point block runs from its ``q-position:`` line to the line before
    the next ``q-position:`` line. The q tuple is read from the line text
    (inline ``[...]`` with optional trailing comment) or, for block
    sequences, from the following ``- value`` lines — so any phonopy
    formatting is handled. First occurrence wins. Returns the number of
    removed blocks.
    """
    qpos_re = re.compile(r"^\s*-?\s*q-position:\s*(.*)$")
    list_re = re.compile(r"^\s*-\s*(-?[\d.eE+-]+)\s*$")

    def parse_payload(payload: str) -> tuple | None:
        payload = payload.split("#", 1)[0].strip().strip("[]() ")
        if not payload:
            return None
        try:
            return tuple(float(x) for x in re.split(r"[,\s]+", payload) if x)
        except ValueError:
            return None

    entries: list[tuple[int, tuple]] = []  # (line index of q-position, q)
    for i, line in enumerate(text_lines):
        m = qpos_re.match(line)
        if not m:
            continue
        q = parse_payload(m.group(1))
        if q is None:
            # block sequence: q-position: followed by "- value" lines
            vals: list[float] = []
            j = i + 1
            while j < len(text_lines):
                lm = list_re.match(text_lines[j])
                if lm:
                    vals.append(float(lm.group(1)))
                    j += 1
                else:
                    break
            if len(vals) == 3:
                q = tuple(vals)
        if q is not None and len(q) == 3:
            entries.append((i, q))
    if len(entries) <= 1:
        return 0
    seen: set[tuple] = set()
    drop: list[tuple[int, int]] = []
    for j, (start, q) in enumerate(entries):
        end = entries[j + 1][0] if j + 1 < len(entries) else len(text_lines)
        if q in seen:
            drop.append((start, end))
        else:
            seen.add(q)
    for start, end in reversed(drop):
        del text_lines[start:end]
    return len(drop)


def _structure_yaml_lines(
    lattice: np.ndarray,
    symbols: list[str],
    frac_coords: np.ndarray,
    masses: np.ndarray,
) -> list[str]:
    """Format a structure block in phonopy's native yaml style."""
    lines = ["lattice:"]
    for row, label in zip(lattice, ("a", "b", "c")):
        lines.append("- [ %21.15f, %21.15f, %21.15f ] # %s" % (row[0], row[1], row[2], label))
    lines.append("points:")
    for i, (symbol, frac, mass) in enumerate(zip(symbols, frac_coords, masses)):
        lines.append(f"- symbol: {symbol} # {i + 1}")
        c = " %18.15f, %18.15f, %18.15f " % tuple(frac)
        lines.append(f"  coordinates: [{c}]")
        lines.append(f"  mass: {mass:.6f}")
    return lines


def prepare_phonopy_yaml(
    yaml_path: str | Path,
    poscar_path: str | Path | None = None,
    out_path: str | Path | None = None,
) -> tuple[PhononSpectrum, Path | None]:
    """Parse a phonopy yaml once and, if needed, write a structure-complete copy.

    Parses ``yaml_path`` exactly once (q-point deduplication warning fires
    here only). If the yaml already contains structure data (``points``),
    returns ``(spectrum, None)``. Otherwise the structure is taken from
    ``poscar_path`` (default: a ``POSCAR`` next to the yaml) — the atom
    count must match the eigenvector dimension or ``ValueError`` is raised
    — the original file text is copied unchanged with duplicate q-point
    blocks removed, the structure block is appended at the end in phonopy's
    native style, and the result is saved to ``out_path`` (default:
    ``<yaml stem>_full.yaml`` next to the input). Returns
    ``(spectrum, out_path)``; if no usable POSCAR is found, the second
    element is ``None`` and nothing is written.
    """
    path = Path(yaml_path)
    spectrum = parse_phonopy_yaml(path, poscar_path=poscar_path)

    has_points = any(re.match(r"^points:", line) for line in path.read_text(encoding="utf-8").splitlines())
    if has_points:
        return spectrum, None
    if poscar_path is None:
        sibling = path.parent / "POSCAR"
        poscar_path = sibling if sibling.is_file() else None
    if poscar_path is None or not Path(poscar_path).is_file():
        return spectrum, None

    text_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    n_dup = _dedupe_text_qpoints(text_lines)
    struct_lines = _structure_yaml_lines(
        spectrum.lattice,
        spectrum.atom_symbols,
        spectrum.atom_frac_coords,
        spectrum.atomic_masses,
    )
    out = Path(out_path) if out_path else path.with_name(f"{path.stem}_full.yaml")
    with out.open("w", encoding="utf-8") as f:
        f.writelines(text_lines)
        f.write("\n")
        f.write("\n".join(struct_lines))
        f.write("\n")
    LOGGER.info(
        f"saved phonopy yaml: {out} (structure data from {poscar_path})"
        + (f"; removed {n_dup} duplicate q-point block(s)" if n_dup else "")
    )
    return spectrum, out


def parse_phonon_data(
    path: str | Path,
    poscar_path: str | Path | None = None,
) -> PhononSpectrum:
    """Load a PhononSpectrum from any supported phonon file format.

    Dispatches on the file extension: ``.yaml``/``.yml`` goes to
    :func:`parse_phonopy_yaml`, everything else (``.npz``) to
    :func:`parse_phonon_npz`. Raises ``ValueError`` for unsupported
    extensions.
    """
    p = Path(path)
    if p.suffix in (".yaml", ".yml"):
        return parse_phonopy_yaml(p, poscar_path=poscar_path)
    if p.suffix == ".npz":
        return parse_phonon_npz(p)
    raise ValueError(f"Unsupported phonon file format: '{p.suffix}' (path: {p}). Expected .yaml, .yml or .npz")


def parse_phonon_npz(npz_path: str | Path) -> PhononSpectrum:
    """Loads a precomputed PhononSpectrum from a .npz file using PhononSpectrum.load."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Phonon npz file not found: {path}")

    # Fall back to legacy keys if needed
    data = np.load(path, allow_pickle=True)
    if "frequencies" in data or "frequencies_mev" in data:
        try:
            return PhononSpectrum.load(path)
        except Exception:
            pass

    freqs = data["freqs"] if "freqs" in data else data["frequencies_mev"]
    eigs = data["eigs"] if "eigs" in data else data["eigenvectors"]
    atoms = data["atoms"] if "atoms" in data else data["atom_frac_coords"]
    symbols = list(data["atom_symbols"])
    if "masses" in data:
        masses = data["masses"]
    elif "atomic_masses" in data:
        masses = data["atomic_masses"]
    else:
        try:
            from pymatgen.core import Element

            masses = np.array([Element(s).atomic_mass for s in symbols], dtype=float)
        except Exception:
            masses = np.ones(len(symbols), dtype=float)
    lattice = data["lattice"]

    symmetries = list(data["symmetries"]) if "symmetries" in data else (list(data["sym"]) if "sym" in data else None)
    iprs = data["iprs"] if "iprs" in data else (data["ipr"] if "ipr" in data else None)
    # np.savez(..., iprs=None) stores a 0-d object array: not None but not a
    # usable per-mode array either. Normalize to None when scalar/empty.
    if iprs is not None:
        iprs = np.asarray(iprs)
        if iprs.ndim == 0 or iprs.size == 0:
            iprs = None
    e_pair_complete = (
        list(bool(x) for x in data["e_pair_complete"])
        if "e_pair_complete" in data and data["e_pair_complete"].ndim > 0
        else None
    )
    # Legacy files store the original DFT-run mode indices under "idx"; the spectrum
    # owns mode identity, so this must not be dropped on load.
    original_indices = None
    if "original_indices" in data and data["original_indices"] is not None:
        original_indices = np.asarray(data["original_indices"], dtype=int)
    elif "idx" in data and data["idx"] is not None:
        # idx is 0-based into the full 3N-mode run (verified: full_freqs[idx] ==
        # sym_freqs and all symmetry labels agree at these indices for NV_512).
        original_indices = np.asarray(data["idx"], dtype=int)

    return PhononSpectrum(
        frequencies_mev=np.asarray(freqs, dtype=float),
        eigenvectors=np.asarray(eigs, dtype=float),
        atom_frac_coords=np.asarray(atoms, dtype=float),
        atom_symbols=symbols,
        atomic_masses=np.asarray(masses, dtype=float),
        lattice=np.asarray(lattice, dtype=float),
        symmetries=symmetries,
        iprs=np.asarray(iprs, dtype=float) if iprs is not None else None,
        e_pair_complete=e_pair_complete,
        original_indices=original_indices,
        frame=np.asarray(data["frame"], dtype=float) if "frame" in data else None,
    )


def save_phonon_npz(spectrum: PhononSpectrum, out_path: str | Path) -> str:
    """Saves a PhononSpectrum object to a .npz archive with explicit unit tracking."""
    return spectrum.save(out_path)


_RUN_FOLDER = {1: re.compile(r"^(\d+)$"), 2: re.compile(r"^(\d+)_(\d+)$")}


def _run_outcars(directory: Path, order: int, sublevel: str | None = None) -> list[tuple[Path, str]]:
    """(OUTCAR, run folder name) of the run folders below ``directory``.

    Run folders are ``runs/<i>`` (first order) or ``runs/<i>_<j>`` (second order),
    directly under ``runs/`` and named exactly so. Nothing else counts: a copy such as
    ``old_data/85_85/OUTCAR`` or ``runs/85_85_old`` would otherwise get the same mode
    numbers and silently replace the real run (ClV_128's pre-fix pair runs did).
    With ``sublevel`` (a full-decontamination tree) the OUTCAR is the one of that spin
    sublevel, ``runs/<run>/<sublevel>/OUTCAR``.
    """
    pattern = _RUN_FOLDER[order]
    runs = directory / "runs"
    if not runs.is_dir():
        return []
    sub = f"{sublevel}/" if sublevel else ""
    found = []
    for run in sorted(p for p in runs.iterdir() if p.is_dir() and pattern.match(p.name)):
        outcar = run / f"{sub}OUTCAR"
        if outcar.is_file():
            found.append((outcar, run.name))
    return found


def _read_outcar(outcar_file: Path) -> str | None:
    try:
        return outcar_file.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def _worker_parse_outcar_1d(item: tuple[Path, str]) -> tuple[int, ZFSTensor, float | None] | None:
    outcar_file, run_name = item
    match = _RUN_FOLDER[1].match(run_name)
    content = _read_outcar(outcar_file) if match else None  # read once: the ZFS and the energy
    zfs = None if content is None else zfs_from_text(content)
    if zfs is None:
        return None
    try:
        return int(match.group(1)) - 1, zfs, energy_from_text(content)
    except Exception:
        return None


def _worker_parse_outcar_2d(item: tuple[Path, str]) -> tuple[tuple[int, int], ZFSTensor, float | None] | None:
    outcar_file, run_name = item
    match = _RUN_FOLDER[2].match(run_name)
    content = _read_outcar(outcar_file) if match else None
    zfs = None if content is None else zfs_from_text(content)
    if zfs is None:
        return None
    try:
        return (int(match.group(1)) - 1, int(match.group(2)) - 1), zfs, energy_from_text(content)
    except Exception:
        return None


def parse_perturbation_directory(
    directory: str | Path,
    order: int = 1,
    amplitude: float | tuple[float, float] = 1.0,
    max_workers: int | None = None,
    verbose: bool = False,
    sublevel: str | None = None,
) -> dict[Any, PerturbationEntry]:
    """
    Parses the run folders' OUTCARs under a directory for 1D or 2D displacements in parallel: ``max_workers``
    threads (default vasp.settings.READ_THREADS). Each OUTCAR is read once and its ZFS table and last TOTEN
    found from their literal headers, so the cost is the file system's, which threads overlap.

    Only ``runs/<i>/OUTCAR`` (order 1) or ``runs/<i>_<j>/OUTCAR`` (order 2) are read
    (see :func:`_run_outcars`); any other OUTCAR below the directory is ignored. With
    ``sublevel``, ``runs/<run>/<sublevel>/OUTCAR`` of a full-decontamination tree.
    """
    dir_path = Path(directory)
    outcar_files = _run_outcars(dir_path, order, sublevel)
    if not outcar_files:
        if verbose:
            LOGGER.warning(f"no run OUTCARs found: {dir_path}")
        return {}

    worker_fn = _worker_parse_outcar_1d if order == 1 else _worker_parse_outcar_2d
    results = {}

    from spinlabs.vasp.settings import READ_THREADS

    with ThreadPoolExecutor(max_workers=max_workers or READ_THREADS) as executor:
        for res in executor.map(worker_fn, outcar_files):
            if res is not None:
                key, zfs, energy = res
                mode_indices = (key,) if isinstance(key, int) else key
                results[key] = PerturbationEntry(
                    order=order,
                    mode_indices=mode_indices,
                    amplitude=amplitude,
                    zfs_tensor=zfs,
                    energy=energy,
                )

    if verbose:
        skipped = len(outcar_files) - len(results)
        if skipped:
            LOGGER.warning(
                f"{skipped} of {len(outcar_files)} OUTCARs have no ZFS tensor (unfinished or failed runs) "
                f"and are left out: {dir_path}"
            )
        else:
            LOGGER.debug(f"parsed {len(results)} OUTCARs: {dir_path}")

    return results


def defect_spin(*run_dirs: str | Path) -> tuple[float | None, Path | None]:
    """Defect spin S = NUPDOWN / 2 from the first of ``run_dirs`` that sets NUPDOWN.

    Each folder is tried by its INCAR, then by the parameter echo of its OUTCAR. Returns
    ``(S, source file)``, or ``(None, None)`` when none of them fixes NUPDOWN (unset, or
    VASP's default -1).
    """
    from spinlabs.vasp.settings import outcar_settings, read_incar

    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        for name, reader in (("INCAR", read_incar), ("OUTCAR", outcar_settings)):
            path = run_dir / name
            if not path.is_file():
                continue
            value = reader(path).get("NUPDOWN")
            if value is None:
                continue
            nupdown = float(value)
            if nupdown < 0:
                continue
            return nupdown / 2, path
    return None, None


def sim_folder_order(sim_folder: str | Path) -> int | None:
    """Perturbation order named by a simulation folder's parent ('first_order' -> 1, 'second_order' -> 2)."""
    parent = Path(sim_folder).parent.name
    return 1 if "first" in parent else 2 if "second" in parent else None


def parse_zfs_simulation_dataset(
    sim_folder: str | Path,
    max_workers: int | None = None,
    order: int | None = None,
    pert_scale: float | None = None,
    defect: str | None = None,
    cell_size: int | None = None,
    *,
    calc_method: str | None = None,
    zfs_folder: str | None = None,
    verbose: bool = False,
    hse: bool = False,
) -> RawZFSData:
    """
    Parses an entire simulation directory structure (``hse``: the HSE06 tree <method>_HSE and its ground state
    ZFS_<method>_HSE, the result marked functional HSE06):
    - Extracts defect name, cell size, and perturbation scale from directory paths
    - Reads the unperturbed ground-state ZFS tensor
    - Reads all 1D or 2D perturbed calculations

    Explicit overrides (order, pert_scale, defect, cell_size) take precedence over
    values inferred from the directory path.
    """
    sim_path = Path(sim_folder)
    if not sim_path.is_dir():
        raise FileNotFoundError(f"Simulation folder not found: {sim_path}")

    from spinlabs.methods import basis_dir, ground_state_dir, is_ground_state_dir, spin_corrected

    canonical = normalize_calc_method(calc_method)
    if canonical not in ("AO", "UO"):
        raise ValueError(f"{calc_method} is not a valid zfs calculation method (AO or UO; full_decont: "
                         "parse_decont_dataset).")
    calc_method = canonical

    if "pert" not in sim_path.name:
        raise ValueError("Perturbation scale not found in folder name (expected e.g. 'pert_0.01').")

    defect_name, cell_size_inferred = split_defect_folder_name(sim_path.parent.parent.name)
    defect = defect or defect_name
    cell_size = cell_size or cell_size_inferred
    pert_scale = pert_scale if pert_scale is not None else float(sim_path.name.split("_")[1])

    # Unperturbed relaxed ground state: the method's ZFS_AO / ZFS_UO (or the legacy ZFS_hyp / ZFS_occup)
    defect_folder = sim_path.parent.parent
    # an explicit folder wins unless it is just a ground-state name (new or legacy), which resolves to the one there
    zfs_dir = (defect_folder / zfs_folder if zfs_folder and not is_ground_state_dir(zfs_folder)
               else ground_state_dir(defect_folder, calc_method, hse=hse))
    relaxed_outcar = zfs_dir / "OUTCAR"
    ground_state_zfs = parse_outcar_zfs(relaxed_outcar)
    if ground_state_zfs is None:
        raise ValueError(f"Relaxed ZFS tensor not found in: {relaxed_outcar}")

    # the tree: AO/ or UO/ (or all_bands/, defect_band_approx/); HSE06: AO_HSE/ or UO_HSE/
    search_path = basis_dir(sim_path, calc_method, hse=hse)
    # The runs' input/INCAR fixes the spin (S = NUPDOWN / 2), which sets the
    # defect-band correction factor; the ground-state ZFS run is the fallback.
    spin, spin_source = defect_spin(search_path / "input", relaxed_outcar.parent)
    correction = None
    if spin_corrected(calc_method):
        # the factor D_zz(FD) / D_zz(UO) from the full-decontamination ground state beside ZFS_UO,
        # else the spin's default (S = 1 only)
        from spinlabs.zfs_calc import uo_spin_correction

        correction = uo_spin_correction(defect_folder, ground_state_zfs, spin, hse=hse)
        if correction.fd is None and spin is None:
            LOGGER.warning(
                f"{sim_path}: no NUPDOWN in {search_path / 'input' / 'INCAR'} or {relaxed_outcar.parent}; "
                "spin correction assumes S = 1 (x3/2)"
            )
        elif correction.fd is not None:
            LOGGER.info(f"spin correction x{correction.scale:.4g} = D_zz(FD) / D_zz(UO), FD from {correction.source}")
        spin = correction.spin
    if spin_source is not None:
        LOGGER.debug(f"spin S = {spin:g} from NUPDOWN in {spin_source}")
    first_order = {}
    second_order = {}

    if order is None:
        order = sim_folder_order(sim_path)

    if order == 1:
        first_order = parse_perturbation_directory(
            search_path, order=1, amplitude=pert_scale, max_workers=max_workers, verbose=verbose
        )
    elif order == 2:
        second_order = parse_perturbation_directory(
            search_path, order=2, amplitude=(pert_scale, pert_scale), max_workers=max_workers, verbose=verbose
        )

    data = RawZFSData(
        defect=defect,
        cell_size=cell_size,
        pert_scale=pert_scale,
        calc_method=calc_method,
        spin=spin,
        spin_correction_factor=correction.scale if correction else None,
        spin_correction_source=correction.source if correction else None,
        ground_state_zfs=ground_state_zfs,
        order=order,
        first_order=first_order,
        second_order=second_order,
        metadata={"calc_method": calc_method, "sim_path": str(sim_path)},
        functional=FUNCTIONAL_HSE if hse else FUNCTIONAL_PBE,
    )
    # Apply the spin correction here so every consumer of parsed sim-folder
    # data sees corrected tensors, matching RawZFSData.load for npz files.
    if spin_corrected(data.calc_method):
        data._apply_spin_correction()
    return data


DECONT_BASIS = "full_decont"  # the spinlabs.methods METHODS key; its folders come from basis_dir / ground_state_dir


def decont_sublevels(tree: str | Path) -> list[str]:
    """Spin sublevel names of a full-decontamination tree: its input/sublevels/<name>/ folders."""
    folder = Path(tree) / "input" / "sublevels"
    return sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []


def parse_decont_dataset(
    sim_folder: str | Path,
    order: int | None = None,
    max_workers: int | None = None,
    *,
    verbose: bool = False,
    hse: bool = False,
) -> dict[str, RawZFSData]:
    """One RawZFSData per spin sublevel of a full-decontamination tree, ``basis_dir(sim_folder, "full_decont",
    hse)`` (the METHODS basis folder of the functional).

    ``sim_folder`` is ``<defect>/<order>/pert_<p>``. Each sublevel's tensors come from
    ``runs/<run>/<sublevel>/OUTCAR`` and its ground state from ``<ground>/<sublevel>/OUTCAR``,
    ground = ``ground_state_dir(defect, "full_decont", hse)``, shared by every tree of the defect. Only runs
    with a ZFS tensor in every sublevel are kept, so all sublevels hold the same modes; the others are
    logged. ``spin`` is S of the high-spin state (NUPDOWN / 2 of the tree's input/INCAR).
    ValueError (naming the folder) when the tree has no sublevels or the ground state lacks a sublevel's tensor.
    """
    from spinlabs.methods import basis_dir, ground_state_dir

    sim_path = Path(sim_folder)
    tree = basis_dir(sim_path, DECONT_BASIS, hse=hse)
    sublevels = decont_sublevels(tree)
    if not sublevels:
        raise ValueError(f"no spin sublevels (input/sublevels/*) in {tree}")
    defect_folder = sim_path.parent.parent
    defect, cell_size = split_defect_folder_name(defect_folder.name)
    pert_scale = float(sim_path.name.split("_")[1])
    order = order if order is not None else sim_folder_order(sim_path)
    ground_dir = ground_state_dir(defect_folder, DECONT_BASIS, hse=hse)
    ground = {lv: parse_outcar_zfs(ground_dir / lv / "OUTCAR") for lv in sublevels}
    missing = [lv for lv, zfs in ground.items() if zfs is None]
    if missing:
        raise ValueError(f"no ground-state ZFS tensor for sublevel(s) {', '.join(missing)} in {ground_dir}")
    spin, _ = defect_spin(tree / "input")

    amplitude = pert_scale if order == 1 else (pert_scale, pert_scale)
    parsed = {
        lv: parse_perturbation_directory(
            tree, order=order, amplitude=amplitude, max_workers=max_workers, verbose=False, sublevel=lv
        )
        for lv in sublevels
    }
    complete = set.intersection(*(set(p) for p in parsed.values()))
    partial = sorted(set.union(*(set(p) for p in parsed.values())) - complete, key=str)
    if partial and verbose:
        LOGGER.warning(
            f"{tree}: {len(partial)} run(s) without a ZFS tensor in every sublevel, left out: "
            + ", ".join(str(k) for k in partial[:10]) + (", ..." if len(partial) > 10 else "")
        )
    out = {}
    for lv in sublevels:
        entries = {k: v for k, v in parsed[lv].items() if k in complete}
        out[lv] = RawZFSData(
            defect=defect,
            cell_size=cell_size,
            pert_scale=pert_scale,
            calc_method=DECONT_BASIS,
            spin=spin,
            ground_state_zfs=ground[lv],
            order=order,
            first_order=entries if order == 1 else {},
            second_order=entries if order == 2 else {},
            metadata={"calc_method": DECONT_BASIS, "sim_path": str(sim_path), "ground_state": str(ground_dir / lv)},
            spin_sublevel=lv,
            functional=FUNCTIONAL_HSE if hse else FUNCTIONAL_PBE,
        )
    if verbose:
        LOGGER.info(f"{tree}: {len(complete)} complete run(s) in sublevels {', '.join(sublevels)}")
    return out


def parse_zfs_dataset_npz(raw_paths: list[str | Path] | tuple[str | Path, ...]) -> RawZFSData:
    """
    Loads raw 1D and 2D perturbation data from precomputed .npz files using RawZFSData.load.
    """
    return RawZFSData.load(raw_paths)
