"""CLI commands ``spinlabs calc zfs``: the ZFS of one SCF/ZFS run folder from its OUTCAR(s) (spinlabs.zfs_calc);
``spinlabs calc s2``: the spin contamination <S^2> of a spin-polarised run from its WAVECAR (spinlabs.vasp.paw)."""

from __future__ import annotations

import argparse
import json

import numpy as np

from spinlabs.cli import add_verbosity_args
from spinlabs.methods import CLI_CHOICES, folder_names
from spinlabs.utils import resolve_path

TRACE_TOL_MHZ = 0.05  # VASP prints the tensor to 3 decimals; a traceless one sums to within rounding


def build_calc_parser(subparsers) -> None:
    zfs = subparsers.add_parser(
        "zfs",
        help="The ZFS of one SCF/ZFS run folder from its OUTCAR(s): D, E, principal axes and the tensor",
    )
    zfs.add_argument("path", type=resolve_path, help="the run folder: its OUTCAR (AO, UO) or its ms_*/OUTCAR (decont)")
    zfs.add_argument(
        "--method", choices=CLI_CHOICES, default=None,
        help="all/AO: the OUTCAR tensor as VASP reports it; unpaired/UO: with the defect-band spin correction "
        "(S from NUPDOWN); decont: the spin-decontaminated tensor of the ms_*/ sublevels. Default: from the "
        f"folder (ms_*/ folders: decont; else by its name, {folder_names('ground_state', legacy=True)})",
    )
    zfs.add_argument("--json", type=resolve_path, default=None, help="also write the numbers to this JSON file")
    add_verbosity_args(zfs)
    zfs.set_defaults(func=_run_zfs)

    s2 = subparsers.add_parser(
        "s2",
        help="<S^2> of a spin-polarised run from its WAVECAR, with PAW overlaps (POTCAR projectors), and how much "
        "of each unpaired up orbital lies in the occupied down space",
    )
    s2.add_argument("path", type=resolve_path, help="the run folder: WAVECAR, POTCAR, the structure (and IBZKPT)")
    s2.add_argument("--wavecar", default="WAVECAR", help="WAVECAR file name in the folder (default WAVECAR)")
    s2.add_argument("--structure", default="POSCAR",
                    help="the positions the WAVECAR belongs to (default POSCAR; a relaxation: its last ionic step)")
    s2.add_argument("--orbitals", type=int, default=4, help="paired up orbitals listed per k-point (default 4)")
    s2.add_argument("--kpoints", type=int, default=1, help="k-points listed (default 1)")
    s2.add_argument("--json", type=resolve_path, default=None, help="also write the numbers to this JSON file")
    add_verbosity_args(s2)
    s2.set_defaults(func=_run_s2)


def _run_zfs(args: argparse.Namespace) -> None:
    from spinlabs.zfs_calc import compute_zfs

    try:
        result = compute_zfs(args.path, args.method)
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    summary = result.summary()
    spin = f", S = {result.spin:g}" if result.spin is not None else ""
    print(f"{result.folder}: {result.method}{spin}")
    for name, part in result.parts.items():
        print(f"  {name:12s} D = {part.D:10.3f} MHz   E = {part.E:8.3f} MHz   trace = {np.trace(part.matrix):8.3f} MHz")
    for note in result.notes:
        print(f"  {note}")
    d_xx, d_yy, d_zz = summary["principal_values_MHz"]
    print(f"ZFS ({result.method}): D = {result.tensor.D:.3f} MHz, E = {result.tensor.E:.3f} MHz, "
          f"trace = {np.trace(result.tensor.matrix):.3f} MHz")
    worst = max((abs(np.trace(t.matrix)) for t in result.parts.values()), default=0.0)
    if worst > TRACE_TOL_MHZ:
        print(f"  warning: an OUTCAR tensor has a trace of {worst:.3f} MHz; VASP's dipolar D is traceless for any "
              "wavefunction, so its D evaluation itself is off (e.g. a gamma-only build's LDMATRIX)")
    print(f"  principal values (MHz): {d_xx:.3f} {d_yy:.3f} {d_zz:.3f}; z axis "
          + " ".join(f"{c:.4f}" for c in summary["principal_z_axis"]))
    print("  tensor (MHz):")
    for row in result.tensor.matrix:
        print("    " + " ".join(f"{v:10.3f}" for v in row))
    if args.json is not None:
        args.json.write_text(json.dumps(summary, indent=2))
        print(f"written: {args.json}")


S2_NORM_TOL = 1e-4  # PAW norms of the orbitals: 1 to ~1e-6 when projectors, positions and storage are right


def _run_s2(args: argparse.Namespace) -> None:
    from spinlabs.vasp.paw import spin_contamination

    try:
        res = spin_contamination(args.path, args.wavecar, args.structure)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"error: {error}")
    s = res.spin
    print(f"{res.path} ({res.storage}, {len(res.kpoints)} k-point{'s' * (len(res.kpoints) > 1)}): "
          f"N_up {res.n_up}, N_down {res.n_down}, S = {s:g}")
    print(f"<S^2> = {res.s2:.5f}  (S(S+1) = {s * (s + 1):g}, contamination {res.contamination:.5f})")
    print(f"PAW check: max |<psi|psi> - 1| = {res.max_norm_error:.1e}, max |<psi_m|psi_n>| (m != n) = "
          f"{res.max_overlap_error:.1e}")
    if res.max_norm_error > S2_NORM_TOL:
        print("  warning: PAW norms away from 1: wrong structure (positions) for this WAVECAR, or another POTCAR")
    n_unpaired = res.n_up - res.n_down
    for kp in res.kpoints[: args.kpoints]:
        unp = kp.unpaired(n_unpaired)
        paired = np.setdiff1d(np.arange(len(kp.p)), unp)
        top = paired[np.argsort(1 - kp.p[paired])[::-1][: args.orbitals]]
        print(f"  k-point {kp.k + 1} (weight {kp.weight:.4f}): contamination {kp.contamination:.5f}")
        print("    unpaired up orbitals, p = weight in the occupied down space: "
              + ", ".join(f"band {kp.up_bands[i]} ({kp.up_eigenvalues[i]:.3f} eV) {kp.p[i]:.5f}" for i in unp))
        print(f"    paired up orbitals: sum (1 - p) = {np.sum(1 - kp.p[paired]):.5f}; largest "
              + ", ".join(f"band {kp.up_bands[i]} {1 - kp.p[i]:.5f}" for i in top))
    if args.json is not None:
        data = {
            "wavecar": str(res.path), "storage": res.storage, "n_up": res.n_up, "n_down": res.n_down, "S": s,
            "S2": res.s2, "contamination": res.contamination, "max_norm_error": res.max_norm_error,
            "max_overlap_error": res.max_overlap_error,
            "kpoints": [{"k": kp.k + 1, "weight": kp.weight, "contamination": kp.contamination,
                         "up_bands": kp.up_bands.tolist(), "p": kp.p.tolist()} for kp in res.kpoints],
        }
        args.json.write_text(json.dumps(data, indent=2))
        print(f"written: {args.json}")
