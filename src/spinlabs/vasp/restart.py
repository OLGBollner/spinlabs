"""Is a run's own CHGCAR usable to restart it from?

The perturbation INCAR reads a CHGCAR (ICHARG = 1). A run that did not finish can start again from
the CHGCAR it left, instead of the ground-state one in input/, but only if that file is whole: VASP
writes CHGCAR at the end of the electronic minimization, so a run cut off mid-SCF leaves none, an
empty one, or one cut short. Reading such a file can stop VASP, or leave it stuck before its first
SCF step: one cut short after its total density (its magnetization missing) was read without an
error and then never reached the SCF. So every block the file starts must be whole, and a
spin-polarized run's file must hold its magnetization density.

    python -m spinlabs.vasp.restart <CHGCAR> [<INCAR>]     exit 0: complete, 1: not (the reason on stdout)

With an INCAR, the magnetization densities it implies must be in the file (ISPIN = 2: one;
LNONCOLLINEAR or LSORBIT: three).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TextIO

from spinlabs.vasp.settings import read_incar


def magnetization_blocks(incar: str | Path) -> int:
    """How many magnetization densities a CHGCAR written with this INCAR holds after the total one."""
    tags = read_incar(incar)
    if tags.get("LNONCOLLINEAR") == "T" or tags.get("LSORBIT") == "T":
        return 3
    return 1 if tags.get("ISPIN") == "2" else 0


def _count_values(fh: TextIO, n: int) -> int:
    """Read whole lines until ``n`` values are seen (or the file ends); the number seen."""
    seen = 0
    while seen < n:
        line = fh.readline()
        if not line:
            break
        seen += len(line.split())
    return seen


def chgcar_problem(path: str | Path, magnetization: int = 0) -> str | None:
    """None if ``path`` is a complete CHGCAR with at least ``magnetization`` magnetization densities,
    else why it is not.

    Layout: comment, scale, three lattice vectors, (element names,) atom counts, (Selective
    dynamics,) Direct/Cartesian, one line per atom, a blank line, the grid NGX NGY NGZ, then
    NGX*NGY*NGZ values and (PAW) one "augmentation occupancies <atom> <n>" block of n values per
    atom. Each magnetization density follows as a line of per-atom moments, the grid line again,
    its values and its own augmentation occupancies.
    """
    path = Path(path)
    try:
        if path.stat().st_size == 0:
            return "empty"
        with open(path, encoding="utf-8", errors="replace") as fh:
            header = [fh.readline() for _ in range(7)]  # comment, scale, 3 lattice vectors, 2 more
            if not header[6]:
                return "header cut short"
            line6 = header[5].split()
            if line6 and line6[0].isdigit():  # VASP 4: atom counts, then the coordinate mode
                counts, mode = line6, header[6]
            else:  # VASP 5: element names, atom counts, then the coordinate mode
                counts, mode = header[6].split(), fh.readline()
            try:
                n_atoms = sum(int(c) for c in counts)
            except ValueError:
                return "no atom counts in the header"
            if mode.strip().lower().startswith("s"):  # Selective dynamics comes before Direct/Cartesian
                mode = fh.readline()
            if not mode.strip():
                return "header cut short"
            for _ in range(n_atoms):
                if not fh.readline():
                    return "positions cut short"
            grid_line = fh.readline()
            while grid_line and not grid_line.strip():
                grid_line = fh.readline()
            grid = grid_line.split()[:3]
            try:
                if len(grid) < 3:
                    raise ValueError
                n_points = 1
                for g in grid:
                    n_points *= int(g)
            except ValueError:
                return "no grid line"
            seen = _count_values(fh, n_points)
            if seen < n_points:
                return f"density cut short ({seen} of {n_points} values)"
            found = 0  # magnetization densities read
            line = fh.readline()
            while True:
                block = "density" if found == 0 else f"magnetization density {found}"
                while line.strip().lower().startswith("augmentation"):
                    words = line.split()
                    try:
                        atom, n = int(words[2]), int(words[3])
                    except (IndexError, ValueError):
                        return f"unreadable augmentation line after the {block}"
                    if _count_values(fh, n) < n:
                        return f"augmentation occupancies of the {block} cut short (atom {atom})"
                    line = fh.readline()
                while line and not line.strip():
                    line = fh.readline()
                if not line:
                    break
                # another density: a line of per-atom moments, then the grid line again
                while line and line.split()[:3] != grid:
                    line = fh.readline()
                if not line:
                    return f"magnetization density {found + 1} cut short (no grid line)"
                seen = _count_values(fh, n_points)
                if seen < n_points:
                    return f"magnetization density {found + 1} cut short ({seen} of {n_points} values)"
                found += 1
                line = fh.readline()
        if found < magnetization:
            return (f"no magnetization density (the INCAR implies {magnetization})" if found == 0
                    else f"{found} of {magnetization} magnetization densities")
        with open(path, "rb") as fh:
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                return "last line cut short"
    except OSError as exc:
        return f"unreadable ({exc.strerror or exc})"
    return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (1, 2):
        print("usage: python -m spinlabs.vasp.restart <CHGCAR> [<INCAR>]")
        return 2
    if len(args) == 2:
        try:
            magnetization = magnetization_blocks(args[1])
        except OSError as exc:
            print(f"INCAR unreadable ({exc.strerror or exc}): {Path(args[1]).expanduser().resolve()}")
            return 1
    else:
        magnetization = 0
    problem = chgcar_problem(args[0], magnetization)
    print("complete" if problem is None else problem)
    return 0 if problem is None else 1


if __name__ == "__main__":
    sys.exit(main())
