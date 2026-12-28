#!/usr/bin/env python3
"""fix_phonon_paths.py -- one-off: put Cells/ into the phonon path of older run scripts.

The defect folders moved from <project>/<defect>/ to <project>/Cells/<defect>/, but run scripts written before the
move still say PHONON_PATH=<project>/<defect>/data/<phonon>.npz, so packaging their runs fails. This rewrites that
line of each run_*.sh below the given folders (default: the Cells folder) to <project>/Cells/<defect>/data/...,
whether it is written PHONON_PATH=... or PHONON_PATH=${PHONON_PATH:-...}. Only the PHONON_PATH line changes:
SPINLABS_REPO, the conda env and every other path stay as they are.

A line is only rewritten if the new phonon file exists (otherwise it is reported and left alone), and a path that
already goes through Cells/ is passed over. Without --apply nothing is written: each change is printed as
old -> new. With --apply each changed script is first copied to <script>.pre-cells (an existing copy is kept).
The run_*.sh.bak copies the verify script makes are not touched.

Usage (on the cluster; runs on the system python3, 3.6, too):
    python fix_phonon_paths.py [folder ...]            # dry run
    python fix_phonon_paths.py [folder ...] --apply
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

PROJECT = Path("/cfs/klemming/projects/supr/adaq/obollner")
CELLS = PROJECT / "Cells"
# PHONON_PATH=<value> or PHONON_PATH=${PHONON_PATH:-<value>}; <value> ends at whitespace, a quote or the closing }
LINE = re.compile(r"^(?P<head>\s*(?:export\s+)?PHONON_PATH=[\"']?(?:\$\{PHONON_PATH:-)?)(?P<path>[^\s\"'}]+)", re.M)


def fixed(path):
    """The path with Cells/ after the project folder, or None if it needs no change (or is not under it)."""
    prefix = str(PROJECT) + "/"
    if not path.startswith(prefix):
        return None
    rest = path[len(prefix):]
    if rest.startswith("Cells/"):
        return None
    return prefix + "Cells/" + rest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="*", type=Path, default=[CELLS], help=f"folders to search (default {CELLS})")
    parser.add_argument("--apply", action="store_true", help="write the changes (default: only show them)")
    args = parser.parse_args(argv)

    changed, missing, scripts = 0, 0, 0
    for folder in args.folders:
        for script in sorted(folder.rglob("run_*.sh")):
            scripts += 1
            text = script.read_text()
            problems = []

            def swap(match):
                new = fixed(match["path"])
                if new is None:
                    return match[0]
                if not Path(new).is_file():
                    problems.append(new)
                    return match[0]
                print(f"{script}:\n    {match['path']}\n -> {new}")
                return match["head"] + new

            new_text = LINE.sub(swap, text)
            for new in problems:
                missing += 1
                print(f"{script}: NOT changed, no such file: {new}", file=sys.stderr)
            if new_text == text:
                continue
            changed += 1
            if args.apply:
                backup = script.with_name(script.name + ".pre-cells")
                if not backup.exists():
                    shutil.copy2(script, backup)
                script.write_text(new_text)
    verb = "changed" if args.apply else "would change (dry run; --apply writes)"
    print(f"\n{scripts} run scripts searched: {changed} {verb}, {missing} paths left alone (new file missing)")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
