"""``spinlabs list``: what the latest packaged data and runs are, and when they were made.

One row per configuration (defect, cell, method, pert-scale), picked like every
``--latest`` query (most perturbation orders, then newest; ``registry.more_complete``).
Runs analysed from an older package than the newest one are marked so it is clear
what needs rerunning.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from spinlabs.cli import add_verbosity_args
from spinlabs.methods import FUNCTIONAL_PBE, normalize_calc_method
from spinlabs.registry import (
    ANY_FUNCTIONAL,
    _functional_clause,
    ensure_db,
    find_packaged,
    find_runs,
    method_names,
    package_info,
    run_functional,
    stored_orders,
    unregistered_packages,
    unregistered_warning,
)

def build_list_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--package", action="store_true", help="Latest packaged data per configuration")
    parser.add_argument("--runs", action="store_true", help="Latest completed run per configuration")
    parser.add_argument("--defect", nargs="+", help="Only these defect name(s) (e.g. NV ClV)")
    parser.add_argument("--cell-size", nargs="+", type=int, help="Only these supercell size(s)")
    add_verbosity_args(parser)
    parser.set_defaults(func=_run)


def _run(args: argparse.Namespace) -> None:
    conn = ensure_db()
    show_all = not (args.package or args.runs)
    sections = []
    if args.package or show_all:
        sections.append(package_table(conn, args.defect, args.cell_size))
    if args.runs or show_all:
        sections.append(runs_table(conn, args.defect, args.cell_size))
    print("\n\n".join(sections))


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #
def local_time(stamp: str | None) -> str:
    """Registry UTC timestamp as local 'YYYY-MM-DD HH:MM'."""
    if not stamp:
        return "?"
    try:
        return datetime.fromisoformat(stamp).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return stamp


def packaged_time(path, registered: str | None) -> str:
    """When a package was written: the file's mtime (registering again rewrites registered_at)."""
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return local_time(registered)


def _config(defect, cell, method, pert, functional=FUNCTIONAL_PBE) -> str:
    return f"{defect}_{cell}" if cell is not None else str(defect)


def _orders(raw) -> str:
    orders = sorted(stored_orders(raw))
    return "+".join(str(o) for o in orders) if orders else "?"


def _table(title: str, header: list[str], rows: list[list[str]], notes: list[str] = ()) -> str:
    if not rows:
        return f"{title}\n  (none)"
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    line = lambda cells: "  " + "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()  # noqa: E731
    out = [title, line(header), "  " + "  ".join("-" * w for w in widths)] + [line(r) for r in rows]
    return "\n".join(out + [f"  {n}" for n in notes])


def _sort_key(defect, cell, method, pert, functional=FUNCTIONAL_PBE):
    return (str(defect), cell or 0, str(method), functional != FUNCTIONAL_PBE, pert if pert is not None else -1.0)


def _method_text(method, functional) -> str:
    """The method column: the method, and a functional other than PBE (AO HSE06)."""
    return str(method) if functional == FUNCTIONAL_PBE else f"{method} {functional}"


def _wanted(defect, cell, defects, cells) -> bool:
    return (not defects or defect in defects) and (not cells or cell in cells)


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
def _latest_packages(conn) -> dict[tuple, tuple]:
    """(defect, cell, method, pert, functional) -> (path, orders, registered_at, n_versions) of the latest
    package. PBE and HSE06 packages are separate configurations (registry.find_packaged)."""
    latest = {}
    for path in find_packaged(conn, latest=True, functional=ANY_FUNCTIONAL):
        info = package_info(conn, path)
        if info is None:
            continue
        defect, cell, method, pert = info["defect"], info["cell_size"], info["calc_method"], info["pert_scale"]
        orders, registered = info["pert_order"], info["registered_at"]
        functional = info.get("functional") or FUNCTIONAL_PBE
        names = method_names(method)  # an all_bands and an AO package are versions of one configuration
        clause, values = _functional_clause(functional)  # an HSE06 package is no version of the PBE one
        same = (f"defect = ? AND cell_size = ? AND calc_method IN ({', '.join('?' * len(names))}) "
                f"AND pert_scale = ?{clause}")
        params = (defect, cell, *names, pert, *values)
        if info["kind"] == "packaged_zfs_sublevel":  # a full-decontamination set: count its folders
            n = len({Path(p).parent for (p,) in conn.execute(
                f"SELECT path FROM files WHERE kind = 'packaged_zfs_sublevel' AND {same}", params)})
        else:
            n = conn.execute(f"SELECT COUNT(*) FROM files WHERE kind = 'packaged_zfs' AND {same}", params).fetchone()[0]
        latest[(defect, cell, normalize_calc_method(method), pert, functional)] = (path, orders, registered, n)
    return latest


def package_table(conn, defects=None, cells=None) -> str:
    rows = []
    unregistered = [p for p in unregistered_packages(conn) if _wanted_path(p, defects, cells)]
    notes = ["!! " + unregistered_warning(unregistered)] if unregistered else []
    for key, (path, orders, registered, n) in sorted(_latest_packages(conn).items(), key=lambda kv: _sort_key(*kv[0])):
        defect, cell, method, pert, functional = key
        if not _wanted(defect, cell, defects, cells):
            continue
        rows.append([
            _config(*key), _method_text(method, functional), f"{pert:g}", _orders(orders),
            packaged_time(path, registered),
            str(n - 1) if n > 1 else "", _short(path),
        ])
    return _table(
        "Packaged data (latest per configuration)",
        ["defect", "method", "pert", "orders", "packaged", "older", "file"],
        rows,
        notes,
    )


def _wanted_path(path: Path, defects, cells) -> bool:
    """Whether a package file's <defect>_<cell> folder passes the --defect/--cell-size filters."""
    name = path.parents[3].name
    defect, _, cell = name.rpartition("_")
    return _wanted(defect, int(cell) if cell.isdigit() else None, defects, cells)


def _latest_runs(conn) -> dict[tuple, tuple]:
    """(defect, cell, method, pert, functional) -> (run_dir, orders, started_at, git_hash, zfs_files) of the
    latest run; a run has the functional of the packages it analysed (registry.run_functional)."""
    latest = {}
    for run_dir in find_runs(conn, latest=True, functional=ANY_FUNCTIONAL):
        row = conn.execute(
            'SELECT defect, cell, method, pert, "order", started_at, git_hash, zfs_files FROM runs '
            "WHERE run_dir = ? AND status = 'done' ORDER BY id DESC LIMIT 1",
            (str(run_dir),),
        ).fetchone()
        if row is None or row[0] is None:
            continue
        defect, cell, method, pert, *rest = row
        functional = run_functional(conn, rest[-1])
        latest[(defect, cell, normalize_calc_method(method), pert, functional)] = (run_dir, *rest)
    return latest


def runs_table(conn, defects=None, cells=None) -> str:
    packages = _latest_packages(conn)
    rows, stale = [], 0
    for key, (run_dir, orders, started, git_hash, zfs_files) in sorted(
        _latest_runs(conn).items(), key=lambda kv: _sort_key(*kv[0])
    ):
        defect, cell, method, pert, functional = key
        if not _wanted(defect, cell, defects, cells):
            continue
        used = set(json.loads(zfs_files)) if zfs_files else set()
        newest = packages.get(key)
        if newest is None:
            note = ""
        elif str(Path(newest[0]).resolve()) in {str(Path(p).resolve()) for p in used}:
            note = "newest package"
        else:
            note = f"OLDER package (newest {packaged_time(newest[0], newest[2])})"
            stale += 1
        rows.append([
            _config(*key), _method_text(method, functional), f"{pert:g}" if pert is not None else "?",
            _orders(orders),
            local_time(started), git_hash or "?", note, Path(run_dir).name,
        ])
    notes = [f"{stale} run(s) analysed an older package: rerun with spinlabs run --query"] if stale else []
    return _table(
        "Runs (latest per configuration)",
        ["defect", "method", "pert", "orders", "started", "git", "data", "run"],
        rows,
        notes,
    )


def _short(path) -> str:
    """Path relative to the working directory when it lies below it."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)
