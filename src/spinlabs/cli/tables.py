"""CLI subcommands for generating LaTeX tables from the registry."""

import argparse
import sys

from spinlabs.methods import CLI_CHOICES, normalize_calc_method
from spinlabs.cli import add_verbosity_args
from spinlabs.logging_utils import get_logger
from spinlabs.registry import ensure_db, parse_orders
from spinlabs.tables import collect_t1_rows, format_t1_table
from spinlabs.utils import resolve_path

LOGGER = get_logger(__name__)


def build_table_parser(subparsers: argparse._SubParsersAction) -> None:  # noqa: SLF001
    """Add the ``table`` subcommands to a subparsers object."""
    t1 = subparsers.add_parser(
        "t1",
        help="LaTeX table of the latest T1 per defect, method and pert-scale for each initial spin state",
    )
    _add_run_filter_args(t1)
    pert = t1.add_mutually_exclusive_group()
    pert.add_argument(
        "--pert-column", dest="show_pert", action="store_true", default=None,
        help="Always add a perturbation-scale column (default: only when the table spans several scales)",
    )
    pert.add_argument("--no-pert-column", dest="show_pert", action="store_false", help="Never add the perturbation-scale column")
    t1.add_argument("--label", default="tab:t1", help="LaTeX \\label (default: tab:t1)")
    _add_output_args(t1)
    t1.set_defaults(func=_run_t1)


def _add_run_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--temperature", type=float, default=300.0, help="Temperature in K to read T1 at (default: 300)")
    parser.add_argument("--defect", nargs="+", help="Only these defect(s) (e.g. NV ClV)")
    parser.add_argument("--cell-size", nargs="+", type=int, help="Only these supercell size(s) (e.g. 64 512)")
    parser.add_argument(
        "--method",
        nargs="+",
        choices=CLI_CHOICES,
        help="Only all/AO (all orbitals), unpaired/UO (unpaired orbitals) and/or decont (full decontamination) runs",
    )
    parser.add_argument(
        "--order", nargs="+", type=int, choices=[1, 2, 12], help="Only runs containing these perturbation orders"
    )
    parser.add_argument("--pert-scale", nargs="+", type=float, help="Only these perturbation scale(s) (e.g. 0.1 0.025)")


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-r", "--output-root", type=resolve_path, default="runs",
        help="Root folder holding run directories (default: runs); used to resolve runs stored from another host",
    )
    parser.add_argument("-o", "--output", type=resolve_path, help="Write the table to this .tex file (default: print to stdout)")
    add_verbosity_args(parser)


_METHODS = {name: normalize_calc_method(name) for name in CLI_CHOICES}  # --method value -> calc_method


def _filters(args: argparse.Namespace) -> list[tuple[str, object]]:
    # One filter per value; find_runs ORs repeated fields.
    out: list[tuple[str, object]] = []
    out += [("defect", d) for d in args.defect or []]
    out += [("cell", c) for c in args.cell_size or []]
    out += [("method", _METHODS[m]) for m in args.method or []]
    if args.order is not None:
        out.append(("order", parse_orders(args.order)))
    out += [("pert", p) for p in args.pert_scale or []]
    return out


def _run_t1(args: argparse.Namespace) -> None:
    rows = collect_t1_rows(ensure_db(), args.temperature, _filters(args), output_root=args.output_root)
    if not rows:
        raise SystemExit("error: no completed runs with T1 data in the registry match the filters")
    _write(args, format_t1_table(rows, args.temperature, label=args.label, show_pert=args.show_pert))


def _write(args: argparse.Namespace, tex: str) -> None:
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(tex)
        LOGGER.info(f"saved table: {args.output}")
    else:
        sys.stdout.write(tex)
