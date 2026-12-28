"""Command line interface for spinlabs.

Each module in this package defines one CLI domain, e.g. plotting.
"""

import argparse

from spinlabs.logging_utils import configure_logging


QUERY_FUNCTIONALS = {"pbe": "PBE", "hse": "HSE06", "any": "any"}  # --functional -> registry functional


def add_functional_query_arg(parser) -> None:
    """``--functional pbe|hse|any`` for a registry query: which functional's data it finds (default PBE, never
    PBE and HSE06 mixed unless asked for with ``any``)."""
    parser.add_argument(
        "--functional", choices=tuple(QUERY_FUNCTIONALS), default="pbe",
        help="With --query: the PBE (default) or the HSE06 data, or both (any); PBE and HSE06 data of one "
        "configuration are separate datasets",
    )


def query_functional(args) -> str:
    """The registry functional (PBE, HSE06 or registry.ANY_FUNCTIONAL) of a parsed ``--functional``."""
    return QUERY_FUNCTIONALS[getattr(args, "functional", None) or "pbe"]


def add_verbosity_args(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``-v``/``-q`` console logging flags to a subcommand."""
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="also show debug output: how each step is done (per-mode fits, settings, ...)",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Show only warnings and errors")


# The subcommands: (name, help, module, builder, nested). A nested builder takes the subcommand's own subparsers
# (plot, init, calc); the others take its parser. Modules are imported only for the subcommand being built.
COMMANDS = (
    ("plot", "Plotting commands", "plotting", "build_plot_parser", True),
    ("gui", "Interactive convergence viewer (Tk)", "gui", "build_gui_parser", False),
    ("run", "Run the end-to-end analysis pipeline", "run", "build_run_parser", False),
    ("list", "When the latest packaged data and runs were made", "listing", "build_list_parser", False),
    ("package", "Package (or with --scan, only parse) raw ZFS simulation data into a single .npz", "package",
     "build_package_parser", False),
    ("init", "Set up a new defect: its folder tree and ground-state ZFS runs", "init", "build_init_parser", True),
    ("calc", "Compute results from VASP output: the ZFS of a run folder", "calc", "build_calc_parser", True),
    ("update", "Set INCAR tags consistently across every run under a folder", "update", "build_update_parser", False),
    ("symmetrize", "Symmetrize a phonon file (.yaml/.npz) and keep one mode per degenerate set", "symmetrize",
     "build_symmetrize_parser", False),
)


def build_parser(only: str | None = None) -> argparse.ArgumentParser:
    """The spinlabs argument parser. With ``only`` (a subcommand name) just that subcommand is built in full and
    the others are listed by name and help, so a command does not import every other command's modules (spinlabs
    package used to import matplotlib for spinlabs plot, seconds on a cold file system)."""
    import importlib

    parser = argparse.ArgumentParser(prog="spinlabs", description="SpinLabs command line tools")
    subparsers = parser.add_subparsers(dest="domain", required=True)
    for name, help_text, module, builder, nested in COMMANDS:
        sub = subparsers.add_parser(name, help=help_text)
        if only is not None and name != only:
            continue
        build = getattr(importlib.import_module(f"spinlabs.cli.{module}"), builder)
        build(sub.add_subparsers(dest="command", required=True) if nested else sub)
    return parser


def main(argv: list[str] | None = None) -> None:
    import sys

    first = next((a for a in (sys.argv[1:] if argv is None else argv) if not a.startswith("-")), None)
    parser = build_parser(first if first in {c[0] for c in COMMANDS} else None)
    args = parser.parse_args(argv)
    # Configure console logging once at the entry point so every subcommand
    # (including ones without their own flags, e.g. `plot`) gets sane levels.
    verbosity = getattr(args, "verbose", 0)
    quiet = getattr(args, "quiet", False)
    configure_logging(verbosity=verbosity, quiet=quiet)
    args.func(args)
