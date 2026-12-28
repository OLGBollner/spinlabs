"""Packaging reads its run folders concurrently, each OUTCAR once, and builds only the CLI subcommand it runs.

The concurrent reads must give exactly what the one-at-a-time reads gave (same order, same values), and the
literal-header lookups of the OUTCAR parse the same matches as the regexes over the whole text.
"""

import sys

import numpy as np
import pytest

from spinlabs import parsers
from spinlabs.parsers import ENERGY_REGEX, ZFS_REGEX, energy_from_text, parse_perturbation_directory, zfs_from_text
from spinlabs.vasp import settings as vs

TABLE = """ Spin-spin contribution to zero-field splitting tensor (MHz)
 ---------------------------------------------------------------
      D_xx      D_yy      D_zz      D_xy      D_xz      D_yz
 ---------------------------------------------------------------
     {xx}     -4.2561828849     23.6918637241     -4.3290030458     -4.4414135546     -7.8527338262
 ---------------------------------------------------------------
"""


def _outcar(xx=-19.4386030670, energies=(-4315.1, -4315.29472715), tables=1, filler=2000):
    noise = "".join(f"  POTLOK:  cpu time    1.5623: real time    1.5624 line {i}\n" for i in range(filler))
    text = noise
    for e in energies:
        text += f"  free  energy   TOTEN  =     {e:.8f} eV\n" + noise
    for k in range(tables):
        text += TABLE.format(xx=f"{xx + k:.10f}") + noise
    return text


def _old_zfs(text):
    match = ZFS_REGEX.search(text)
    if not match:
        return None
    return [float(v) for v in match.group(1).split()[:6]]


def _old_energy(text):
    matches = ENERGY_REGEX.findall(text)
    return float(matches[-1]) if matches else None


@pytest.mark.parametrize("text", [
    _outcar(),
    _outcar(tables=2),  # the first table, as ZFS_REGEX.search
    _outcar(tables=0),
    _outcar(energies=()),
    _outcar(energies=(-1.0, -2.0, -3.0)),  # the last energy, as findall()[-1]
    # a header that does not complete the pattern, then a full one: search finds the second
    _outcar() .replace(TABLE.format(xx="-19.4386030670"),
                       " Spin-spin contribution to zero-field splitting tensor (MHz)\n broken\n"
                       + TABLE.format(xx="-19.4386030670"), 1),
    # the last TOTEN line malformed: the last well-formed one, as findall
    _outcar() + "  free  energy   TOTEN  =     ****** eV\n",
])
def test_literal_header_lookups_match_the_regexes_over_the_whole_text(text):
    zfs = zfs_from_text(text)
    old = _old_zfs(text)
    if old is None:
        assert zfs is None
    else:
        m = zfs.matrix
        assert [m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]] == old
    assert energy_from_text(text) == _old_energy(text)


def _tree(tmp_path, n=40):
    tree = tmp_path / "tree"
    for i in range(1, n + 1):
        run = tree / "runs" / str(i)
        run.mkdir(parents=True)
        nelm = 60 if i % 7 else 5  # some runs hit NELM
        (run / "INCAR").write_text(f"ENCUT = 600\nNELM = {nelm}\nEDIFF = 1E-6\nNCORE = {1 + i % 3}\n")
        steps = "".join(f"DAV:  {k}   -0.1E+01   0.{k}E-02   0.1E-01  100   0.1E+00\n" for k in range(1, 6))
        (run / "OSZICAR").write_text(steps + "   1 F= -.43E+04 E0= -.43E+04  d E =0.0\n")
        (run / "OUTCAR").write_text(_outcar(xx=-19.0 - i, filler=50))
    (tree / "runs" / "notes").mkdir()  # not a run folder: no INCAR, no OUTCAR
    (tree / "input").mkdir()
    (tree / "input" / "INCAR").write_text("ENCUT = 600\n")
    return tree


def test_tree_settings_is_the_same_with_one_thread_and_many(tmp_path, monkeypatch):
    tree = _tree(tmp_path)
    many = vs.tree_settings(tree)
    monkeypatch.setattr(vs, "READ_THREADS", 1)
    one = vs.tree_settings(tree)
    assert many == one
    assert many["n_runs"] == 40 and many["unconverged"] and many["runs"]["NCORE"] == {"1": 13, "2": 14, "3": 13}
    assert list(many["folders"]["NCORE"]["2"]) == sorted(many["folders"]["NCORE"]["2"], key=str)  # sorted order


def test_outcars_are_read_once_each_and_parsed_as_before(tmp_path, monkeypatch):
    tree = _tree(tmp_path)
    reads = []
    real = parsers._read_outcar
    monkeypatch.setattr(parsers, "_read_outcar", lambda path: reads.append(path) or real(path))
    got = parse_perturbation_directory(tree, order=1, amplitude=0.05)
    assert len(reads) == 40 and len(set(reads)) == 40
    assert sorted(got) == list(range(40))
    for i, entry in got.items():
        assert entry.zfs_tensor.matrix[0, 0] == pytest.approx(-19.0 - (i + 1))
        assert entry.energy == pytest.approx(-4315.29472715)
        assert entry.mode_indices == (i,) and entry.amplitude == 0.05


def test_a_named_subcommand_builds_only_its_parser(monkeypatch):
    from spinlabs import cli

    for name in [m for m in sys.modules if m.startswith("spinlabs.cli.plotting") or m == "matplotlib.pyplot"]:
        monkeypatch.delitem(sys.modules, name)
    parser = cli.build_parser("package")
    args = parser.parse_args(["package", "--register-only", "data"])
    assert args.domain == "package" and args.func.__module__ == "spinlabs.cli.package"
    assert "spinlabs.cli.plotting" not in sys.modules  # spinlabs package does not import the plotting commands
    with pytest.raises(SystemExit):  # the others are listed but not built
        parser.parse_args(["plot", "t1"])
    full = cli.build_parser()  # no command: everything, as before
    assert full.parse_args(["package", "--register-only", "data"]).domain == "package"
    assert {c[0] for c in cli.COMMANDS} == {"plot", "gui", "run", "list", "package", "init", "calc", "update",
                                            "symmetrize"}


def test_main_picks_the_subcommand_after_options(monkeypatch):
    from spinlabs import cli

    built = []
    real = cli.build_parser
    monkeypatch.setattr(cli, "build_parser", lambda only=None: built.append(only) or real(only))
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    with pytest.raises(SystemExit):
        cli.main(["nonsense"])
    assert built == [None, None]
