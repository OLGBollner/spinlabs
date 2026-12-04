"""Whether a run's own CHGCAR is complete enough to restart from (spinlabs.vasp.restart)."""

import pytest

from spinlabs.vasp.restart import chgcar_problem, magnetization_blocks, main

HEADER_VASP5 = """NV test
1.0
 3.5 0.0 0.0
 0.0 3.5 0.0
 0.0 0.0 3.5
 C N
 1 1
Direct
 0.0 0.0 0.0
 0.5 0.5 0.5

 2 2 3
"""
VALUES = " 0.1 0.2 0.3 0.4 0.5\n 0.6 0.7 0.8 0.9 1.0\n 1.1 1.2\n"  # 2 * 2 * 3 = 12 values
AUG = (  # PAW augmentation occupancies, one block per atom
    "augmentation occupancies   1   6\n 0.1 0.2 0.3 0.4 0.5\n 0.6\n"
    "augmentation occupancies   2   3\n 0.1 0.2 0.3\n"
)
MAGNETIZATION = " 1.0 1.0\n 2 2 3\n" + VALUES + AUG  # per-atom moments, the grid again, values
SPIN = HEADER_VASP5 + VALUES + AUG + MAGNETIZATION  # an ISPIN = 2 CHGCAR


def _write(tmp_path, text):
    path = tmp_path / "CHGCAR"
    path.write_text(text)
    return path


def test_a_complete_chgcar_is_usable(tmp_path):
    assert chgcar_problem(_write(tmp_path, HEADER_VASP5 + VALUES + AUG)) is None
    assert chgcar_problem(_write(tmp_path, SPIN), magnetization=1) is None
    noncollinear = HEADER_VASP5 + VALUES + AUG + 3 * MAGNETIZATION
    assert chgcar_problem(_write(tmp_path, noncollinear), magnetization=3) is None


def test_vasp4_header_and_selective_dynamics(tmp_path):
    vasp4 = HEADER_VASP5.replace(" C N\n", "").replace("Direct\n", "Selective dynamics\nDirect\n")
    assert chgcar_problem(_write(tmp_path, vasp4 + VALUES)) is None


@pytest.mark.parametrize(
    "text, problem",
    [
        ("", "empty"),
        ("NV test\n1.0\n", "header cut short"),
        (HEADER_VASP5.split(" 0.0 0.0 0.0")[0], "positions cut short"),
        (HEADER_VASP5.replace(" 2 2 3\n", ""), "no grid line"),
        (HEADER_VASP5 + " 0.1 0.2 0.3\n", "density cut short (3 of 12 values)"),
        (HEADER_VASP5 + VALUES + AUG.split(" 0.6")[0], "augmentation occupancies of the density cut short (atom 1)"),
        (HEADER_VASP5 + VALUES + "augmentation occupancies\n", "unreadable augmentation line after the density"),
        (HEADER_VASP5 + VALUES + AUG + " 1.0 1.0\n", "magnetization density 1 cut short (no grid line)"),
        (HEADER_VASP5 + VALUES + AUG + " 1.0 1.0\n 2 2 3\n 0.1\n",
         "magnetization density 1 cut short (1 of 12 values)"),
        (SPIN[: -len(" 0.1 0.2 0.3\n")], "augmentation occupancies of the magnetization density 1 cut short (atom 2)"),
        (SPIN[:-2], "last line cut short"),  # every value counted, the last one cut mid-number
    ],
)
def test_incomplete_chgcars_say_why(tmp_path, text, problem):
    assert chgcar_problem(_write(tmp_path, text), magnetization=1) == problem


def test_a_spin_polarized_run_needs_its_magnetization(tmp_path):
    """A file that ends after its total density looks whole; only the INCAR says a block is missing."""
    total_only = _write(tmp_path, HEADER_VASP5 + VALUES + AUG)
    assert chgcar_problem(total_only, magnetization=1) == "no magnetization density (the INCAR implies 1)"
    assert chgcar_problem(_write(tmp_path, SPIN), magnetization=3) == "1 of 3 magnetization densities"


@pytest.mark.parametrize(
    "incar, blocks",
    [
        ("ENCUT = 600\n", 0),
        ("ISPIN = 1\n", 0),
        ("ISPIN = 2  # spin-polarized\n", 1),
        ("ISPIN = 2; LSORBIT = .TRUE.\n", 3),
        ("LNONCOLLINEAR = T\n", 3),
    ],
)
def test_magnetization_blocks_from_the_incar(tmp_path, incar, blocks):
    path = tmp_path / "INCAR"
    path.write_text(incar)
    assert magnetization_blocks(path) == blocks


def test_cli_exit_codes(tmp_path, capsys):
    assert main([str(_write(tmp_path, HEADER_VASP5 + VALUES))]) == 0
    assert capsys.readouterr().out.strip() == "complete"
    assert main([str(tmp_path / "missing")]) == 1
    assert "unreadable" in capsys.readouterr().out
    incar = tmp_path / "INCAR"
    incar.write_text("ISPIN = 2\n")
    assert main([str(_write(tmp_path, HEADER_VASP5 + VALUES + AUG)), str(incar)]) == 1
    assert capsys.readouterr().out.strip() == "no magnetization density (the INCAR implies 1)"
    assert main([str(_write(tmp_path, SPIN)), str(incar)]) == 0
    capsys.readouterr()
    assert main([str(_write(tmp_path, SPIN)), str(tmp_path / "no_INCAR")]) == 1
    assert capsys.readouterr().out.startswith("INCAR unreadable")
