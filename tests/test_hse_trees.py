"""HSE06 folders beside the PBE ones: ZFS_<label>_HSE, <label>_HSE tree bases, convergence_test_<label>_HSE,
built by spinlabs init zfs / pert / convergence --hse."""

import re
from pathlib import Path

import numpy as np
import pytest

from spinlabs.cli import main
from spinlabs.methods import (
    basis_dir,
    convergence_dir,
    ground_state_dir,
    is_ground_state_dir,
    is_hse_folder,
    method_from_path,
    method_of_folder,
)
from spinlabs.vasp.hse import hse_incar
from test_decont import ZFS_INCAR  # a decont-ready ZFS INCAR (NV occupations)


def _tag(text, tag):
    found = re.findall(rf"^\s*{tag}\s*=\s*(.+?)\s*(?:[!#].*)?$", text, re.M)
    return found[-1] if found else None


def test_hse_folder_names_and_their_recognition(tmp_path):
    assert [ground_state_dir(tmp_path, m, hse=True).name for m in ("all", "unpaired", "decont")] == [
        "ZFS_AO_HSE", "ZFS_UO_HSE", "ZFS_FD_HSE"]
    assert [convergence_dir(tmp_path, m, hse=True).name for m in ("all", "unpaired", "decont")] == [
        "convergence_test_AO_HSE", "convergence_test_UO_HSE", "convergence_test_FD_HSE"]
    assert [basis_dir(tmp_path, m, hse=True).name for m in ("all", "unpaired", "decont")] == [
        "AO_HSE", "UO_HSE", "FD_HSE"]
    assert ground_state_dir(tmp_path, "all").name == "ZFS_AO"  # PBE unchanged
    for name, method in (("ZFS_FD_HSE", "full_decont"), ("FD_HSE", "full_decont"), ("convergence_test_UO_HSE", "UO"),
                         ("AO_HSE", "AO"), ("ZFS_AO", "AO")):
        assert method_of_folder(name) == method, name
    for path, method in (("NV_64/ZFS_FD_HSE/OUTCAR", "full_decont"), ("NV_64/first_order/pert_0.05/AO_HSE", "AO"),
                         ("NV_64/convergence_test_FD_HSE", "full_decont"), ("NV_64/second_order/pert_0.05/UO_HSE", "UO")):
        assert method_from_path(path) == method, path
    assert is_ground_state_dir("ZFS_UO_HSE") and is_hse_folder("FD_HSE") and not is_hse_folder("ZFS_AO")


@pytest.fixture
def defect(tmp_path, monkeypatch):
    """NV_64 with a 3-mode phonon file and no ground state yet (each test writes the ones it needs)."""
    from spinlabs.models import PhononSpectrum
    from spinlabs.parsers import save_phonon_npz

    monkeypatch.setattr("spinlabs.vasp.trees.resolve_sym_phonon", lambda out, phonon: phonon)
    d = tmp_path / "NV_64"
    (d / "data").mkdir(parents=True)
    save_phonon_npz(PhononSpectrum(
        frequencies_mev=np.array([10.0, 20.0, 30.0]), eigenvectors=np.ones((3, 1, 3)),
        atom_frac_coords=np.zeros((1, 3)), atom_symbols=["C"], atomic_masses=np.array([12.0]), lattice=np.eye(3),
        symmetries=["A1", "Ex", "A2"], original_indices=np.arange(3),
    ), d / "data" / "phonon_data.npz")
    return d


def _ground(defect: Path, name: str, incar: str) -> Path:
    g = defect / name
    g.mkdir()
    (g / "INCAR").write_text(incar)
    for f in ("POSCAR", "KPOINTS", "POTCAR"):
        (g / f).write_text(f + "\n")
    (g / "OUTCAR").write_text("Elapsed time (sec):   100.000\n")
    return g


def test_init_pert_hse_builds_the_hse_bases_from_the_hse_ground_states(defect):
    for name in ("ZFS_AO_HSE", "ZFS_UO_HSE"):
        _ground(defect, name, hse_incar(ZFS_INCAR))
    main(["init", "pert", str(defect), "--pert", "0.025", "--hse", "--array-jobs", "1", "--vasp-binary", "/bin/true"])
    trees = sorted(p.relative_to(defect).as_posix() for p in defect.glob("*/pert_*/*"))
    assert trees == ["first_order/pert_0.025/AO_HSE", "first_order/pert_0.025/UO_HSE",
                     "second_order/pert_0.025/AO_HSE", "second_order/pert_0.025/UO_HSE"]
    tree = defect / "first_order" / "pert_0.025" / "AO_HSE"
    assert _tag((tree / "input" / "INCAR").read_text(), "LHFCALC") == ".TRUE."
    assert _tag((tree / "run_perturbation_first_order.sh").read_text(), "KEEP_WAVECAR") == "${KEEP_WAVECAR:-1}"


def test_init_pert_hse_needs_hybrid_ground_states(defect):
    _ground(defect, "ZFS_AO_HSE", ZFS_INCAR)  # a PBE INCAR in the HSE folder
    with pytest.raises(SystemExit, match="not an HSE06 INCAR"):
        main(["init", "pert", str(defect), "--pert", "0.025", "--hse", "--method", "all"])
    with pytest.raises(SystemExit, match="ZFS_UO_HSE"):  # and every one the methods need must exist
        main(["init", "pert", str(defect), "--pert", "0.025", "--hse", "--method", "unpaired"])


def test_full_decont_hse_trees_read_zfs_fd_hse_and_build_no_pbe_ground_state(defect):
    _ground(defect, "ZFS_FD_HSE", hse_incar(ZFS_INCAR))
    main(["init", "pert", str(defect), "--pert", "0.025", "--hse", "--method", "decont", "--array-jobs", "1",
          "--conv-modes", "1", "--vasp-binary", "/bin/true"])
    tree = defect / "first_order" / "pert_0.025" / "FD_HSE"
    assert sorted(p.name for p in (tree / "input" / "sublevels").iterdir()) == ["ms_0_127", "ms_0_128", "ms_1"]
    assert _tag((tree / "input" / "INCAR").read_text(), "LHFCALC") == ".TRUE."
    assert (defect / "convergence_test_FD_HSE" / "run_convergence.sh").is_file()
    assert not (defect / "ZFS_full").exists() and not (defect / "ZFS_AO").exists()


def test_init_convergence_hse(defect):
    _ground(defect, "ZFS_AO_HSE", hse_incar(ZFS_INCAR))
    main(["init", "convergence", str(defect), "--steps", "0.05", "--modes", "1", "2", "-y", "--hse",
          "--method", "all"])
    assert [p.name for p in defect.glob("convergence_test_*")] == ["convergence_test_AO_HSE"]
    script = (defect / "convergence_test_AO_HSE" / "run_convergence.sh").read_text()
    assert 'MODES="1 2"' in script and 'PERTS="0.05"' in script
    assert _tag(script, "KEEP_WAVECAR") == "${KEEP_WAVECAR:-1}"


def test_init_pert_without_hse_is_the_pbe_tree(defect):
    for name in ("ZFS_AO", "ZFS_UO"):
        _ground(defect, name, ZFS_INCAR)
    main(["init", "pert", str(defect), "--pert", "0.025", "--method", "unpaired", "--array-jobs", "1"])
    assert sorted(p.relative_to(defect).as_posix() for p in defect.glob("*/pert_*/*")) == [
        "first_order/pert_0.025/UO", "second_order/pert_0.025/UO"]


def test_hse_runs_are_checked_against_their_hse_ground_state(tmp_path):
    from spinlabs.vasp.run_checks import reference_outcar

    defect = tmp_path / "NV_64"
    for name in ("ZFS_AO", "ZFS_AO_HSE"):
        (defect / name).mkdir(parents=True)
        (defect / name / "OUTCAR").write_text("x\n")
    run = defect / "first_order" / "pert_0.05" / "AO_HSE" / "runs" / "1"
    run.mkdir(parents=True)
    assert reference_outcar(run) == (defect / "ZFS_AO_HSE" / "OUTCAR").resolve()
    conv = defect / "convergence_test_AO_HSE" / "runs" / "1_pert_0.05"
    conv.mkdir(parents=True)
    assert reference_outcar(conv) == (defect / "ZFS_AO_HSE" / "OUTCAR").resolve()
    pbe = defect / "first_order" / "pert_0.05" / "AO" / "runs" / "1"
    pbe.mkdir(parents=True)
    assert reference_outcar(pbe) == (defect / "ZFS_AO" / "OUTCAR").resolve()


def test_the_full_decont_ground_state_of_an_hse_tree_is_zfs_fd_hse(tmp_path):
    from spinlabs.vasp.trees import decont_ground_state

    defect = tmp_path / "NV_64"
    for name in ("ZFS_AO", "ZFS_full", "ZFS_FD_HSE"):
        (defect / name).mkdir(parents=True)
    trees = {"convergence_test_FD": "ZFS_full", "second_order/pert_0.05/FD": "ZFS_full",
             "convergence_test_FD_HSE": "ZFS_FD_HSE", "second_order/pert_0.05/FD_HSE": "ZFS_FD_HSE"}
    for tree, ground in trees.items():
        (defect / tree).mkdir(parents=True)
        assert decont_ground_state(defect / tree) == (defect / ground).resolve(), tree


def test_an_hse06_tree_takes_its_binary_from_hse06_trees_only(tmp_path):
    from spinlabs.vasp.trees import defect_vasp_binary

    defect = tmp_path / "NV_64"
    for tree, binary in (("AO", "/bin/vasp_std"), ("AO_HSE", "/bin/vasp_gam")):  # AO sorts first
        folder = defect / "first_order" / "pert_0.05" / tree
        folder.mkdir(parents=True)
        (folder / "run_perturbation_first_order.sh").write_text(f"#!/bin/sh\nbinary={binary}\n")
    assert defect_vasp_binary(defect) == Path("/bin/vasp_std")
    assert defect_vasp_binary(defect, hse=True) == Path("/bin/vasp_gam")
    (defect / "first_order" / "pert_0.05" / "AO_HSE" / "run_perturbation_first_order.sh").unlink()
    assert defect_vasp_binary(defect, hse=True) is None  # never the PBE tree's binary


@pytest.mark.parametrize(("folder", "method"), [("ZFS_AO_HSE", "AO"), ("ZFS_UO_HSE", "UO"), ("ZFS_UO", "UO"),
                                                ("ZFS_occup", "UO")])
def test_calc_knows_the_method_of_every_ground_state_folder(tmp_path, folder, method):
    from spinlabs.zfs_calc import _FOLDER_METHODS

    assert _FOLDER_METHODS[folder] == method
