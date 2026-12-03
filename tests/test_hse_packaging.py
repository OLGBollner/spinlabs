"""HSE06 packaging: the <...>_HSE trees, ground states and convergence folders are packaged and registered apart from
the PBE ones, and registry lookups return PBE unless asked for HSE06."""

import argparse
import sqlite3
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from spinlabs.cli.package import _run, _run_conv
from spinlabs.models import PerturbationEntry, RawZFSData, ZFSTensor
from spinlabs.vasp.hse import hse_incar
from test_cli_package import _outcar, _registry

TODAY = date.today().strftime("%Y%m%d")


def _raw(order=1, hse=False, **_kw):
    entry = PerturbationEntry(order=order, mode_indices=(0,) * order, amplitude=(0.025, 0.025 if order == 2 else 0.0),
                              zfs_tensor=ZFSTensor(matrix=np.zeros((3, 3))))
    key = (0, 0) if order == 2 else 0
    return RawZFSData(defect="NV", cell_size=512, pert_scale=0.025, calc_method="AO", order=order,
                      first_order={key: entry} if order == 1 else {}, second_order={key: entry} if order == 2 else {},
                      functional="HSE06" if hse else None)


def _args(tmp_path, functional=None):
    return argparse.Namespace(defect_folder=[tmp_path / "NV_512"], orders="first,second", pert=None, method=["all"],
                              output_root=tmp_path / "data", scan=False, yes=True, functional=functional)


def _trees(tmp_path, hse_incar_text=None):
    """NV_512 with PBE (AO) and HSE06 (AO_HSE) trees at pert_0.025 and both ground states."""
    defect = tmp_path / "NV_512"
    for basis, incar in (("AO", "ENCUT = 520\n"), ("AO_HSE", hse_incar_text or hse_incar("ENCUT = 520\n"))):
        for order in ("first", "second"):
            inp = defect / f"{order}_order" / "pert_0.025" / basis / "input"
            inp.mkdir(parents=True)
            (inp / "INCAR").write_text(incar)
    for ground, incar in (("ZFS_AO", "ENCUT = 520\n"), ("ZFS_AO_HSE", hse_incar("ENCUT = 520\n"))):
        (defect / ground).mkdir()
        (defect / ground / "INCAR").write_text(incar)
    return defect


def _parse(**kw):
    return _raw(order=kw["order"], hse=kw.get("hse", False))


def test_raw_zfs_data_keeps_its_functional(tmp_path):
    hse = _raw(hse=True)
    assert hse.functional == "HSE06" and hse.is_hse and _raw().functional == "PBE"
    assert hse._default_name() == "NV_512_raw_zfs_data_AO_HSE_1d.npz"
    loaded = RawZFSData.load(hse.save(tmp_path / hse._default_name()))
    assert loaded.functional == "HSE06"
    with pytest.raises(ValueError, match="PBE and HSE06"):
        _raw().combine(_raw(order=2, hse=True))


def test_parser_reads_the_hse_tree_and_ground_state(tmp_path):
    from spinlabs.parsers import parse_zfs_simulation_dataset

    defect = tmp_path / "NV_512"
    _outcar(defect / "ZFS_AO" / "OUTCAR", (1.0, 1.0, 2.0))
    _outcar(defect / "ZFS_AO_HSE" / "OUTCAR", (1.0, 1.0, 7.0))
    sim = defect / "first_order" / "pert_0.025"
    (sim / "AO_HSE" / "runs").mkdir(parents=True)
    raw = parse_zfs_simulation_dataset(sim, order=1, calc_method="AO", hse=True)
    assert raw.functional == "HSE06" and np.isclose(raw.ground_state_zfs.to_unit("MHz").matrix[2, 2], 7.0)
    assert raw.metadata["sim_path"] == str(sim)


def test_pbe_and_hse_trees_are_packaged_and_registered_apart(tmp_path, monkeypatch):
    _trees(tmp_path)
    db = _registry(monkeypatch, tmp_path)
    with patch("spinlabs.cli.package.parse_zfs_simulation_dataset", side_effect=_parse):
        _run(_args(tmp_path))
    pert = tmp_path / "data" / "NV_512" / "pert_0.025"
    assert sorted(p.relative_to(pert).as_posix() for p in pert.rglob("*.npz")) == [
        f"AO/{TODAY}/NV_512_raw_zfs_data_AO_12d.npz", f"AO_HSE/{TODAY}/NV_512_raw_zfs_data_AO_HSE_12d.npz"]
    assert RawZFSData.load(next(pert.glob("AO_HSE/*/*.npz"))).functional == "HSE06"
    rows = sqlite3.connect(db).execute("SELECT calc_method, functional FROM files ORDER BY path").fetchall()
    assert rows == [("AO", "PBE"), ("AO", "HSE06")]

    from spinlabs.registry import ANY_FUNCTIONAL, ensure_db, find_packaged

    conn = ensure_db()
    assert [p.parent.parent.name for p in find_packaged(conn, defect="NV", latest=True)] == ["AO"]  # PBE by default
    assert [p.parent.parent.name for p in find_packaged(conn, defect="NV", functional="hse")] == ["AO_HSE"]
    assert len(find_packaged(conn, defect="NV", latest=True, functional=ANY_FUNCTIONAL)) == 2  # one of each


@pytest.mark.parametrize("functional, folder", [("pbe", "AO"), ("hse", "AO_HSE")])
def test_functional_option_packages_one_of_the_two(tmp_path, monkeypatch, functional, folder):
    _trees(tmp_path)
    _registry(monkeypatch, tmp_path)
    with patch("spinlabs.cli.package.parse_zfs_simulation_dataset", side_effect=_parse):
        _run(_args(tmp_path, functional=functional))
    assert [p.parent.parent.name for p in (tmp_path / "data").rglob("*.npz")] == [folder]


def test_the_pbe_scan_skips_pert_folders_with_only_an_hse_tree(tmp_path, monkeypatch, caplog):
    defect = _trees(tmp_path)
    for order in ("first", "second"):  # pert_0.1 holds only HSE06 trees
        inp = defect / f"{order}_order" / "pert_0.1" / "AO_HSE" / "input"
        inp.mkdir(parents=True)
        (inp / "INCAR").write_text(hse_incar("ENCUT = 520\n"))
    _registry(monkeypatch, tmp_path)
    with patch("spinlabs.cli.package.parse_zfs_simulation_dataset", side_effect=_parse):
        _run(_args(tmp_path))
    assert "AO first order: 1 perturbation scale(s) 0.025" in caplog.text  # PBE: pert_0.025 only
    assert "AO HSE06 first order: 2 perturbation scale(s) 0.025 0.1" in caplog.text
    assert not [r for r in caplog.records if r.levelname == "WARNING" and "0.1" in r.getMessage()]  # no PBE pert 0.1


def test_an_hse_tree_with_a_pbe_incar_is_not_packaged(tmp_path, monkeypatch, caplog):
    _trees(tmp_path, hse_incar_text="ENCUT = 520\n")  # AO_HSE trees without the hybrid tags
    _registry(monkeypatch, tmp_path)
    with patch("spinlabs.cli.package.parse_zfs_simulation_dataset", side_effect=_parse):
        _run(_args(tmp_path, functional="hse"))
    assert not list((tmp_path / "data").rglob("*.npz"))
    assert "PBE (no LHFCALC) INCAR in an HSE06 folder" in caplog.text


def _conv(tmp_path, name):
    root = tmp_path / "NV_512" / name
    for p in (0.025, 0.05):
        _outcar(root / "runs" / f"0_pert_{p:g}" / "OUTCAR", (1.0, 1.0, 2.0))
    return root


def test_hse_convergence_folder_takes_its_hse_ground_state(tmp_path, monkeypatch):
    _conv(tmp_path, "convergence_test_AO_HSE")
    _outcar(tmp_path / "NV_512" / "ZFS_AO" / "OUTCAR", (1.0, 1.0, 4.0))
    _outcar(tmp_path / "NV_512" / "ZFS_AO_HSE" / "OUTCAR", (1.0, 1.0, 6.0))
    db = _registry(monkeypatch, tmp_path)
    args = argparse.Namespace(defect_folder=tmp_path / "NV_512", output_root=tmp_path / "data",
                              ground_state=Path("__auto__"), yes=True, scan=False)
    _run_conv(args=args, defect_folder=tmp_path / "NV_512")
    out = next((tmp_path / "data").rglob("*_conv_test_AO_HSE.npz"))
    assert out.parent.parent.name == "AO_HSE"
    data = np.load(out, allow_pickle=True)
    assert np.isclose(data["d0"][2, 2], 6.0)  # d0 from ZFS_AO_HSE, not ZFS_AO
    import json

    assert json.loads(str(data["metadata"]))["functional"] == "HSE06"
    assert sqlite3.connect(db).execute("SELECT calc_method, functional FROM files").fetchall() == [("AO", "HSE06")]

    from spinlabs.registry import ensure_db, find_convergence

    assert find_convergence(ensure_db()) == [] and find_convergence(ensure_db(), functional="HSE06") == [out.resolve()]


def test_functional_option_selects_convergence_folders(tmp_path, monkeypatch):
    _conv(tmp_path, "convergence_test_AO_HSE")
    _registry(monkeypatch, tmp_path)
    args = argparse.Namespace(defect_folder=tmp_path / "NV_512", output_root=tmp_path / "data", ground_state=None,
                              yes=True, scan=False, functional="pbe")
    with pytest.raises(SystemExit, match="--functional pbe"):
        _run_conv(args=args, defect_folder=tmp_path / "NV_512")


def test_register_only_reads_the_functional(tmp_path, monkeypatch):
    db = _registry(monkeypatch, tmp_path)
    folder = tmp_path / "data" / "NV_512" / "pert_0.025" / "AO_HSE" / TODAY
    folder.mkdir(parents=True)
    raw = _raw(hse=True)
    raw.save(folder / raw._default_name())
    pbe_folder = folder.parent.parent / "AO"
    pbe_folder.mkdir()
    pbe = _raw()
    pbe.save(pbe_folder / pbe._default_name())
    _run(argparse.Namespace(register_only=tmp_path / "data"))
    rows = sqlite3.connect(db).execute("SELECT calc_method, functional FROM files ORDER BY path").fetchall()
    assert rows == [("AO", "PBE"), ("AO", "HSE06")]


@pytest.mark.parametrize("folder, hse", [("convergence_test_decont", False), ("convergence_test_FD_HSE", True)])
def test_the_ignored_ground_state_warning_names_the_folder_the_d0_is_read_from(tmp_path, monkeypatch, caplog, folder,
                                                                                hse):
    from spinlabs.cli.package import _scan_conv
    from spinlabs.methods import ground_state_dir

    defect = tmp_path / "NV_512"
    root = defect / folder
    (root / "input" / "sublevels" / "ms1").mkdir(parents=True)
    _registry(monkeypatch, tmp_path)
    args = argparse.Namespace(ground_state=tmp_path / "other" / "OUTCAR")
    try:
        _scan_conv(args, defect, root)
    except Exception:  # noqa: BLE001 -- no runs here; only the warning before the scan matters
        pass
    ground = ground_state_dir(defect, "full_decont", hse=hse)
    assert f"each sublevel's d0 is {ground}/<sublevel>/OUTCAR" in caplog.text
    assert ground.name == ("ZFS_FD_HSE" if hse else "ZFS_full")
