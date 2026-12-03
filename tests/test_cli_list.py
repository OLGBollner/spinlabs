"""``spinlabs list``: the latest packages and runs per configuration, and what is out of date."""

import os

from spinlabs.cli import main
from spinlabs.registry import ensure_db, finish_run, register_file, register_run


def _package(conn, tmp_path, date: str, orders=(1, 2), functional=None):
    basis = "all_bands_HSE" if functional else "all_bands"
    path = tmp_path / "data" / "NV_512" / "pert_0.025" / basis / date / "NV_512_raw_zfs_data_all_bands_12d.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    register_file(conn, path, "packaged_zfs", defect="NV", cell_size=512, calc_method="all_bands",
                  pert_order=list(orders), pert_scale=0.025, functional=functional)
    return path


def _run(conn, tmp_path, name: str, package, started: str):
    run_dir = tmp_path / "runs" / "NV_512" / "pert_0.025" / package.parent.parent.name / name
    run_dir.mkdir(parents=True)
    run_id = register_run(conn, run_dir=run_dir, zfs_files=[str(package)], defect="NV", cell=512,
                          method="all_bands", order=[1, 2], pert=0.025, git_hash="abc1234")
    finish_run(conn, run_id, "done")
    conn.execute("UPDATE runs SET started_at = ? WHERE id = ?", (started, run_id))
    conn.commit()
    return run_dir


def test_run_from_an_older_package_is_marked(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    conn = ensure_db()
    old = _package(conn, tmp_path, "20261015")
    _run(conn, tmp_path, "20261015_120000", old, "2026-10-15T10:00:00+00:00")
    _package(conn, tmp_path, "20261016")
    main(["list", "--runs"])
    out = capsys.readouterr().out
    assert "OLDER package" in out and "1 run(s) analysed an older package" in out


def test_default_lists_packages_and_runs(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    conn = ensure_db()
    pkg = _package(conn, tmp_path, "20261016")
    os.utime(pkg, (1_760_000_000, 1_760_000_000))
    _run(conn, tmp_path, "20261016_100000", pkg, "2026-10-16T08:00:00+00:00")
    main(["list"])
    out = capsys.readouterr().out
    for title in ("Packaged data", "Runs (latest"):
        assert title in out
    assert "Plots of the latest runs" not in out
    assert "newest package" in out and "data/NV_512/pert_0.025/all_bands/20261016" in out


def test_unregistered_package_on_disk_is_reported(tmp_path, capsys, monkeypatch):
    from spinlabs.registry import unregistered_packages

    monkeypatch.chdir(tmp_path)
    conn = ensure_db()
    _package(conn, tmp_path, "20261020")
    copied = tmp_path / "data" / "NV_512" / "pert_0.025" / "all_bands" / "20261021" / "NV_512_raw_zfs_data_all_bands_12d.npz"
    copied.parent.mkdir(parents=True)
    copied.write_bytes(b"x")  # copied in, never registered
    assert unregistered_packages(conn) == [copied]
    main(["list", "--package"])
    out = capsys.readouterr().out
    assert "1 packaged file(s) on disk are not in the registry" in out
    assert f"spinlabs package --register-only {tmp_path / 'data' / 'NV_512'}" in out
    main(["list", "--package", "--defect", "ClV"])
    assert "not in the registry" not in capsys.readouterr().out


def test_hse06_packages_and_runs_are_listed_apart_from_pbe(tmp_path, capsys, monkeypatch):
    from spinlabs.registry import ANY_FUNCTIONAL, find_runs

    monkeypatch.chdir(tmp_path)
    conn = ensure_db()
    pbe = _package(conn, tmp_path, "20261015")
    hse = _package(conn, tmp_path, "20261016", functional="HSE06")  # newer: must not count as a PBE version
    pbe_run = _run(conn, tmp_path, "20261015_120000", pbe, "2026-10-15T10:00:00+00:00")
    hse_run = _run(conn, tmp_path, "20261016_120000", hse, "2026-10-16T10:00:00+00:00")
    assert find_runs(conn, latest=True) == [pbe_run]
    assert find_runs(conn, latest=True, functional="HSE06") == [hse_run]
    assert sorted(find_runs(conn, latest=True, functional=ANY_FUNCTIONAL)) == sorted([pbe_run, hse_run])
    main(["list"])
    out = capsys.readouterr().out
    rows = [line.split() for line in out.splitlines() if line.strip().startswith("NV_512")]
    packages, runs = rows[:2], rows[2:]
    assert sorted(r[1:3] for r in packages) == [["AO", "0.025"], ["AO", "HSE06"]]
    assert all("older" not in " ".join(r) for r in packages) and "OLDER" not in out  # one version each
    assert sorted(r[1:3] for r in runs) == [["AO", "0.025"], ["AO", "HSE06"]]
    assert out.count("newest package") == 2
