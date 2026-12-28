"""The latest version of a setup is the latest dated folder, not the last registered one."""
import sqlite3

from spinlabs import registry


def _db(tmp_path, paths):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, path TEXT, kind TEXT, defect TEXT, cell_size INT, "
                 "calc_method TEXT, pert_order TEXT, pert_scale REAL, sha256 TEXT, registered_at TEXT, "
                 "spin_sublevel TEXT, functional TEXT)")
    for p in paths:  # registered in this order: ids follow it
        f = tmp_path / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"")
        conn.execute("INSERT INTO files (path, kind, defect, cell_size, calc_method, pert_order, pert_scale) "
                     "VALUES (?, 'packaged_zfs', 'NV', 64, 'all_bands', '[1, 2]', 0.1)", (str(f),))
    return conn


def test_folder_date_beats_registration_order(tmp_path):
    names = [f"NV_64/pert_0.1/all_bands/{d}/NV_64_raw_zfs_data_all_bands_12d.npz"
             for d in ("20261029", "20261016", "20261021")]  # the newest registered first
    conn = _db(tmp_path, names)
    (latest,) = registry.find_packaged(conn, defect="NV", cell_size=64, pert_scale=0.1, latest=True)
    assert registry.folder_date(latest) == "20261029"


def test_gui_versions_newest_first(tmp_path):
    from spinlabs.gui import production as P

    names = [f"NV_64/pert_0.1/all_bands/{d}/NV_64_raw_zfs_data_all_bands_12d.npz"
             for d in ("20261029", "20261016", "20261021")]
    conn = _db(tmp_path, names)
    (versions,) = P.production_setups(P.production_packages(conn)).values()
    assert [p.date for p in versions] == ["20261029", "20261021", "20261016"]
