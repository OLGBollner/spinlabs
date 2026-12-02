"""Reading digitized experimental data (WebPlotDigitizer CSV export)."""

from pathlib import Path

import numpy as np
import pytest

from spinlabs.experimental import (
    ExperimentalSeries,
    load_experimental_data,
    read_experimental_csv,
    relaxation_series,
    t1_from_rates,
)

# A rates source: Omega and gamma in kHz on different temperature grids (placeholder values).
RATES = """K,kHz
omega,,gamma,
X,Y,X,Y
300,0.1,300,0.2
350,0.15,400,0.3
400,0.2,500,0.5
450,0.3,,
500,0.4,,
"""

# A relaxation source: shared units, three ragged, unsorted series (placeholder values).
RAGGED = """K,Hz
a,,b,,c,
X,Y,X,Y,X,Y
60,0.1,7,0.007,5,18
80,0.3,10,0.005,10,20
10,0.05,20,0.01,20,22
400,540,400,460,,
325,250,,,325,400
"""


def _write(tmp_path, text, name="Author_2000.csv"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_reads_ragged_unsorted_series_with_shared_units(tmp_path):
    series = read_experimental_csv(_write(tmp_path, RAGGED))
    assert [s.label for s in series] == ["a", "b", "c"]
    assert all(s.source == "Author_2000" and s.x_unit == "K" and s.y_unit == "Hz" for s in series)
    a, b, c = series
    np.testing.assert_allclose(a.x, [10, 60, 80, 325, 400])  # sorted by x
    np.testing.assert_allclose(a.y, [0.05, 0.1, 0.3, 250, 540])  # y follows its x
    assert len(b) == 4  # empty cells of the last row skipped
    np.testing.assert_allclose(c.x, [5, 10, 20, 325])
    np.testing.assert_allclose(c.y, [18, 20, 22, 400])


def test_units_per_series_and_unnamed_series(tmp_path):
    text = "K,Hz,K,ms\nA,,,\nX,Y,X,Y\n1,2,3,4\n"
    a, b = read_experimental_csv(_write(tmp_path, text, "Someone_2020.csv"))
    assert (a.label, a.x_unit, a.y_unit) == ("A", "K", "Hz")
    assert (b.label, b.x_unit, b.y_unit) == ("series 2", "K", "ms")


def test_unit_conversion_within_a_dimension():
    s = ExperimentalSeries("S", np.array([300.0]), np.array([2.5]), "K", "ms", "X_2000")
    assert s.to_units(y_unit="s").y[0] == pytest.approx(2.5e-3)
    assert s.to_units(y_unit="s").y_unit == "s"
    rate = ExperimentalSeries("S", np.array([300.0]), np.array([2.0]), "K", "kHz", "X_2000")
    assert rate.to_units(y_unit="Hz").y[0] == pytest.approx(2000.0)
    with pytest.raises(ValueError, match="cannot convert"):
        rate.to_units(y_unit="K")  # a rate is not a temperature
    with pytest.raises(ValueError, match="unknown unit"):
        rate.to_units(y_unit="furlong")


def test_time_and_rate_convert_by_inverting():
    """T1 = 0.5 ms is 1/T1 = 2000 Hz, and back."""
    t1 = ExperimentalSeries("T1", np.array([600.0]), np.array([0.5]), "K", "ms", "Author_2000")
    rate = t1.to_units(y_unit="Hz")
    assert rate.y_unit == "Hz" and rate.y[0] == pytest.approx(2000.0)
    assert rate.to_units(y_unit="kHz").y[0] == pytest.approx(2.0)
    assert rate.to_units(y_unit="ms").y[0] == pytest.approx(0.5)
    s_rate = ExperimentalSeries("S", np.array([10.0, 300.0]), np.array([0.05, 200.0]), "K", "Hz", "X")
    np.testing.assert_allclose(s_rate.to_units(y_unit="s").y, [20.0, 5e-3])


def test_inverting_x_keeps_the_series_sorted_by_x():
    s = ExperimentalSeries("S", np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 3.0]), "ms", "K", "X")
    hz = s.to_units(x_unit="Hz")
    np.testing.assert_allclose(hz.x, [250.0, 500.0, 1000.0])
    np.testing.assert_allclose(hz.y, [3.0, 2.0, 1.0])  # each y stays with its x


@pytest.mark.parametrize(
    "text, message",
    [
        ("K,Hz\nA,\n", "header row"),
        ("K,Hz\nA,\nX,Z\n1,2\n", "X,Y pairs"),
        ("K\nA,\nX,Y\n1,2\n", "unit"),
        ("K,Hz\nA,\nX,Y\n1,\n", "only one of X and Y"),
        ("K,Hz\nA,\nX,Y\n1,abc\n", "not a number"),
        ("K,Hz\nA,\nX,Y\n", "no data"),
    ],
)
def test_malformed_files_are_reported(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_experimental_csv(_write(tmp_path, text, "Bad_2000.csv"))


def test_load_folder_keyed_by_source(tmp_path):
    _write(tmp_path, RAGGED)
    _write(tmp_path, "K,s\nA,\nX,Y\n1,2\n", "Other_2021.csv")
    data = load_experimental_data(tmp_path)
    assert list(data) == ["Author_2000", "Other_2021"]
    assert [s.label for s in data["Author_2000"]] == ["a", "b", "c"]
    with pytest.raises(FileNotFoundError):
        load_experimental_data(tmp_path / "missing")


def test_omega_and_gamma_labels_mark_single_transition_rates(tmp_path):
    omega, gamma = read_experimental_csv(_write(tmp_path, RATES, "Author_2001.csv"))
    assert (omega.kind, gamma.kind) == ("omega", "gamma")
    greek = read_experimental_csv(_write(tmp_path, "K,Hz\nΩ,,γ,\nX,Y,X,Y\n1,2,1,3\n", "Greek_2000.csv"))
    assert [s.kind for s in greek] == ["omega", "gamma"]
    assert all(s.kind == "relaxation" for s in read_experimental_csv(_write(tmp_path, RAGGED)))


def test_t1_of_ms0_from_omega_and_gamma_is_one_over_three_omega(tmp_path):
    """An m_s = 0 polarization decays at Gamma(+-1 -> 0) + 2 Gamma(0 -> +-1) = 3 Omega, whatever gamma is."""
    omega, gamma = read_experimental_csv(_write(tmp_path, RATES, "Author_2001.csv"))
    t1 = t1_from_rates(omega, gamma, "ms_0")
    assert (t1.kind, t1.x_unit, t1.y_unit, t1.source) == ("relaxation", "K", "s", "Author_2001")
    np.testing.assert_allclose(t1.x, [300, 350, 400, 450, 500])  # union of both grids within the overlap
    np.testing.assert_allclose(t1.y, 1 / (3 * np.array([100, 150, 200, 300, 400.0])), rtol=1e-6)
    ms1 = t1_from_rates(omega, gamma, "ms_1")
    faster = ExperimentalSeries("gamma", gamma.x, gamma.y * 10, "K", "kHz", "Author_2001", "gamma")
    assert np.all(t1_from_rates(omega, faster, "ms_1").y < ms1.y)  # an m_s = +1 polarization does feel gamma


def test_rates_between_measured_points_are_interpolated_in_log(tmp_path):
    """gamma at 350 K, between 200 Hz (300 K) and 300 Hz (400 K): the geometric mean, sqrt(200 * 300) Hz."""
    from spinlabs.experimental import _log_interp

    assert _log_interp(np.array([350.0]), np.array([300.0, 400.0]), np.array([200.0, 300.0]))[0] == pytest.approx(
        np.sqrt(200 * 300)
    )


def test_relaxation_series_keeps_measured_t1_and_adds_t1_from_rates(tmp_path):
    lin = read_experimental_csv(_write(tmp_path, RATES, "Author_2001.csv"))
    ragged = read_experimental_csv(_write(tmp_path, RAGGED))
    out = relaxation_series(ragged + lin, "ms_0")
    assert [s.label for s in out] == ["a", "b", "c", "T1 ms_0 from omega and gamma"]
    assert relaxation_series([lin[0]]) == []  # Omega alone gives no T1
    with pytest.raises(ValueError, match="share no temperature range"):
        late = ExperimentalSeries("gamma", np.array([600.0, 700.0]), np.array([1.0, 2.0]), "K", "kHz", "X", "gamma")
        t1_from_rates(lin[0], late)
    with pytest.raises(ValueError, match="init_state"):
        t1_from_rates(lin[0], lin[1], "ms_2")


def test_optional_citation_line_is_read_and_kept_on_derived_t1(tmp_path):
    plain = read_experimental_csv(_write(tmp_path, RAGGED))
    assert all(s.citation is None for s in plain)
    cited = read_experimental_csv(_write(tmp_path, "Author et al. (2000)\n" + RAGGED))
    assert [s.citation for s in cited] == ["Author et al. (2000)"] * 3
    assert [s.label for s in cited] == [s.label for s in plain]
    np.testing.assert_allclose(cited[0].y, plain[0].y)

    rates = read_experimental_csv(_write(tmp_path, "Author et al. (2001)\n" + RATES, "Author_2001.csv"))
    (t1,) = relaxation_series(rates)
    assert t1.citation == "Author et al. (2001)"
    assert t1.to_units(y_unit="Hz").citation == "Author et al. (2001)"


# ------------------------------------------------------------------ the experimental-data folder

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "experimental_data"


def test_folder_is_found_in_the_working_directory_next_to_a_package_or_where_chosen(tmp_path, monkeypatch):
    from spinlabs.experimental import find_experiment_folder

    tree = tmp_path / "repo"
    (tree / "experimental_data" / "NV").mkdir(parents=True)
    package = tree / "data" / "NV" / "pert_0.1" / "AO" / "20000101" / "p.npz"
    monkeypatch.chdir(tmp_path)
    assert find_experiment_folder("NV") is None
    assert find_experiment_folder("NV", near=package) == tree / "experimental_data" / "NV"
    assert find_experiment_folder("DiV", near=package) is None
    assert find_experiment_folder("NV", root=tree / "experimental_data") == tree / "experimental_data" / "NV"
    assert find_experiment_folder("NV", near=package, root=tmp_path) is None  # a chosen folder is the only one
    monkeypatch.chdir(tree)
    assert find_experiment_folder("NV") == tree / "experimental_data" / "NV"


def test_measured_d_file_is_optional(tmp_path):
    from spinlabs.experimental import read_measured_d

    assert read_measured_d(tmp_path) is None
    (tmp_path / "D.json").write_text('{"d_mhz": 1000.50, "cite": "author_2000"}')
    assert read_measured_d(tmp_path) == {"d_mhz": "1000.5", "cite": "author_2000"}
    (tmp_path / "D.json").write_text('{"d_mhz": "35.0"}')
    assert read_measured_d(tmp_path) == {"d_mhz": "35.0", "cite": None}  # as written: the source's precision
    (tmp_path / "D.json").write_text('{"cite": "author_2000"}')
    with pytest.raises(ValueError, match="d_mhz"):
        read_measured_d(tmp_path)


def test_the_template_folder_reads_as_documented():
    from spinlabs.experimental import load_experimental_data, read_measured_d

    folder = TEMPLATE / "DEFECT"
    data = load_experimental_data(folder)
    assert list(data) == ["Author_2000", "Author_2001"]
    assert [s.kind for s in data["Author_2000"]] == ["relaxation", "relaxation"]
    assert [s.kind for s in data["Author_2001"]] == ["omega", "gamma"]
    assert len(relaxation_series(data["Author_2001"])) == 1  # T1 from Omega and gamma
    assert read_measured_d(folder) == {"d_mhz": "1000", "cite": "author_2000"}
