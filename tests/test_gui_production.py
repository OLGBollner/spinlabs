"""Headless tests of the GUI's comparison views: the production data layer and its figure builders."""

import json
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import spinlabs.registry as registry
from spinlabs import pipeline
from spinlabs.gui import production_plots as pplots
from spinlabs.gui.production import (
    CHANNEL_KEYS,
    PROCESSES,
    T1_STATES,
    ProductionPackage,
    ProductionSession,
    Settings,
    initial_state,
    keep_modes,
    pair_kept,
    per_normal_coordinate,
    zero_point_amplitude,
    smeared_ipr,
    production_packages,
    rate_direction,
)
from spinlabs.gui.state import GuiState, load_state, save_state
from spinlabs.transition_rate import TransitionRate
from spinlabs.utils import MathUtils
from test_unified_pipeline import _phonons, _raw, _save

SETTINGS = Settings(direct="gaussian", t_min=50.0, t_max=300.0, t_step=50.0)


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.db")
    path = _save(tmp_path, _raw(2000.0))
    package = ProductionPackage(path=path, defect="NV", cell=64, method="AO", step=0.1)
    return ProductionSession(package, cache_dir=tmp_path / "cache", phonon_file=_phonons(tmp_path / "phonon_data.npz"))


def _manager(session):
    manager, _ = pipeline.coupling_manager(raw_zfs_file=session.package.path, phonon_file=session.phonon_file)
    return manager


def test_couplings_are_the_production_couplings_and_are_cached_on_disk(session, tmp_path):
    c = session.get("couplings", SETTINGS)
    manager = _manager(session)
    base = tmp_path / "reference"
    manager.process_both_orders(output_filename=str(base))
    from spinlabs.models import SpinPhononCouplingData

    ref = SpinPhononCouplingData.load(f"{base}.npz").to_unit("MHz").frequencies_to_unit("meV")
    for channel, (first, second) in CHANNEL_KEYS.items():
        assert np.array_equal(c.first[channel], np.abs(getattr(ref, first)))
        assert np.array_equal(c.second[channel], getattr(ref, second))
    assert c.deg_groups == [list(map(int, g)) for g in manager.spectrum.deg_groups]
    fresh = ProductionSession(session.package, cache_dir=session.cache_dir, phonon_file=None)  # no phonon: disk only
    again = fresh.get("couplings", SETTINGS)
    assert all(np.array_equal(again.second[k], c.second[k]) for k in c.second)


def test_spectral_functions_are_what_the_rates_integrate(session):
    c = session.get("couplings", SETTINGS)
    spectra = session.get("spectral", SETTINGS)
    maps = session.get("spectral_map", SETTINGS)
    zero_gap = TransitionRate.symmetry_zero_gap_pairs(len(c.frequencies), c.deg_groups)
    weights = TransitionRate.pair_weights(np.where(zero_gap, 0.0, c.second["d1"]))
    _x, _y, density = MathUtils.get_2d_spectral_density(c.frequencies, weights, min(0.5, SETTINGS.sigma / 4),
                                                        SETTINGS.sigma)
    assert np.array_equal(maps["d1"][2], density)
    assert np.array_equal(spectra["two"]["d1"][1], np.diag(density))
    omega, j1 = spectra["one"]["d1"]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz
    assert trapezoid(j1, omega) == pytest.approx(np.sum(c.first["d1"] ** 2), rel=1e-3)  # sum |V|^2


def test_zero_point_amplitude_and_couplings_per_normal_coordinate(session):
    from scipy import constants as Cn

    # 10 meV: sqrt(hbar / 2 omega) in Angstrom sqrt(amu)
    omega = 10e-3 * Cn.e / Cn.hbar
    expected = np.sqrt(Cn.hbar / (2 * omega) / Cn.physical_constants["atomic mass constant"][0]) * 1e10
    q0 = zero_point_amplitude([10.0, 40.0, 0.0, -1.0])
    assert q0[0] == pytest.approx(expected) and q0[1] == pytest.approx(expected / 2)  # 1/sqrt(omega)
    assert np.all(np.isinf(q0[2:]))
    c = session.get("couplings", SETTINGS)
    per_q = per_normal_coordinate(c)
    f = 1 / zero_point_amplitude(c.frequencies)
    assert np.allclose(per_q.first["d1"], c.first["d1"] * f)
    assert np.allclose(per_q.second["d2"], c.second["d2"] * np.outer(f, f))
    # the spectral functions with the amplitude taken out: their own cache entries, the couplings shared
    plain, unscaled = SETTINGS, Settings(**{**SETTINGS.to_dict(), "zero_point": False})
    assert session._settings_key("spectral", plain) != session._settings_key("spectral", unscaled)
    assert session._settings_key("couplings", plain) == session._settings_key("couplings", unscaled)
    assert session._settings_key("rates", plain) == session._settings_key("rates", unscaled)
    omega_grid, j1 = session.get("spectral", unscaled)["one"]["d1"]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    assert trapezoid(j1, omega_grid) == pytest.approx(np.sum(per_q.first["d1"] ** 2), rel=1e-3)
    zero_gap = TransitionRate.symmetry_zero_gap_pairs(len(c.frequencies), c.deg_groups)
    weights = TransitionRate.pair_weights(np.where(zero_gap, 0.0, per_q.second["d1"]))
    _x, _y, density = MathUtils.get_2d_spectral_density(c.frequencies, weights, min(0.5, SETTINGS.sigma / 4),
                                                        SETTINGS.sigma)
    assert np.allclose(session.get("spectral_map", unscaled)["d1"][2], density)
    # the figures name the units of what they draw
    scaled_fig = pplots.build_spectral_figure([("A", "#1f77b4", session.get("spectral", plain))], ["d1"], plain.sigma)
    per_q_fig = pplots.build_spectral_figure([("A", "#1f77b4", session.get("spectral", unscaled))], ["d1"],
                                             plain.sigma, zero_point=False)
    assert "amu" not in scaled_fig.axes[0].get_ylabel() and "amu" in per_q_fig.axes[0].get_ylabel()
    assert "amu$^2$" in per_q_fig.axes[1].get_ylabel()
    map_fig = pplots.build_map_figure("A", session.get("spectral_map", unscaled), ["d1"], plain.sigma, zero_point=False)
    assert any("amu$^2$" in ax.get_ylabel() for ax in map_fig.axes)  # the colour bar


def test_rates_and_t1_are_rate_series_and_t1_details(session):
    c = session.get("couplings", SETTINGS)
    rates = session.get("rates", SETTINGS)
    series = pipeline.rate_series(c.coupling_path, SETTINGS.temperatures, sigma=SETTINGS.sigma, has_second_order=True,
                                  degenerate_groups=c.deg_groups, direct="gaussian")
    for process, by_direction in series.rates.items():
        for direction, values in by_direction.items():
            assert np.array_equal(rates.rates[process][direction], values)
    for which, expected in zip(T1_STATES, ("ms_0", "ms_1", "ms_-1")):
        temps, t1, state = session.get("t1", SETTINGS, which)
        assert state == expected
        ref = pipeline.t1_details(temps, rates.total(pipeline.PRODUCTION_PROCESSES), expected, 1.0)[0]
        assert np.array_equal(t1, ref, equal_nan=True)
    assert rates.total(PROCESSES["total"])[rate_direction(1.0, "d1")][-1] > 0


def test_t2_dephasing_and_thermal_shift_come_from_the_rates_and_their_disk_cache(session):
    c = session.get("couplings", SETTINGS)
    rates = session.get("rates", SETTINGS)
    series = pipeline.rate_series(c.coupling_path, SETTINGS.temperatures, sigma=SETTINGS.sigma, has_second_order=True,
                                  degenerate_groups=c.deg_groups, direct="gaussian", zero_gap_groups=c.deg_groups)
    assert not rates.zero_gap_kept
    for key, values in series.dephasing.items():
        assert np.array_equal(rates.dephasing[key], values)
        assert np.array_equal(rates.dephasing_zero_gap[key], series.dephasing_zero_gap[key])
    from spinlabs.models import SpinPhononCouplingData

    shift = pipeline.zfs_thermal_shift(SpinPhononCouplingData.load(c.coupling_path), SETTINGS.temperatures, c.deg_groups)
    assert np.allclose(rates.d_shift_mhz, shift.shift_mhz) and shift.n_unsigned == 0
    assert np.any(rates.d_shift_mhz != 0)
    t2, d_shift = session.get("t2", SETTINGS, pipeline.T2_COHERENCES[0])
    assert t2.levels == (1.0, 0.0) and d_shift is rates.d_shift_mhz
    assert np.array_equal(t2.t2, pipeline.t2_series(series, 1.0, 0.0).t2)
    dq, _ = session.get("t2", SETTINGS, pipeline.T2_COHERENCES[1])
    assert dq.levels == (1.0, -1.0) and np.all(dq.dephasing == 0)
    # back from the disk cache (a fresh session)
    fresh = ProductionSession(session.package, cache_dir=session.cache_dir, phonon_file=session.phonon_file)
    again = fresh.get("rates", SETTINGS)
    assert again.dephasing.keys() == rates.dephasing.keys() and np.array_equal(again.d_shift_mhz, rates.d_shift_mhz)
    # the zero-gap pairs kept: their own cache entry, more dephasing, the zero-gap part now inside it
    kept = Settings(**{**SETTINGS.to_dict(), "keep_zero_gap": True})
    assert session._settings_key("rates", kept) != session._settings_key("rates", SETTINGS)
    assert session._settings_key("spectral", kept) != session._settings_key("spectral", SETTINGS)
    assert session._settings_key("couplings", kept) == session._settings_key("couplings", SETTINGS)
    with_pairs = session.get("rates", kept)
    assert with_pairs.zero_gap_kept
    assert np.all(with_pairs.dephasing["1_and_0"] >= rates.dephasing["1_and_0"])
    assert np.allclose(with_pairs.dephasing_zero_gap["1_and_0"], rates.dephasing_zero_gap["1_and_0"])
    assert Settings.from_dict(kept.to_dict()) == kept
    t1 = session.get("t1", SETTINGS, T1_STATES[0])
    fig = pplots.build_t2_figure([("A", "#1f77b4", (t2, t1)), ("B", "#d62728", (dq, None), "sqrt")])
    assert len(fig.axes) == 2 and fig.axes[1].get_ylabel() == "$T_2$ / $T_1$ (ms_0)"
    ratio = fig.axes[1].get_lines()[0].get_ydata()
    assert np.allclose(ratio, (t2.t2 / t1[1])[np.isfinite(t2.t2 / t1[1])])
    assert np.all(ratio <= 2 + 1e-12)  # T2 <= 2 T1 for the pumped state's coherence
    assert len(fig.axes[0].get_lines()) == 2  # T2 alone: no relaxation-only lines by default
    with_relax = pplots.build_t2_figure([("A", "#1f77b4", (t2, t1))], relaxation=True)
    top, bottom = with_relax.axes[0].get_lines(), with_relax.axes[1].get_lines()
    assert np.allclose(top[1].get_ydata(), 1 / t2.relaxation) and top[1].get_linestyle() == ":"
    assert np.allclose(bottom[1].get_ydata(), (1 / t2.relaxation) / t1[1])
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()][:2] == ["A (+1 ↔ 0)", "B, sqrt (+1 ↔ −1)"]


def test_t2_details_name_the_zero_gap_share_and_the_double_quantum_case(session):
    from spinlabs.gui.comparison import _t2_details

    rates = session.get("rates", SETTINGS)
    single = session.get("t2", SETTINGS, pipeline.T2_COHERENCES[0])
    double = session.get("t2", SETTINGS, pipeline.T2_COHERENCES[1])
    line, shift = _t2_details(rates, single)
    assert line.startswith("T2 of m_s 1 ↔ 0: 100 K: relaxation") and "zero-gap pairs left out: would add" in line
    assert shift.startswith("D(T) − D(0)") and "300 K" in shift and "without a sign" not in shift
    assert "relaxation only" in _t2_details(rates, double)[0]
    kept = Settings(**{**SETTINGS.to_dict(), "keep_zero_gap": True})
    assert "% of it" in _t2_details(session.get("rates", kept), session.get("t2", kept, pipeline.T2_COHERENCES[0]))[0]
    assert len(_t2_details(rates, None)) == 1  # T2 not computed yet: D(T) alone


def test_ipr_range_settings_and_cache_keys():
    assert Settings().ipr_range is None and Settings().coupling_key() == ("sqrt-bg", Settings().mirror_projection)
    low_only, both = Settings(ipr_min=0.01), Settings(ipr_min=0.01, ipr_max=0.2)
    assert low_only.ipr_range == (0.01, np.inf) and both.ipr_range == (0.01, 0.2)
    keys = {s.coupling_key() for s in (Settings(), low_only, both, Settings(ipr_max=0.2))}
    assert len(keys) == 4 and both.rate_key()[:3] == both.coupling_key()  # the rates follow the range
    for bad in ({"ipr_min": 0.0}, {"ipr_max": 1.5}, {"ipr_min": 0.2, "ipr_max": 0.1}, {"ipr_min": 0.1, "ipr_max": 0.1}):
        with pytest.raises(ValueError):
            Settings(**bad)
    assert Settings.from_dict(both.to_dict()) == both


def test_keep_modes_zeroes_the_modes_outside_and_the_pairs_of_two_of_them():
    from spinlabs.models import SpinPhononCouplingData

    kept = np.array([True, False, True, False])
    assert np.array_equal(pair_kept(kept), [[1, 1, 1, 1], [1, 0, 1, 0], [1, 1, 1, 1], [1, 0, 1, 0]])
    v1, v2 = np.arange(1.0, 5.0), np.arange(1.0, 17.0).reshape(4, 4)
    data = SpinPhononCouplingData(order=1, defect="NV", cell_size=64, pert_scale=0.1, frequencies=np.arange(4.0),
                                  V_0_0=v1, V_p_m=2 * v1, V_0_pm=3 * v1, V2_0_0=v2, V2_p_m=2 * v2, V2_0_pm=None)
    out = keep_modes(data, kept)
    assert np.array_equal(out.V_0_0, [1, 0, 3, 0]) and np.array_equal(out.V_p_m, [2, 0, 6, 0])
    # a pair with one kept mode stays (a local x delocalized pair still acts near the defect)
    assert np.array_equal(out.V2_0_0, np.where(pair_kept(kept), v2, 0)) and out.V2_0_pm is None
    assert out.V2_0_0[0, 1] == v2[0, 1] and out.V2_0_0[1, 3] == 0 and np.array_equal(data.V_0_0, v1)  # a copy


def test_an_ipr_range_filters_the_couplings_spectra_and_rates(session, monkeypatch):
    from dataclasses import replace

    c = session.get("couplings", SETTINGS)
    c.iprs[:] = [0.5, 0.05, 0.5, 0.05]  # the fixture's modes all have 0.5: two of them delocalized for the test
    kept = c.iprs >= 0.1
    s = replace(SETTINGS, ipr_min=0.1)
    f = session.get("couplings", s)
    assert np.array_equal(f.kept, kept) and f.coupling_path == c.coupling_path  # no filtered file of its own
    for channel in c.first:
        assert np.array_equal(f.first[channel], np.where(kept, c.first[channel], 0))
        assert np.array_equal(f.second[channel], np.where(pair_kept(kept), c.second[channel], 0))
    assert np.array_equal(f.kept_iprs()[0], c.frequencies[kept])
    # the couplings the rates use (the coupling file of every mode, in memory, filtered) are the same
    from spinlabs.models import SpinPhononCouplingData

    for_rates = session.rate_couplings(f).to_unit("MHz")
    for channel, (first, second) in CHANNEL_KEYS.items():
        assert np.allclose(np.abs(getattr(for_rates, first)), f.first[channel])
        assert np.allclose(getattr(for_rates, second), f.second[channel])
    loads = []
    real_load = SpinPhononCouplingData.load
    monkeypatch.setattr(SpinPhononCouplingData, "load", lambda *a, **k: loads.append(a) or real_load(*a, **k))
    files = set(session.cache_dir.rglob("*.npz"))
    rates = session.get("rates", s)
    assert loads == []  # the coupling file stays loaded: a new range reads no file
    assert {p.parent.name.split("_")[0] for p in set(session.cache_dir.rglob("*.npz")) - files} == {"rates"}
    series = pipeline.rate_series(keep_modes(real_load(str(c.coupling_path)), kept), SETTINGS.temperatures,
                                  sigma=SETTINGS.sigma, has_second_order=True, degenerate_groups=f.deg_groups,
                                  direct="gaussian")
    for process, by_direction in series.rates.items():
        for direction, values in by_direction.items():
            assert np.array_equal(rates.rates[process][direction], values)
    spectra = session.get("spectral", s)
    omega, j1 = spectra["one"]["d1"]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    assert trapezoid(j1, omega) == pytest.approx(np.sum(f.first["d1"] ** 2), rel=1e-3)  # only the kept modes
    # the IPR strip keeps every mode (the range only marks them): the same smeared IPR as without a range
    every = session.get("spectral", SETTINGS)
    assert np.array_equal(spectra["ipr"][1], every["ipr"][1], equal_nan=True) and every["kept"] is None
    share = spectra["kept"]  # the share of the nearby modes kept, on the same grid
    assert share.shape == spectra["ipr"][1].shape and np.nanmin(share) >= 0.0 and np.nanmax(share) <= 1.0
    at = lambda energy: share[np.argmin(np.abs(omega - energy))]  # noqa: E731
    assert c.frequencies == pytest.approx([10.0, 30.0, 30.0, 40.0])  # the fixture's modes, kept: yes, no, yes, no
    assert at(10.0) == pytest.approx(1.0, abs=1e-6)  # a lone kept mode
    assert at(30.0) == pytest.approx(0.5, abs=0.05)  # one of the two there kept (40 meV, not kept, a little)
    assert at(45.0) < 0.05  # past the 40 meV mode, which is not kept
    # a range nothing is in: no couplings, the strip still there, nothing marked kept
    empty = session.get("couplings", replace(SETTINGS, ipr_max=0.01))
    assert not empty.kept.any() and all(not v.any() for v in empty.first.values())
    none_kept = session.get("spectral", replace(SETTINGS, ipr_max=0.01))
    assert none_kept["ipr"] is not None and np.nanmax(none_kept["kept"]) == 0.0
    # the strips: every mode drawn, the ones outside the range faded, the kept ones marked in a lane below
    fig = pplots.build_coupling_figure([("A", "#1f77b4", f)], ["d1"])
    strip = fig.axes[2]
    faded, inside, lane = strip.collections
    assert len(faded.get_segments()) == (~kept).sum() and faded.get_alpha() == pplots.FADED_ALPHA
    assert len(inside.get_segments()) == kept.sum() and inside.get_alpha() is None
    assert sorted(seg[0, 0] for seg in lane.get_segments()) == sorted(c.frequencies[kept])
    assert all(seg[1, 1] < pplots.KEPT_LANE <= seg2[0, 1] for seg in lane.get_segments()
               for seg2 in inside.get_segments())  # the lane below the ticks
    assert "IPR range" in strip.get_title(loc="left")
    # the couplings: the modes outside the range still drawn, faded, behind the kept ones; the scale as without it
    panel = fig.axes[0]
    out_lines, kept_lines = panel.collections
    assert out_lines.get_alpha() == pplots.OUTSIDE_ALPHA and out_lines.get_zorder() < kept_lines.get_zorder()
    out_x = sorted(seg[0, 0] for seg in out_lines.get_segments())
    assert out_x == pytest.approx(sorted(c.frequencies[~kept & (c.first["d1"] > 0)]))
    unfiltered = pplots.build_coupling_figure([("A", "#1f77b4", c)], ["d1"]).axes[0]
    assert panel.get_ylim() == pytest.approx(unfiltered.get_ylim())
    # the spectral strip: band, fade, and a dark tick per kept mode at its energy
    assert spectra["kept_modes"] == pytest.approx(c.frequencies[kept]) and every["kept_modes"] is None
    fig = pplots.build_spectral_figure([("A", "#1f77b4", spectra)], ["d1"], SETTINGS.sigma)
    strip = fig.axes[2]
    assert len(strip.collections) == 3 and "IPR range" in strip.get_title(loc="left")
    lane = strip.collections[2]
    assert sorted(seg[0, 0] for seg in lane.get_segments()) == pytest.approx(sorted(c.frequencies[kept]))
    assert all(seg[1, 1] < pplots.KEPT_LANE for seg in lane.get_segments())


def test_log_range_slider_positions_and_snapping():
    tk = pytest.importorskip("tkinter")
    from spinlabs.gui.theme import PALETTE
    from spinlabs.gui.widgets import LogRangeSlider, round_significant

    assert round_significant(0.012345) == 0.012 and round_significant(0.5) == 0.5
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        calls = []
        slider = LogRangeSlider(root, minimum=1e-3, maximum=1.0, palette=PALETTE,
                                command=lambda lo, hi, final: calls.append((lo, hi, final)))
        assert slider.fraction(None, "low") == 0 and slider.fraction(None, "high") == 1
        assert slider.fraction(0.01, "low") == pytest.approx(1 / 3) and slider.fraction(0.1, "high") == pytest.approx(2 / 3)
        assert slider.value_at(1 / 3, "low") == pytest.approx(0.01)
        assert slider.value_at(0.0, "low") is None and slider.value_at(1.0, "high") is None  # the ends: no bound
        assert slider.value_at(1.0, "low") == 1.0  # the low handle at the far end is a bound
        slider._reset(None)
        assert calls[-1] == (None, None, True) and (slider.low, slider.high) == (None, None)
    finally:
        root.destroy()


def test_a_magnetic_field_reaches_the_rates_and_splits_the_mirror_transitions(session):
    field = Settings(direct="gaussian", t_min=50.0, t_max=300.0, t_step=50.0, b_field_mt=60.0)
    assert field.rate_key() != SETTINGS.rate_key() and field.coupling_key() == SETTINGS.coupling_key()
    c = session.get("couplings", field)
    rates = session.get("rates", field)
    series = pipeline.rate_series(c.coupling_path, field.temperatures, sigma=field.sigma, has_second_order=True,
                                  degenerate_groups=c.deg_groups, direct="gaussian", b_field_mt=60.0)
    for process, by_direction in series.rates.items():
        for direction, values in by_direction.items():
            assert np.array_equal(rates.rates[process][direction], values)
    total = rates.total(PROCESSES["total"])
    assert not np.allclose(total[rate_direction(1.0, "d1")], total[rate_direction(1.0, "d1", -1)])
    plain = session.get("rates", SETTINGS).total(PROCESSES["total"])
    assert np.allclose(plain[rate_direction(1.0, "d1")], plain[rate_direction(1.0, "d1", -1)])
    fig = pplots.build_rates_figure([("A", "#1f77b4", rates)], ["d1", "d2"], {"total": PROCESSES["total"]},
                                    mirror=True)
    assert len(fig.axes) == 4 and "-1→0" in fig.axes[2].get_title()  # the -S row


def test_the_worker_process_computes_what_the_session_computes(session):
    from spinlabs.gui.production import stop_worker, worker_executor

    executor = worker_executor()
    try:
        remote = ProductionSession(session.package, cache_dir=session.cache_dir.parent / "remote_cache",
                                   phonon_file=session.phonon_file)
        assert remote.get("t1", SETTINGS, T1_STATES[0], executor=executor) is None  # queued in the process
        assert remote.status("t1", SETTINGS, T1_STATES[0]) == "pending" and remote.busy()
        executor.submit(int).result(timeout=300)  # jobs run in order: the T1 job has finished
        assert remote.status("t1", SETTINGS, T1_STATES[0]) == "ready" and not remote.busy()
        temps, t1, state = remote.peek("t1", SETTINGS, T1_STATES[0])
        ref = session.get("t1", SETTINGS, T1_STATES[0])
        assert state == ref[2] and np.array_equal(t1, ref[1], equal_nan=True)
        assert remote.status("rates", SETTINGS) == "missing"  # the GUI side only holds what it asked for
        assert (session.cache_dir.parent / "remote_cache").is_dir()  # the process wrote the disk cache
    finally:
        stop_worker(executor)


def test_the_debye_direct_rate_falls_back_with_a_warning(session, monkeypatch):
    def no_fit(self, spectrum):
        raise ValueError("no folded acoustic modes")

    monkeypatch.setattr(TransitionRate, "set_debye_from_spectrum", no_fit)
    rates = session.get("rates", Settings(t_min=50.0, t_max=100.0, t_step=50.0))  # production: Debye
    assert rates.direct == "gaussian" and "Debye direct rate not available" in rates.warnings[0]


def test_queued_work_finishes_and_a_failure_is_reported(session, tmp_path):
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert session.get("rates", SETTINGS, executor=executor) is None  # queued
        executor.submit(lambda: None).result()  # the queue is processed in order
    assert session.peek("rates", SETTINGS) is not None and not session.busy()
    assert session.status("rates", SETTINGS) == "ready" and session.status("t1", SETTINGS, "x") == "missing"
    broken = ProductionSession(ProductionPackage(path=tmp_path / "missing.npz", defect="X"), cache_dir=tmp_path / "c")
    with ThreadPoolExecutor(max_workers=1) as executor:
        broken.get("couplings", SETTINGS, executor=executor)
    assert broken.status("couplings", SETTINGS) == "failed" and broken.errors()
    with pytest.raises(RuntimeError):
        broken.get("couplings", SETTINGS)


def test_production_packages_list_files_and_decont_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.db")
    single = tmp_path / "NV_64" / "pert_0.1" / "AO" / "20261101" / "pack.npz"
    folder = tmp_path / "NV_64" / "pert_0.2" / "full_decont" / "20261119"
    single.parent.mkdir(parents=True)
    folder.mkdir(parents=True)
    first_only = tmp_path / "NV_64" / "pert_0.05" / "AO" / "20261016" / "NV_64_raw_zfs_data_all_bands_1d.npz"
    first_only.parent.mkdir(parents=True)
    single.write_bytes(b"x")
    first_only.write_bytes(b"z")
    conn = registry.ensure_db()
    registry.register_file(conn, single, "packaged_zfs", defect="NV", cell_size=64, calc_method="AO", pert_scale=0.1,
                           pert_order=[1, 2])
    registry.register_file(conn, first_only, "packaged_zfs", defect="NV", cell_size=64, calc_method="AO",
                           pert_scale=0.05, pert_order=[1])
    for level in ("ms_1", "ms_0_127"):
        f = folder / f"{level}.npz"
        np.savez(f, spin_sublevel=level)
        registry.register_file(conn, f, "packaged_zfs_sublevel", defect="NV", cell_size=64,
                               calc_method="full_decont", pert_scale=0.2, spin_sublevel=level, pert_order=[1, 2])
    packages = {p.path: p for p in production_packages(conn)}
    high = folder / "ms_1.npz"  # the set's AO data: its m_s = S sublevel on its own
    assert set(packages) == {single, folder, high}  # the first-order-only package is left out
    assert packages[single].date == "20261101" and packages[folder].method == "full_decont"
    ao = packages[high]
    assert (ao.method, ao.sublevel, ao.step, ao.date) == ("AO", "ms_1", 0.2, "20261119")
    assert ao.label == "NV (64) AO 0.2 (FD ms_1)" and ao.setup_key == "NV|64|AO|0.2|FD"  # apart from AO packages
    assert ao.setup_key != packages[single].setup_key
    every = {p.path: p for p in production_packages(conn, complete_only=False)}
    assert set(every) == {single, folder, high, first_only} and not every[first_only].complete


def test_packages_are_grouped_by_setup_latest_first(tmp_path, monkeypatch):
    from spinlabs.gui.production import production_setups, version_labels

    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.db")
    conn = registry.ensure_db()

    def register(rel, method="AO", step=0.1, cell=64):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(rel.encode())
        registry.register_file(conn, path, "packaged_zfs", defect="NV", cell_size=cell, calc_method=method,
                               pert_scale=step, pert_order=[1, 2])
        return path

    newest = register("NV_64/pert_0.1/AO/20261101/a.npz")
    legacy = register("NV_64/pert_0.1/all_bands/20261020/b.npz", method="all_bands")  # same setup: AO
    oldest = register("NV_64/pert_0.1/AO/20261015/c.npz")  # registered last, but the oldest folder date
    other = register("NV_64/pert_0.05/AO/20261101/d.npz", step=0.05)
    setups = production_setups(production_packages(conn))
    assert len(setups) == 2
    versions = next(v for v in setups.values() if v[0].step == 0.1)
    # the folder date decides (registry.version_key), not the registration order
    assert [p.path for p in versions] == [newest, legacy, oldest]
    assert registry.find_packaged(conn, defect="NV", cell_size=64, calc_method="AO", pert_scale=0.1,
                                  latest=True) == [versions[0].path]
    assert version_labels(versions) == ["20261101 (latest)", "20261020", "20261015"]
    assert [p.path for v in setups.values() if v[0].step == 0.05 for p in v] == [other]
    same_day = register("NV_64/pert_0.1/AO/20261101/e.npz")  # same date: the later registration wins
    versions = next(v for v in production_setups(production_packages(conn)).values() if v[0].step == 0.1)
    assert version_labels(versions)[:2] == ["20261101 · e.npz (latest)", "20261101 · a.npz"]
    assert versions[0].path == same_day


def test_hse06_packages_are_their_own_setup_never_a_newer_pbe_version(tmp_path, monkeypatch):
    from spinlabs.gui.production import production_setups

    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.db")
    conn = registry.ensure_db()
    paths = {}
    for name, functional in (("pbe", None), ("hse", "HSE06")):  # the HSE06 package is registered last
        path = tmp_path / f"NV_64/pert_0.1/AO{'_HSE' if functional else ''}/20261101/{name}.npz"
        path.parent.mkdir(parents=True)
        path.write_bytes(name.encode())
        registry.register_file(conn, path, "packaged_zfs", defect="NV", cell_size=64, calc_method="AO",
                               pert_scale=0.1, pert_order=[1, 2], functional=functional)
        paths[name] = path
    setups = production_setups(production_packages(conn))
    assert sorted([p.path for p in v] for v in setups.values()) == sorted([[paths["pbe"]], [paths["hse"]]])
    labels = {v[0].path: v[0].label for v in setups.values()}
    assert labels == {paths["pbe"]: "NV (64) AO 0.1", paths["hse"]: "NV (64) AO 0.1 HSE06"}


def test_a_package_without_second_order_is_refused(tmp_path, monkeypatch):
    from spinlabs.gui.production import package_for_path

    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.db")
    raw = _raw(2000.0)
    raw.second_order = {}
    path = tmp_path / "NV_64_raw_zfs_data_all_bands_1d.npz"
    raw.save(path)
    with pytest.raises(ValueError, match="first-order data only"):
        package_for_path(path)
    assert package_for_path(_save(tmp_path, _raw(2000.0))).defect == "NV"  # both orders: accepted


def test_settings_validation_and_state_round_trip(tmp_path):
    with pytest.raises(ValueError):
        Settings(pairs="everything")
    with pytest.raises(ValueError):
        Settings(sigma=0)
    s = Settings(sigma=2.0, t_min=10, t_max=20, t_step=5)
    assert Settings.from_dict(s.to_dict()) == s
    assert Settings.from_dict({"sigma": -1}) == Settings()  # an invalid saved value falls back to the defaults
    comparison = {"key": "comparison:3", "title": "Comparison 3", "entries": ["/x/a.npz"], "settings": s.to_dict()}
    path = save_state(GuiState(comparisons=[comparison]), tmp_path / "gui.json")
    assert load_state(path).comparisons == [comparison]
    assert json.loads(path.read_text())["comparisons"][0]["settings"]["sigma"] == 2.0


def test_states_and_directions_for_both_spins():
    assert [initial_state(1.5, w) for w in T1_STATES] == ["ms_pm1_2", "ms_pm3_2", "ms_pm3_2"]  # doublets
    assert [initial_state(1.0, w) for w in T1_STATES] == ["ms_0", "ms_1", "ms_-1"]
    assert rate_direction(1.0, "d1") == "1_to_0" and rate_direction(1.0, "d2") == "1_to_-1"
    assert rate_direction(1.0, "d1", -1) == "-1_to_0" and rate_direction(1.0, "d2", -1) == "-1_to_1"
    assert rate_direction(1.5, "d1") == "1.5_to_0.5" and rate_direction(1.5, "d2") == "1.5_to_-0.5"


def test_figure_builders_draw_every_entry(session):
    c = session.get("couplings", SETTINGS)
    entries = [("A", "#1f77b4", c), ("B", "#d62728", c)]
    fig = pplots.build_coupling_figure(entries, ["d1", "d2"])  # as the spectral functions: a column per channel
    # 2 x 2 panels, the IPR strip below each column, and its colour bar
    assert len(fig.axes) == 7 and all(len(ax.collections) == 2 and not ax.lines for ax in fig.axes[:4])
    # one vertical line per mode with a coupling, from just below the smallest one (log scale) up to |V|
    values = np.abs(np.asarray(c.first["d1"], float))
    segments = fig.axes[0].collections[0].get_segments()
    assert len(segments) == np.count_nonzero(values > 0)
    assert all(seg[0, 0] == seg[1, 0] for seg in segments)  # vertical
    assert np.allclose(sorted(seg[1, 1] for seg in segments), np.sort(values[values > 0]))
    assert all(seg[0, 1] == fig.axes[0].get_ylim()[0] > 0 for seg in segments)
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == ["A", "B"]  # entry order
    linear = pplots.build_coupling_figure(entries, ["d1"], log=False)
    assert linear.axes[0].get_ylim() == pytest.approx((0, 1.05 * values.max())) and all(seg[0, 1] == 0 for seg in linear.axes[0].collections[0].get_segments())
    top, bottom = fig.axes[0], fig.axes[2]  # first order above, the diagonal second order below
    assert "first order" in top.get_title() and "second order" in bottom.get_title()
    spectra = session.get("spectral", SETTINGS)
    fig = pplots.build_spectral_figure([("A", "#1f77b4", spectra)], ["d1"], SETTINGS.sigma)
    assert len(fig.axes) == 4  # J1, J2, the IPR strip and its colour bar
    fig = pplots.build_map_figure("A", session.get("spectral_map", SETTINGS), ["d1", "d2"], SETTINGS.sigma)
    assert any(ax.collections for ax in fig.axes)
    rates = session.get("rates", SETTINGS)
    fig = pplots.build_rates_figure([("A", "#1f77b4", rates)], ["d0", "d1", "d2"],
                                    {"total": PROCESSES["total"], "direct": PROCESSES["direct"]})
    assert len(fig.axes) == 2 and len(fig.axes[0].lines) == 2  # d0 drives no transitions: no panel
    t1 = session.get("t1", SETTINGS, T1_STATES[0])
    fig = pplots.build_t1_figure([("A", "#1f77b4", t1), ("B", "#d62728", t1)], ratio=True)
    assert len(fig.axes) == 2
    assert np.allclose(fig.axes[1].lines[0].get_ydata(), 1.0)  # B / A of the same data


def test_ipr_strip_below_each_column_colours_every_mode_by_its_ipr(session):
    c = session.get("couplings", SETTINGS)
    assert c.iprs is not None and len(c.iprs) == len(c.frequencies)
    assert np.allclose(c.iprs, _manager(session).spectrum.get_ipr())
    spectra = session.get("spectral", SETTINGS)
    omega, ipr = spectra["ipr"]  # with J1's smearing, on its grid
    assert np.array_equal(omega, spectra["one"]["d1"][0])
    assert np.allclose(ipr[np.isfinite(ipr)], 0.5)  # every mode of the fixture has IPR 0.5: so has their mean

    fig = pplots.build_coupling_figure([("A", "#1f77b4", c), ("B", "#d62728", c)], ["d1", "d2"])
    strips = fig.axes[4:6]
    for strip in strips:
        assert strip.get_ylim() == (0, 2) and len(strip.collections) == 2  # a row per entry
        top = strip.collections[0]  # the first entry, in the top row
        segments = top.get_segments()
        assert len(segments) == len(c.frequencies) and all(seg[0, 1] == 1 and seg[1, 1] == 2 for seg in segments)
        order = np.argsort(c.iprs)  # the most localized drawn last
        assert np.allclose([seg[0, 0] for seg in segments], c.frequencies[order])
        assert np.allclose(top.get_array(), c.iprs[order])
        # one log scale for every entry (the colour bar widens it when every IPR is the same, as here)
        assert isinstance(top.norm, matplotlib.colors.LogNorm) and top.norm is strip.collections[1].norm
        assert top.norm.vmin <= c.iprs.min() <= c.iprs.max() <= top.norm.vmax
        assert [patch.get_facecolor()[:3] for patch in strip.patches] == [
            matplotlib.colors.to_rgb("#1f77b4"), matplotlib.colors.to_rgb("#d62728")]
        assert strip.get_shared_x_axes().joined(strip, fig.axes[2 + strips.index(strip)])  # the column's energy axis
    bar = fig.axes[-1]  # the colour bar: ticks at its bottom, log middle and top only
    lo, hi = strips[0].collections[0].norm.vmin, strips[0].collections[0].norm.vmax
    assert np.allclose(bar.get_yticks(), [lo, np.sqrt(lo * hi), hi]) and not bar.yaxis.get_minor_locator()()
    # the spectral functions: the smeared IPR as a band; several pair treatments of one entry share its phonons
    pair = [("A", "#1f77b4", spectra, "sqrt"), ("A", "#1f77b4", spectra, "computed")]
    strip = pplots.build_spectral_figure(pair, ["d1"], SETTINGS.sigma).axes[2]
    assert strip.get_ylim() == (0, 1) and len(strip.collections) == 1  # one row
    band = strip.collections[0]
    assert isinstance(band, matplotlib.collections.QuadMesh) and band.get_array().size == omega.size
    assert np.array_equal(np.ma.getmaskarray(band.get_array()).ravel(), ~np.isfinite(ipr))  # blank far from modes

    # no IPR (a spectrum without eigenvectors): the figures as before, without a strip
    from dataclasses import replace

    fig = pplots.build_coupling_figure([("A", "#1f77b4", replace(c, iprs=None))], ["d1"])
    assert len(fig.axes) == 2 and fig.axes[1].get_xlabel()
    fig = pplots.build_spectral_figure([("A", "#1f77b4", {**spectra, "ipr": None})], ["d1"], SETTINGS.sigma)
    assert len(fig.axes) == 2 and fig.axes[1].get_xlabel()


def test_smeared_ipr_is_the_mean_ipr_of_the_nearby_modes():
    sigma, res = 1.0, 0.1
    omega, ipr = smeared_ipr(np.array([10.0, 30.0]), np.array([0.01, 0.1]), res, sigma)
    expected, _ = MathUtils.smear_data(np.array([10.0, 30.0]), np.array([0.01, 0.1]), res, sigma)
    assert np.array_equal(omega, expected)  # the smear_data grid
    assert ipr[np.argmin(abs(omega - 10))] == pytest.approx(0.01) and ipr[np.argmin(abs(omega - 30))] == pytest.approx(0.1)
    # not scaled by how many modes lie there: two coinciding modes of IPR 0.01 give 0.01
    _, two = smeared_ipr(np.array([10.0, 10.0]), np.array([0.01, 0.01]), res, sigma)
    assert two[np.argmin(abs(omega - 10))] == pytest.approx(0.01)
    near = np.abs(omega - 10) <= 2.9 * sigma
    far = (np.abs(omega - 10) > 3.1 * sigma) & (np.abs(omega - 30) > 3.1 * sigma)
    assert np.isfinite(ipr[near]).all() and np.isnan(ipr[far]).all()  # blank beyond IPR_SMEAR_REACH sigma


def test_several_pair_treatments_share_the_entry_colour_and_differ_in_style(session):
    from dataclasses import replace

    sqrt, computed = SETTINGS, replace(SETTINGS, pairs="computed")
    spectra = [("A", "#1f77b4", session.get("spectral", s), s.pairs) for s in (sqrt, computed)]
    fig = pplots.build_spectral_figure(spectra, ["d1"], SETTINGS.sigma)
    lines = fig.axes[0].lines
    assert [line.get_color() for line in lines] == ["#1f77b4"] * 2
    assert [line.get_linestyle() for line in lines] == ["-", "--"]
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == ["A, sqrt-bg", "A, computed"]
    # one treatment (None): drawn as before, solid and unnamed
    fig = pplots.build_spectral_figure([("A", "#1f77b4", spectra[0][2], None)], ["d1"], SETTINGS.sigma)
    assert fig.axes[0].lines[0].get_linestyle() == "-" and fig.axes[0].get_legend().get_texts()[0].get_text() == "A"

    # rates: line style stays the process, the treatment is a marker
    rates = [("A", "#1f77b4", session.get("rates", s), s.pairs) for s in (sqrt, computed)]
    fig = pplots.build_rates_figure(rates, ["d1"], {"total": PROCESSES["total"], "direct": PROCESSES["direct"]})
    lines = fig.axes[0].lines
    assert [(line.get_linestyle(), line.get_marker()) for line in lines] == [
        ("-", "o"), ("--", "o"), ("-", "s"), ("--", "s")]
    fig = pplots.build_rates_figure([rates[0][:3]], ["d1"], {"total": PROCESSES["total"]})
    assert fig.axes[0].lines[0].get_marker() in (None, "None", "")

    # couplings take one treatment: what they draw is the same under every one
    a, b = (session.get("couplings", s) for s in (sqrt, computed))
    assert all(np.allclose(np.diag(a.second[ch]), np.diag(b.second[ch])) and np.allclose(a.first[ch], b.first[ch])
               for ch in a.first)

    # T1: the ratio's reference is the first series, the others keep their treatment's style
    t1 = [("A", "#1f77b4", session.get("t1", s, T1_STATES[0]), s.pairs) for s in (sqrt, computed)]
    fig = pplots.build_t1_figure(t1, ratio=True)
    assert [line.get_linestyle() for line in fig.axes[0].lines] == ["-", "--"]
    assert fig.axes[1].lines[0].get_linestyle() == "--" and "A, sqrt" in fig.axes[1].get_ylabel()


def test_every_pair_treatment_has_its_own_style_and_marker():
    treatments = list(pipeline.PAIR_MODES)
    assert set(pplots.PAIR_STYLES) == set(pplots.PAIR_MARKERS) == set(treatments)
    assert len({str(pplots.PAIR_STYLES[t]) for t in treatments}) == len(treatments)
    assert len({pplots.PAIR_MARKERS[t] for t in treatments}) == len(treatments)


def test_ticked_pair_treatments_keep_their_order_and_never_run_out():
    from spinlabs.gui.comparison import pair_modes_ticked

    assert pair_modes_ticked(["no_axe", "sqrt", "computed"]) == ["sqrt", "computed", "no_axe"]
    assert pair_modes_ticked(["bogus"]) == pair_modes_ticked([]) == pair_modes_ticked(None) == [Settings().pairs]


def test_garbage_is_collected_on_the_tk_thread_only():
    import gc

    from spinlabs.gui.collector import MainThreadCollector

    class Root:
        def __init__(self):
            self.scheduled = []

        def after(self, ms, fn):
            self.scheduled.append(fn)

    was_enabled = gc.isenabled()
    try:
        root = Root()
        collector = MainThreadCollector(root)
        assert not gc.isenabled() and root.scheduled  # automatic collection off, a poll on the event loop instead
        gc.collect()
        assert MainThreadCollector.collect() is None  # below the threshold: nothing to do
        junk = []
        for _ in range(gc.get_threshold()[0] + 10):
            a, b = [], []
            a.append(b)
            b.append(a)
            junk.append(a)
        del junk, a, b
        assert MainThreadCollector.collect() == 0
        root.scheduled.pop()()  # the tick reschedules itself
        assert root.scheduled and collector.root is root
    finally:
        if was_enabled:
            gc.enable()


def test_experimental_data_for_the_rates_and_t1_views(tmp_path, monkeypatch):
    from spinlabs.experimental import ExperimentalSeries, t1_from_rates
    from spinlabs.gui.production import experiment_rates, experiment_t1, experimental_series

    folder = tmp_path / "experimental_data" / "NV"
    folder.mkdir(parents=True)
    (folder / "Paper_2000.csv").write_text("Paper et al. (2000)\nK,Hz\nS1,\nX,Y\n100,2.0\n50,0.5\n300,0.0\n")
    (folder / "Rates_2001.csv").write_text(
        "K,kHz\nomega,,gamma,\nX,Y,X,Y\n100,0.01,100,0.02\n200,0.1,200,0.3\n")
    package = tmp_path / "data" / "NV_64" / "pack.npz"
    package.parent.mkdir(parents=True)
    monkeypatch.chdir(package.parent)  # found next to the package's tree, not only in the working directory
    series = experimental_series("NV", near=package)
    assert experimental_series("ClV", near=package) == []
    relax = next(s for s in series if s.kind == "relaxation")
    assert np.allclose(relax.x, [50, 100]) and np.allclose(relax.y, [2.0, 0.5])  # 1/T1 (Hz) -> T1 (s); zero dropped
    assert relax.legend == "Paper et al. (2000) S1"
    (omega,), (gamma,) = experiment_rates(series, "d1"), experiment_rates(series, "d2")
    assert omega.kind == "omega" and np.allclose(omega.y, [10.0, 100.0]) and gamma.kind == "gamma"
    assert experiment_rates(series, "d0") == []
    lowest = experiment_t1(series, T1_STATES[0])
    assert [s.kind for s, _x, _y in lowest] == ["relaxation", "relaxation"]  # measured data, and from Omega/gamma
    ref = t1_from_rates(ExperimentalSeries("omega", omega.x, omega.y, "K", "Hz", "Rates_2001", "omega"),
                        ExperimentalSeries("gamma", gamma.x, gamma.y, "K", "Hz", "Rates_2001", "gamma"), "ms_1")
    (derived, x, y), = experiment_t1(series, T1_STATES[1])  # m_s = +1: no measured relaxation data
    assert np.allclose(x, ref.x) and np.allclose(y, ref.y) and "ms_1" in derived.label
    fig = pplots.build_t1_figure([("A", "#1f77b4", (np.array([50.0, 100.0]), np.array([1.0, 0.1]), "ms_0"))],
                                 experiment=[(s.legend, "o", None, x, y) for s, x, y in lowest])
    assert sum(1 for line in fig.axes[0].lines if line.get_label().startswith("exp.:")) == 2


def test_a_chosen_experimental_data_folder_replaces_the_search(tmp_path, monkeypatch):
    from spinlabs.gui.production import experiment_folder, experimental_series

    found = tmp_path / "repo" / "experimental_data" / "NV"
    found.mkdir(parents=True)
    (found / "Near_2000.csv").write_text("K,Hz\nS1,\nX,Y\n100,2.0\n")
    chosen = tmp_path / "elsewhere" / "NV"
    chosen.mkdir(parents=True)
    (chosen / "Chosen_2001.csv").write_text("K,Hz\nS1,\nX,Y\n100,4.0\n200,8.0\n")
    package = tmp_path / "repo" / "data" / "NV_64" / "pack.npz"
    monkeypatch.chdir(tmp_path)
    assert [s.source for s in experimental_series("NV", near=package)] == ["Near_2000"]
    assert [s.source for s in experimental_series("NV", near=package, root=tmp_path / "elsewhere")] == ["Chosen_2001"]
    assert experiment_folder("ClV", near=package, root=tmp_path / "elsewhere") is None  # nothing else searched
    path = save_state(GuiState(experiment_dir=str(tmp_path / "elsewhere")), tmp_path / "gui.json")
    assert load_state(path).experiment_dir == str(tmp_path / "elsewhere")
    assert load_state(save_state(GuiState(), tmp_path / "default.json")).experiment_dir is None


def test_a_dead_worker_process_is_restarted(session):
    import os
    from concurrent.futures import BrokenExecutor

    from spinlabs.gui.production import stop_worker, worker_executor

    worker = worker_executor()
    try:
        with pytest.raises(BrokenExecutor):
            worker.submit(os._exit, 1).result(timeout=120)  # the process dies, as when the OOM killer takes it
        assert worker.submit(int, "7").result(timeout=120) == 7 and worker.restarts == 1  # a fresh process
    finally:
        stop_worker(worker)


def test_a_job_that_kills_the_worker_is_retried_once_then_reported(session):
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    class Dying:
        def submit(self, *args, **kwargs):
            future = Future()
            future.set_exception(BrokenProcessPool("killed"))
            return future

    assert session.get("rates", SETTINGS, executor=Dying()) is None
    assert session.status("rates", SETTINGS) == "missing"  # not failed: the next draw queues it again
    session.get("rates", SETTINGS, executor=Dying())
    assert session.status("rates", SETTINGS) == "failed" and "died twice" in session.errors(SETTINGS)[0]


def test_the_cache_follows_the_code_and_the_phonon_spectrum(session, monkeypatch):
    import spinlabs.gui.production as production

    folder = session._folder("couplings", SETTINGS.coupling_key())
    assert production.code_fingerprint() == production.code_fingerprint()  # stable
    monkeypatch.setattr(production, "_CODE_FINGERPRINT", "changed code")
    assert session._folder("couplings", SETTINGS.coupling_key()) != folder
    monkeypatch.undo()
    other = ProductionSession(session.package, cache_dir=session.cache_dir, phonon_file=session.phonon_file.parent / "x.npz")
    assert other._folder("couplings", SETTINGS.coupling_key()) != folder


def test_errors_and_memory_follow_the_current_settings(session):
    import spinlabs.gui.production as production

    good, bad = SETTINGS, Settings(direct="gaussian", t_min=50.0, t_max=300.0, t_step=50.0, sigma=2.0)
    key = ("rates", session._settings_key("rates", bad), ())
    session._errors[key] = "ValueError: no rate"
    assert session.errors(bad) == ["ValueError: no rate"] and session.errors(good) == []
    assert session.errors() == ["ValueError: no rate"]
    for sigma in (1.0, 2.0, 3.0, 4.0, 5.0):
        session.get("spectral_map", Settings(direct="gaussian", sigma=sigma))
    kept = [k for k in session._results if k[0] == "spectral_map"]
    assert len(kept) == production.KEEP_RESULTS and kept[-1][1][-1] == 5.0  # the latest ones


def test_a_decont_set_with_a_first_order_only_file_is_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.db")
    folder = tmp_path / "NV_64" / "pert_0.2" / "full_decont" / "20261119"
    folder.mkdir(parents=True)
    conn = registry.ensure_db()
    for level, orders in (("ms_1", [1, 2]), ("ms_0_127", [1, 2]), ("ms_-1", [1])):
        f = folder / f"{level}.npz"
        f.write_bytes(level.encode())
        registry.register_file(conn, f, "packaged_zfs_sublevel", defect="NV", cell_size=64,
                               calc_method="full_decont", pert_scale=0.2, spin_sublevel=level, pert_order=orders)
    # the set is incomplete; its AO data (the m_s = S file, both orders) is not
    assert [(p.path, p.sublevel) for p in production_packages(conn)] == [(folder / "ms_1.npz", "ms_1")]
    every = {p.path: p for p in production_packages(conn, complete_only=False)}
    assert set(every) == {folder, folder / "ms_1.npz"} and not every[folder].complete


def test_schemes_stay_together_and_move_as_blocks():
    from spinlabs.gui.comparison import move_scheme, schemes_together

    scheme = lambda e: e[0]  # noqa: E731 -- entries named <scheme><n>
    entries = ["AO1", "FD1", "AO2", "UO1", "FD2"]
    assert schemes_together(entries, scheme) == ["AO1", "AO2", "FD1", "FD2", "UO1"]  # order of first entry
    together = schemes_together(entries, scheme)
    # FD dragged up onto AO: FD's entries come first, so the T1 ratio refers to FD1
    assert move_scheme(together, scheme, "F", "A") == ["FD1", "FD2", "AO1", "AO2", "UO1"]
    # AO dragged down onto UO lands after it, as a dragged row does
    assert move_scheme(together, scheme, "A", "U") == ["FD1", "FD2", "UO1", "AO1", "AO2"]
    assert move_scheme(together, scheme, "A", "A") == together and move_scheme(together, scheme, "X", "A") == together


def test_the_diagonal_treatment_keeps_its_zero_gap_pairs_in_j2_and_the_rate(session):
    """Every pair of the diagonal treatment is an (i, i) pair at zero gap: it keeps them, so J2 and the two-phonon
    rate are not zero; the production treatment still leaves the zero-gap pairs out."""
    diag = Settings(pairs="diagonal")
    c = session.get("couplings", diag)
    assert all(not np.any(c.second[ch] - np.diag(np.diag(c.second[ch]))) for ch in c.second)  # (i, i) only
    j2 = session.get("spectral", diag)["two"]
    assert any(np.max(density) > 0 for _w, density in j2.values())
    two = session.get("rates", diag).rates["two_phonon"]
    assert any(np.nanmax(v) > 0 for v in two.values())
    assert pipeline.zero_gap_pairs_left_out("sqrt") and not pipeline.zero_gap_pairs_left_out("diagonal")
    assert session._rate_groups(session.get("couplings", SETTINGS), SETTINGS) is not None  # production: left out


def test_a_result_that_arrives_while_the_figure_is_built_is_still_drawn():
    """The job finishes after the view drew 'computing…' but before the poll is decided: nothing is busy any
    more, yet the view still polls once, so the finished result is drawn without another click."""
    from types import SimpleNamespace

    from spinlabs.gui.comparison import ComparisonTab

    class Session:
        def __init__(self):
            self.state = "pending"

        def status(self, *_args):
            return self.state

        def busy(self):
            return self.state == "pending"

    session = Session()
    tab = object.__new__(ComparisonTab)  # no Tk: only the render and poll logic runs
    polls = []
    drawn = []

    def figure(_view):
        session.state = "ready"  # the worker finishes while this figure is built
        return "figure"

    stub = dict(
        nested=SimpleNamespace(index=lambda _w: 0),
        app=SimpleNamespace(executor=None, set_busy=lambda _b: None, set_status=lambda _s: None),
        hosts=[SimpleNamespace(set_figure=drawn.append)],
        _show_ipr_count=lambda: None,
        _needs=lambda _v: [(session, SETTINGS, "couplings", ())],
        _view_key=lambda v: (v,), _figure=figure, update_entry_tree=lambda: None,
        _report_signature=lambda: ((), (), (), (), (), ()), update_report=lambda: None,
        status_text=lambda: "", _pending=lambda: session.busy(),
        after=lambda ms, fn: polls.append(fn) or "id", after_cancel=lambda _id: None,
        _last_keys={0: None}, _last_report=None, _poll_after=None,
    )
    tab.__dict__.update(stub)
    tab.render_current()
    assert drawn == ["figure"] and len(polls) == 1  # still polls although nothing is busy now
    tab.render_current()  # the poll: the result is ready, so the view is drawn again
    assert len(drawn) == 2 and len(polls) == 1  # and then it stops polling


def test_the_ipr_slider_says_how_many_modes_it_keeps():
    from dataclasses import replace
    from types import SimpleNamespace

    from spinlabs.gui.comparison import ComparisonTab

    iprs = np.array([0.5, 0.05, 0.02, 0.2])

    class Session:
        def __init__(self, c):
            self.c = c

        def peek(self, kind, settings):
            assert kind == "couplings"
            # as in the app with a range set: only the filtered result reaches this process (the worker computes
            # the unfiltered one itself); it holds every mode's IPR
            return self.c if settings.ipr_range is not None else None

    def entry(label, c):
        return SimpleNamespace(package=SimpleNamespace(label=label), session=Session(c))

    shown = []
    settings = replace(SETTINGS, ipr_min=0.1)
    tab = SimpleNamespace(settings=settings, shown=shown, _ipr_shown=(None, None),
                          _variants=lambda: [(None, settings)],
                          ipr_count=SimpleNamespace(configure=lambda **k: shown_text.append(k["text"])))
    shown_text = []
    shown.append(entry("NV (64) AO", SimpleNamespace(iprs=iprs)))
    tab._ipr_shown = (0.1, None)
    ComparisonTab._show_ipr_count(tab)
    assert shown_text[-1] == "2 of 4 modes kept"
    tab._ipr_shown = (0.03, 0.3)  # a handle being dragged: the count follows it
    ComparisonTab._show_ipr_count(tab)
    assert shown_text[-1] == "2 of 4 modes kept"
    tab._ipr_shown = (None, None)
    ComparisonTab._show_ipr_count(tab)
    assert shown_text[-1] == "4 of 4 modes kept"
    shown.append(entry("NV (512) AO", None))  # not computed yet
    shown.append(entry("Other", SimpleNamespace(iprs=None)))  # no eigenvectors
    ComparisonTab._show_ipr_count(tab)
    assert shown_text[-1].splitlines() == ["NV (64) AO: 4 of 4 modes kept", "Other: no IPR",
                                           "Mode counts once the couplings are computed."]
