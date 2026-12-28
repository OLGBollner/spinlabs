"""The temperature tab: the two-phonon integrand it draws is the production rate's, and the tab follows T."""

from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk

import numpy as np
import pytest

from spinlabs.transition_rate import TransitionRate


def _line(gap=-0.012):
    omega = np.arange(0.0, 200.0, 0.05)
    density = np.exp(-0.5 * ((omega - 70.0) / 4.0) ** 2) + 2 * np.exp(-0.5 * ((omega - 150.0) / 5.0) ** 2)
    return omega, density, gap


@pytest.mark.parametrize("T", [50.0, 300.0, 600.0])
def test_the_integrand_summed_over_the_line_is_the_two_phonon_rate(T):
    omega, density, gap = _line()
    calc = SimpleNamespace(data={}, transition_rate={"two_phonon": {}},
                           two_phonon_integrand=TransitionRate.two_phonon_integrand)
    TransitionRate.compute_two_phonon_rates(calc, T, {"1_to_0": (omega, density, gap, 0.75)})
    integrand = TransitionRate.two_phonon_integrand(omega, density, gap, T, 0.75)
    assert integrand.sum() * (omega[1] - omega[0]) == pytest.approx(calc.transition_rate["two_phonon"]["1_to_0"],
                                                                     rel=1e-12)
    # n(w) (n(w - gap) + 1) by hand, with the 4 pi / hbar of Fermi's golden rule for the pair amplitude
    kT = 8.617333262e-2 * T  # meV
    w = omega[omega > 0]
    n = 1 / np.expm1(w / kT)
    m = 1 / np.expm1((w - gap) / kT)
    hbar = 6.582119569e-13  # meV s
    expected = 4 * np.pi / hbar * 0.75 * density[omega > 0] * n * (m + 1)
    assert np.allclose(integrand[omega > 0], expected, rtol=1e-6)


def test_a_cold_crystal_leaves_the_high_peak_out_and_a_hot_one_brings_it_in():
    from spinlabs.gui.thermal import _cumulative_share, _energy_below

    omega, density, gap = _line()
    cold = _cumulative_share(TransitionRate.two_phonon_integrand(omega, density, gap, 100.0))
    hot = _cumulative_share(TransitionRate.two_phonon_integrand(omega, density, gap, 600.0))
    above = omega > 100  # the 150 meV peak: frozen out at 100 K, a quarter of the rate at 600 K
    assert 1 - cold[~above][-1] < 1e-3 and 1 - hot[~above][-1] > 0.15
    assert _energy_below(cold, omega, 0.5) < _energy_below(hot, omega, 0.5)


def _fake_app(root, sessions):
    from spinlabs.gui.theme import PALETTE

    packages = {path: SimpleNamespace(path=path, label=f"NV {path}") for path in sessions}
    app = SimpleNamespace(view_tab=ttk.Frame(root), palette=PALETTE, executor=None, reports=[], saved=[],
                          _tip=lambda *_a: None, production_package_at=packages.get,
                          production_session=lambda package: sessions[package.path], set_status=lambda text: None,
                          _selected_production=lambda: [])
    app.set_report = app.reports.append
    app._save_state = lambda: app.saved.append(True)
    app.active_tab = None
    return app


def _session(scale, asked):
    """A session whose rates and T1 scale with ``scale`` (T1 ~ T^-2 / scale)."""
    from spinlabs.gui.production import Settings

    omega, density, gap = _line()
    temps = Settings(t_max=1000.0).temperatures
    rates = SimpleNamespace(
        temperatures=temps, direct="gaussian",
        rates={"first_order": {"1_to_0": 1e-3 * temps, "1_to_-1": 1e-3 * temps},
               "two_phonon": {"1_to_0": scale * temps**2, "1_to_-1": 2 * scale * temps**2}},
    )
    rates.total = lambda processes: {d: sum(rates.rates[p][d] for p in processes) for d in ("1_to_0", "1_to_-1")}
    lines = {"d1": (omega, scale * density, gap, 1.0, "1_to_0"), "d2": (omega, 2 * scale * density, 2 * gap, 1.0, "1_to_-1")}

    class Session:
        def get(self, kind, settings, *args, executor=None):
            asked.append((kind, settings.pairs, args))
            return {"lines": lines, "rates": rates, "t1": (temps, 1 / (scale * temps**2), "ms_0")}[kind]

    return Session(), temps


def test_one_tab_holds_several_packages_moves_with_the_slider_and_keeps_its_state():
    from spinlabs.gui.production import Settings
    from spinlabs.gui.thermal import T1_VIEWS, ThermalTab

    asked = []
    (ao, temps), (uo, _t) = _session(1.0, asked), _session(0.5, asked)
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.withdraw()
        app = _fake_app(root, {"ao": ao, "uo": uo})
        tab = ThermalTab(root, app, "thermal:1", "Temperature: NV", {"paths": ["ao", "uo"], "temperature": 250})
        app.active_tab = tab
        assert tab.settings.pairs == Settings().pairs == "sqrt-bg"  # the default pair treatment
        assert [e.label for e in tab._ready()] == ["NV ao", "NV uo"]
        assert len({e.color for e in tab.entries}) == 2
        tab.render_current()
        rows = app.reports[-1].rows
        assert [(r["package"], r["transition"]) for r in rows] == [("NV ao", "1 → 0"), ("", "1 → -1"),
                                                                    ("NV uo", "1 → 0"), ("", "1 → -1")]
        assert float(rows[2]["two"]) == pytest.approx(0.5 * float(rows[0]["two"]), rel=1e-3)
        two_250 = float(rows[0]["two"])
        tab.t_var.set(503.0)  # the slider snaps to the rates' 5 K steps
        tab._slid()
        tab._slide_done()
        assert tab.temperature == 505.0
        assert "505 K" in tab._artists["t1_text"].get_text()
        assert float(app.reports[-1].rows[0]["two"]) > two_250  # more phonons at 505 K
        tab.view_var.set(T1_VIEWS["exponent"])  # T1 ~ T^-2: the local exponent is 2
        tab._display_changed()
        assert tab._artists["t1_marks"]["ao"].get_ydata()[0] == pytest.approx(2.0, rel=1e-3)
        tab.view_var.set(T1_VIEWS["ratio"])  # the UO-like entry relaxes half as fast: T1 twice the first's
        tab._display_changed()
        assert tab._artists["t1_marks"]["uo"].get_ydata()[0] == pytest.approx(2.0, rel=1e-6)
        tab.t_text.set("10000")  # typed beyond the range: the hottest temperature
        tab._typed()
        assert tab.temperature == temps[-1]
        assert tab.state() == {"key": "thermal:1", "title": "Temperature: NV", "paths": ["ao", "uo"],
                               "temperature": temps[-1], "scale": "each", "t1_state": tab.t1_state,
                               "t1_view": "ratio", "show_j2": True, "pairs": "sqrt-bg", "t_max": 1000.0}
        assert temps[-1] == 1000.0  # not capped at the comparisons' 600 K
        tab.t_max_text.set("800")  # a lower top: the slider and T follow, computed again
        n_asked = len(asked)
        tab._t_max_typed()
        assert tab.temperature == 800.0 and float(tab.slider.cget("to")) == 800.0 and len(asked) > n_asked
        tab.t_max_text.set("1000")
        tab._t_max_typed()
        tab.pairs_var.set("diagonal")  # another pair treatment: computed again with it
        tab._pairs_changed()
        assert asked[-1][1] == "diagonal" and len(tab._ready()) == 2
        tab.entry_tree.selection_set("0")  # remove the first: the other stays, with its colour
        color = tab.entries[1].color
        tab.remove_selected()
        assert [e.path for e in tab.entries] == ["uo"] and tab.entries[0].color == color
        assert len(tab.canonical_figure(paper=False).axes) == 4
        tab.destroy()
    finally:
        root.destroy()


def test_a_saved_tab_of_one_package_is_restored():
    asked = []
    session, _temps = _session(1.0, asked)
    from spinlabs.gui.thermal import ThermalTab

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.withdraw()
        tab = ThermalTab(root, _fake_app(root, {"x": session}), "thermal:2", "T", {"path": "x"})
        assert [e.path for e in tab.entries] == ["x"] and tab._ready()
        tab.destroy()
    finally:
        root.destroy()
