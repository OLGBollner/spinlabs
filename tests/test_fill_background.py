"""The background fill: fill_offdiag_from_diagonal with v00_local, and the sqrt-bg pair treatments."""
import numpy as np

from spinlabs.pipeline import PAIR_MODES, _PAIR_FILL
from spinlabs.zfs_manager import fill_offdiag_from_diagonal


def _couplings():
    labels = ["A1", "A1", "Ex", "Ey"]
    v00 = np.diag([4.0, 9.0, 1.0, 1.0])
    vpm = np.diag([0.0, 0.0, 16.0, 16.0])
    v0pm = np.diag([0.0, 0.0, 25.0, 25.0])
    return labels, v00, vpm, v0pm


def test_without_local_part_the_fill_is_the_geometric_mean():
    labels, v00, vpm, v0pm = _couplings()
    fill_offdiag_from_diagonal(labels, set(), v00, vpm, v0pm)
    assert np.isclose(v00[0, 1], 6.0)  # sqrt(4 * 9)
    assert np.isclose(vpm[0, 2], np.sqrt(4.0 * 16.0))  # A x E: sqrt(V00_aa V_ee)


def test_local_part_replaces_the_v00_diagonal_everywhere_the_fill_uses_it():
    labels, v00, vpm, v0pm = _couplings()
    local = np.array([1.0, 4.0, 0.25, 0.25])
    fill_offdiag_from_diagonal(labels, set(), v00, vpm, v0pm, v00_local=local)
    assert np.isclose(v00[0, 1], 2.0)  # sqrt(1 * 4)
    assert np.isclose(vpm[0, 2], np.sqrt(1.0 * 16.0))  # the A side from the local part
    assert np.isclose(vpm[2, 3], 16.0) and np.isclose(v0pm[2, 3], 25.0)  # E x E spin-flip unchanged
    assert np.isclose(v00[0, 0], 4.0)  # the diagonal itself is left alone


def test_bg_pair_treatments_fill():
    assert {"sqrt-bg", "diagonal-sqrt-bg"} <= set(PAIR_MODES)
    assert _PAIR_FILL["sqrt-bg"] and _PAIR_FILL["diagonal-sqrt-bg"]


def test_every_pair_treatment_has_a_gui_style_and_marker():
    from spinlabs.gui import production_plots as pplots

    assert set(PAIR_MODES) <= set(pplots.PAIR_STYLES) and set(PAIR_MODES) <= set(pplots.PAIR_MARKERS)
