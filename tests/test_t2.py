"""Phonon-limited T2: the pure dephasing of the Delta0 channel, the relaxation part and the D(T) cross-check."""

import numpy as np
import pytest

from spinlabs import pipeline
from spinlabs.constants import CONSTANTS
from spinlabs.models import SpinPhononCouplingData, ZFSTensor
from spinlabs.transition_rate import Phonons, TransitionRate
from test_transition_rate_grid import FREQS_MEV, MEV, SIGMA, T, _calculator, _line_integral


def test_dephasing_pair_weight_matches_the_exact_matrix_element():
    """The noise of the splitting of levels a and b is X = dF sum_ij V2_ij q_i q_j (V2 holds the Taylor 1/2, so a
    pair i != j enters twice). Absorbing i and emitting j has |<n_i - 1, n_j + 1| X |n_i, n_j>|^2; the coherence
    decays at half the golden-rule rate of such events. pure_dephasing_rate gives a pair 2 pi / hbar dF^2 w_ij
    n_i (n_j + 1): so dF^2 w_ij n_i (n_j + 1) must be half of |X_fi|^2."""
    nmax, n_a, n_e = 5, 2, 1
    b = np.diag(np.sqrt(np.arange(1, nmax)), 1)
    q = b + b.T
    eye = np.eye(nmax)
    qa, qe = np.kron(q, eye), np.kron(eye, q)
    v = np.array([[0.7, 0.3], [0.3, -1.1]])  # V2_00 of the two modes (signed: the sign must not matter)
    dF = 3.0  # F_z(+1) - F_z(0)
    x = dF * (v[0, 0] * qa @ qa + v[0, 1] * qa @ qe + v[1, 0] * qe @ qa + v[1, 1] * qe @ qe)

    def ket(k1, k2):
        out = np.zeros(nmax * nmax)
        out[k1 * nmax + k2] = 1.0
        return out

    m2 = abs(ket(n_a - 1, n_e + 1) @ x @ ket(n_a, n_e)) ** 2
    w = TransitionRate.pair_weights(v)[0, 1]
    assert dF**2 * w * n_a * (n_e + 1) == pytest.approx(0.5 * m2, rel=1e-12)


@pytest.mark.parametrize("temp", [60.0, T])
def test_pure_dephasing_is_half_df2_times_the_raman_integral_at_zero_gap(temp):
    calc = _calculator()
    calc.data_2ph = calc.data
    reference = _line_integral(calc, "V2_0_0", 0.0, temp)  # 2 pi / hbar int sum |M|^2 G G n (n + 1), every pair
    groups = [[0, 1], [2], [3], [4]]
    kept = calc.dephasing_lines(SIGMA, degenerate_groups=None, zero_gap_groups=groups)
    assert calc.pure_dephasing_rate(temp, kept["line"], 1.0, 0.0) == pytest.approx(0.5 * 9 * reference, rel=2e-3)
    assert calc.pure_dephasing_rate(temp, kept["line"], 0.0, -1.0) == pytest.approx(0.5 * 9 * reference, rel=2e-3)
    assert calc.pure_dephasing_rate(temp, kept["line"], 1.0, -1.0) == 0.0  # dF = 0: moved alike
    # the zero-gap pairs left out: (i, i) and the degenerate pair (0, 1) at 30 meV
    zero_gap = TransitionRate.symmetry_zero_gap_pairs(len(FREQS_MEV), groups)
    left_out = calc.dephasing_lines(SIGMA, degenerate_groups=groups)
    without = _line_integral(calc, "V2_0_0", 0.0, temp, keep=~zero_gap)
    only = _line_integral(calc, "V2_0_0", 0.0, temp, keep=zero_gap)
    assert calc.pure_dephasing_rate(temp, left_out["line"], 1.0, 0.0) == pytest.approx(4.5 * without, rel=2e-3)
    assert calc.pure_dephasing_rate(temp, left_out["zero_gap"], 1.0, 0.0) == pytest.approx(4.5 * only, rel=2e-3)
    assert calc.pure_dephasing_rate(temp, kept["zero_gap"], 1.0, 0.0) == pytest.approx(4.5 * only, rel=2e-3)


def test_coherence_levels():
    assert pipeline.coherence_levels(1.0, pipeline.T2_COHERENCES[0]) == (1.0, 0.0)
    assert pipeline.coherence_levels(1.0, pipeline.T2_COHERENCES[1]) == (1.0, -1.0)
    assert pipeline.coherence_levels(1.5, pipeline.T2_COHERENCES[0]) == (1.5, 0.5)
    assert pipeline.coherence_levels(1.5, pipeline.T2_COHERENCES[1]) == (1.5, -1.5)
    with pytest.raises(ValueError, match="only coherence"):
        pipeline.coherence_levels(0.5, pipeline.T2_COHERENCES[0])
    assert pipeline.coherence_key(0.0, 1.0) == pipeline.coherence_key(1.0, 0.0) == "1_and_0"


def test_zero_gap_switch_is_shared_and_diagonal_always_keeps_them():
    assert pipeline.zero_gap_pairs_left_out("sqrt")
    assert not pipeline.zero_gap_pairs_left_out("sqrt", keep_zero_gap=True)
    assert not pipeline.zero_gap_pairs_left_out("diagonal")  # nothing but (i, i) pairs: always kept


def _series(omega, gamma, dephasing):
    """A rate series of S = 1 with Omega = W(0 -> +-1) = W(+-1 -> 0) and gamma = W(+1 <-> -1)."""
    temps = np.array([100.0, 300.0])
    rates = {d: np.full(2, omega) for d in ("0_to_1", "0_to_-1", "1_to_0", "-1_to_0")}
    rates.update({"1_to_-1": np.full(2, gamma), "-1_to_1": np.full(2, gamma)})
    zero = {d: np.zeros(2) for d in rates}
    return pipeline.RateSeries(temps, {"first_order": rates, "second_order": zero, "two_phonon": zero}, {}, 1.0, 0.012,
                               dephasing={"1_and_0": np.full(2, dephasing), "0_and_-1": np.full(2, dephasing),
                                          "1_and_-1": np.zeros(2)},
                               dephasing_zero_gap={k: np.zeros(2) for k in ("1_and_0", "0_and_-1", "1_and_-1")})


def test_t2_relaxation_part_is_half_the_decay_out_of_both_levels():
    omega, gamma, phi = 2.0, 5.0, 7.0
    sq = pipeline.t2_series(_series(omega, gamma, phi), 1.0, 0.0)
    assert np.allclose(sq.relaxation, (3 * omega + gamma) / 2) and np.allclose(sq.dephasing, phi)
    assert np.allclose(sq.t2, 1 / ((3 * omega + gamma) / 2 + phi))
    dq = pipeline.t2_series(_series(omega, gamma, phi), -1.0, 1.0)
    assert dq.levels == (1.0, -1.0) and np.allclose(dq.relaxation, omega + gamma) and np.allclose(dq.dephasing, 0)
    with pytest.raises(ValueError, match="second-order"):
        pipeline.t2_series(pipeline.RateSeries(np.array([1.0]), {}, {}, 1.0, 0.0), 1.0, 0.0)


def test_rate_series_gives_t2_at_most_twice_t1():
    data = _coupling()
    series = pipeline.rate_series(data, [50.0, 150.0, 300.0], sigma=SIGMA, has_second_order=True,
                                  degenerate_groups=[[0, 1], [2], [3], [4]])
    assert set(series.dephasing) == {"1_and_0", "1_and_-1", "0_and_-1"} and not series.zero_gap_kept
    assert np.all(series.dephasing["1_and_-1"] == 0) and np.all(series.dephasing["1_and_0"] > 0)
    sq = pipeline.t2_series(series, 1.0, 0.0)
    directional = series.directional(pipeline.PRODUCTION_PROCESSES)
    out_of_0 = directional["0_to_1"] + directional["0_to_-1"]
    assert np.all(sq.t2 <= 2 / out_of_0 + 1e-30)  # 1/T2 >= relaxation >= half the decay of one level
    kept = pipeline.rate_series(data, [300.0], sigma=SIGMA, has_second_order=True, degenerate_groups=None)
    assert kept.zero_gap_kept and kept.dephasing["1_and_0"][0] > series.dephasing["1_and_0"][-1]


def _coupling(diag_tensors=None, deg=None):
    n = len(FREQS_MEV)
    rng = np.random.default_rng(0)
    v2 = rng.uniform(0.5, 1.5, (n, n))
    v2 = (v2 + v2.T) / 2
    return SpinPhononCouplingData(
        order=2, defect="NV", cell_size=64, pert_scale=0.1, calc_method="AO", frequencies=FREQS_MEV * MEV,
        frequency_unit="J", ground_state_zfs=ZFSTensor(matrix=np.diag([-1.0, -1.0, 2.0]) * 0.004 * MEV, unit="J"),
        V_0_0=np.linspace(1.0, 2.0, n) * MEV, V_p_m=np.linspace(2.0, 1.0, n) * MEV,
        V_0_pm=np.linspace(1.5, 0.5, n) * MEV, V2_0_0=v2 * MEV, V2_p_m=2 * v2 * MEV, V2_0_pm=3 * v2 * MEV,
        coupling_unit="J", symmetries=["Ex", "Ey", "A1", "A1", "A1"], iprs=np.full(n, 0.2),
        zfs_2nd_derivs=diag_tensors, derivs_unit="J",
    )


def _tensors(signs):
    """Second-derivative tensors whose diagonal (i, i) has d2D_zz - (d2D_xx + d2D_yy) / 2 of the given sign (0: no
    run, all zero)."""
    n = len(signs)
    t = np.zeros((n, n, 3, 3))
    for i, s in enumerate(signs):
        t[i, i] = np.diag([-1.0, -1.0, 2.0]) * s * MEV
    return t


def test_signed_diagonal_takes_its_sign_from_the_tensors():
    data = _coupling(_tensors([1, 0, -1, 1, 0]))
    magnitude = np.abs(np.diag(data.V2_0_0))
    signed, unsigned = pipeline.signed_diagonal_v00(data, deg_groups=[[0, 1], [2], [3], [4]])
    assert np.allclose(signed, magnitude * np.array([1, 1, -1, 1, 0]))  # mode 1 from its twin 0
    assert unsigned == 1  # mode 4: no tensor, no twin
    no_tensors, unsigned = pipeline.signed_diagonal_v00(_coupling(None))
    assert np.all(no_tensors == 0) and unsigned == len(FREQS_MEV)


def test_thermal_shift_is_six_sum_s_n():
    data = _coupling(_tensors([1, 1, -1, 1, -1]))
    signed, _ = pipeline.signed_diagonal_v00(data)
    shift = pipeline.zfs_thermal_shift(data, [0.0, 150.0, 300.0])
    to_mhz = MEV / CONSTANTS["MHz2J"]
    for T_, value in zip(shift.temperatures, shift.shift_mhz):
        expected = 6 * np.sum(signed / MEV * Phonons.bose_einstein(FREQS_MEV, T_)) * to_mhz
        assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert shift.shift_mhz[0] == 0.0 and shift.n_unsigned == 0
    assert shift.zero_point_mhz == pytest.approx(3 * np.sum(signed / MEV) * to_mhz)
    flipped = pipeline.zfs_thermal_shift(_coupling(-_tensors([1, 1, -1, 1, -1])), [300.0])
    assert flipped.shift_mhz[0] == pytest.approx(-shift.shift_mhz[2])  # the sign follows the tensors
