"""Regression of the post-processing numbers on a small real data set: any commit that changes them fails here.

The fixture (tests/data/regression) is a real NV- 64-atom set: the AO and UO coupling packages (second-order,
forward differences, step 0.1) and the phonon spectrum they were displaced along. Each case runs the production
path of ``spinlabs run`` (pipeline.coupling_manager -> ZFSManager.process_both_orders -> pipeline.rate_series
with the PRODUCTION_* settings -> pipeline.t1_details) and compares the ZFS, the directional rates per process
and T1 with the stored reference (NV_64_reference.json).

After an intended change of the numbers, regenerate the reference and commit it with the change:

    SPINLABS_UPDATE_REGRESSION=1 pytest tests/test_regression_numbers.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from spinlabs import pipeline

FIXTURES = Path(__file__).resolve().parent / "data" / "regression"
PHONONS = FIXTURES / "NV_64_phonon_data.npz"
REFERENCE = FIXTURES / "NV_64_reference.json"
CASES = {"NV_64 AO": "NV_64_AO.npz", "NV_64 UO": "NV_64_UO.npz"}
TEMPS = [10.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 500.0, 600.0]
INIT_STATE = "ms_0"
RTOL = 1e-6  # floating-point noise across platforms is far below this; any change of the physics is far above


def compute(case: str, tmp_path: Path) -> dict:
    """ZFS (meV), directional rates per process (1/s) and T1 (s, population fit) of one case at TEMPS."""
    manager, _ = pipeline.coupling_manager(raw_zfs_file=FIXTURES / CASES[case], phonon_file=PHONONS)
    base = tmp_path / "coupling"
    manager.process_both_orders(output_filename=str(base))
    series = pipeline.rate_series(
        f"{base}.npz", TEMPS, sigma=pipeline.DEFAULT_SIGMA_MEV, has_second_order=True,
        degenerate_groups=manager.spectrum.deg_groups or [], direct=pipeline.PRODUCTION_DIRECT,
        spectrum=manager.spectrum,
    )
    t1, _, _ = pipeline.t1_details(series.temperatures, series.directional(pipeline.PRODUCTION_PROCESSES),
                                   INIT_STATE, series.spin)
    return {
        "temperatures": series.temperatures.tolist(),
        "zfs_mev": series.zfs_mev,
        "rates": {p: {d: v.tolist() for d, v in series.rates[p].items()} for p in pipeline.PRODUCTION_PROCESSES},
        f"t1_{INIT_STATE}": t1.tolist(),
    }


def _flatten(tree: dict, prefix: str = "") -> dict[str, np.ndarray]:
    out = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}/"))
        else:
            out[name] = np.atleast_1d(np.asarray(value, dtype=float))
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_post_processing_numbers_unchanged(case, tmp_path):
    result = compute(case, tmp_path)
    if os.environ.get("SPINLABS_UPDATE_REGRESSION"):
        reference = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}
        reference[case] = result
        REFERENCE.write_text(json.dumps(reference, indent=1, sort_keys=True) + "\n")
        pytest.skip(f"reference of {case} rewritten")
    expected = _flatten(json.loads(REFERENCE.read_text())[case])
    got = _flatten(result)
    assert sorted(got) == sorted(expected), "the set of reported quantities changed"
    for name, want in expected.items():
        np.testing.assert_allclose(got[name], want, rtol=RTOL, atol=0.0, err_msg=f"{case}: {name}")
