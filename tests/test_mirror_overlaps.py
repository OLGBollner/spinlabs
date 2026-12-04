"""Overlaps of every mode with all three C3v mirrors (symmetry.mirror_overlaps, irrep_weights)."""

from pathlib import Path

import numpy as np
import pytest

from spinlabs.parsers import parse_phonon_npz
from spinlabs.symmetry import (
    _group_operator_apply,
    _op_mappings,
    align_degenerate_pairs,
    classify_and_pair,
    defect_frame_operations,
    irrep_weights,
    mirror_overlaps,
    symmetrize_degenerate_groups,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NV_64_PHONONS = REPO_ROOT / "NV_64" / "phonon_data.npz"  # plain git blob


@pytest.fixture(scope="module")
def nv64():
    spec = parse_phonon_npz(NV_64_PHONONS)
    labels, groups = classify_and_pair(spec)
    return spec, np.array(labels), groups


def _overlap(spec, k):
    """<e|U_k e> / <e|e> through the group-operator route (independent of _mode_characters)."""
    R = [defect_frame_operations(spec)[k]]
    mapping = _op_mappings(spec, R)
    vecs = np.asarray(spec.eigenvectors, dtype=float)
    return np.array([np.sum(v * _group_operator_apply(mapping, R, v[None])[0]) / np.sum(v * v) for v in vecs])


def test_overlaps_match_operator_route(nv64):
    spec, _, _ = nv64
    s, c3 = mirror_overlaps(spec)
    assert s.shape == (len(spec.frequencies_mev), 3)
    for j, k in enumerate((3, 4, 5)):
        assert np.allclose(s[:, j], _overlap(spec, k), atol=1e-10)
    assert np.allclose(c3, _overlap(spec, 1), atol=1e-10)


def test_overlap_patterns_per_irrep(nv64):
    spec, labels, groups = nv64
    s, c3 = mirror_overlaps(spec)
    assert np.allclose(s[labels == "A1"], 1.0, atol=1e-6)
    assert np.allclose(s[labels == "A2"], -1.0, atol=1e-6)
    e = np.isin(labels, ["Ex", "Ey"])
    assert np.allclose(s[e].sum(axis=1), 0.0, atol=1e-6)
    assert np.allclose((s[e] ** 2).sum(axis=1), 1.5, atol=1e-6)
    for g in groups:  # orthonormal E partners have opposite overlaps
        if len(g) == 2 and labels[g[0]] in ("Ex", "Ey"):
            assert np.allclose(s[g[0]], -s[g[1]], atol=1e-6)


def test_irrep_weights(nv64):
    spec, labels, _ = nv64
    w = irrep_weights(*mirror_overlaps(spec))
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.allclose(w[labels == "A1"], [1, 0, 0], atol=1e-6)
    assert np.allclose(w[labels == "A2"], [0, 1, 0], atol=1e-6)
    assert np.allclose(w[np.isin(labels, ["Ex", "Ey"])], [0, 0, 1], atol=1e-6)


def test_aligned_e_sets_sit_on_one_plane(nv64):
    spec, _, _ = nv64
    aligned = align_degenerate_pairs(symmetrize_degenerate_groups(spec))
    labels = np.array(aligned.symmetries)
    s, _ = mirror_overlaps(aligned)
    # aligned to sigma_v2 (ALIGN_MIRROR): Ex odd (-1, +1/2 on the others), Ey even (+1, -1/2)
    assert np.allclose(s[labels == "Ex"], [0.5, -1.0, 0.5], atol=1e-6)
    assert np.allclose(s[labels == "Ey"], [-0.5, 1.0, -0.5], atol=1e-6)
