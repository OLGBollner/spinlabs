#!/usr/bin/env bash
# Regenerate every paper figure and the manifest / numbers files (numbers.md, numbers_vsi.md), in the order M1-M5, SQ/DQ rates, S1-S7, F1-F4.
# Run from the repo root. Cached rates live in figures/out/cache/: delete it after a code or data change.
set -euo pipefail
cd "$(dirname "$0")/../.."
for s in m1_zfs_table m2_nv_t1 m3_rho m4_t1_vv_clv m5_vsi_t1 sq_dq_rates s1_coupling_scatter s2_s3_spectral s4_t1_vs_sigma s5_fill_ratio s6_debye s7_cambria_comparison f1_sic_rates f2_finite_size_nv f3_vsi_levels f4_finite_size_vsi vsi_numbers build_reports; do
    echo "== $s"
    python "scripts/paper/$s.py"
done
