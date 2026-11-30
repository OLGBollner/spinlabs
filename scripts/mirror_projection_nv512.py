"""Mirror-projection analysis of the NV- (512) couplings: what the existing projection leaves open.

Reused, not reimplemented:
  * the projection: ZFSManager._mirror_project (config.MIRROR_PROJECTION, production): the forward diagonal
    d2D of every mirror-odd mode (Ex, A2) replaced by its mirror-even part, the mirror per mode from
    symmetry.mirror_parities (sigma_v3 for every NV_512 mode), M = R^T M_cell R in the D0 principal frame;
  * production managers and rates: common.manager_for, common.rates (cached raw and projected rates),
    pipeline.rate_series, common.t1_details, the geometric-mean fill built after the projection;
  * Cambria's Table S1 model: scripts/paper/sq_dq_rates.table_s1.
The only change to the production treatment is the one asked for: the 8 accidentally mixed modes are left
unprojected (production projects the two of them that are mirror-odd, 630 and 631 0-based), by wrapping the
manager instance's _mirror_project. Production code and data are not modified.

Added here: first-order validation, second-order forbidden fractions per parity class, the central-difference
reference check, T1 / Cambria tables for raw vs projected rates, the mixed-mode V^2 share, and the share of
Omega and gamma that reaches the rates through A x E pairs (the route of the A1 diagonals' V2_Delta0).

Mode numbers are 1-based (as the central-difference test file and the manager's debug output); ``idx`` 0-based.
Run from the repo root: python scripts/mirror_projection_nv512.py
Outputs: figures/mirror_projection/{report.md, first_order_<s>.csv, second_order_<s>.csv, central_reference.csv,
rates.csv}.
"""

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts" / "paper", ROOT / "scripts", ROOT / "src"):
    sys.path.insert(0, str(p))

import config as C  # noqa: E402
from common import directional, manager_for, rates, t1_details  # noqa: E402
from sq_dq_rates import table_s1  # noqa: E402

from spinlabs import pipeline  # noqa: E402
from spinlabs.constants import CONSTANTS  # noqa: E402
from spinlabs.symmetry import defect_frame_operations  # noqa: E402

OUT = ROOT / "figures" / "mirror_projection"
SYSTEM = "NV_512"
MHZ = CONSTANTS["MHz2J"]
SIGMA_V3 = 5  # defect_frame_operations: E, C3, C3^2, sigma_v1, sigma_v2, sigma_v3
MIXED = (313, 315, 329, 331, 630, 631, 1396, 1398)  # 0-based, from scripts/classify_mirror_overlaps.py
REF_FILE = ROOT / "data" / "NV_512" / "all_bands" / "20261027" / "NV_512_20261027_conv_test_all.npz"
REF_STEP = 0.05
QUOTE = (100.0, 200.0, 300.0, 400.0, 500.0, 600.0)
CH = ("D0", "D1", "D2")  # V_Delta0 = V_0_0, V_Delta1 = V_0_pm (Omega), V_Delta2 = V_p_m (gamma)
NAME = {"D0": "V_Δ0", "D1": "V_Δ1", "D2": "V_Δ2"}
V2_KEYS = {"D0": "V2_0_0", "D1": "V2_0_pm", "D2": "V2_p_m"}


# ------------------------------------------------------------------ helpers
def channels(X, order):
    """Channel amplitudes of a tensor in the D0 principal frame with the production formulas (ZFSManager):
    first order V00 = |Xzz - (Xxx + Xyy)/2| / 3, V0pm = |(Xxz, Xyz)| / sqrt 2, Vpm = |(Xxx - Xyy, 2 Xxy)| / 2;
    second order (Taylor 1/2) half of each. Evaluated for every channel, whatever the mode's label."""
    v = np.array([abs(X[2, 2] - 0.5 * (X[0, 0] + X[1, 1])) / 3.0,
                  np.hypot(X[0, 2], X[1, 2]) / np.sqrt(2.0),
                  0.5 * np.hypot(X[0, 0] - X[1, 1], 2.0 * X[0, 1])])
    return v if order == 1 else 0.5 * v


def even_odd(X, M):
    """The even part is what ZFSManager._mirror_project returns, (X + M X M^T) / 2; odd = X - even."""
    even = 0.5 * (X + M @ X @ M.T)
    return even, X - even


def stats(values):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if not len(v):
        return "n = 0"
    return (f"n {len(v)}, median {np.median(v):.3g}, p90 {np.percentile(v, 90):.3g}, max {v.max():.3g}, "
            f"> 0.1: {int(np.sum(v > 0.1))}, > 0.5: {int(np.sum(v > 0.5))}")


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def projected_manager(scheme):
    """The production manager (mirror projection on) with the mixed modes left unprojected."""
    mgr, _ = manager_for(SYSTEM, scheme, C.PAIRS, mirror_projection=True)
    production = mgr._mirror_project
    mgr._mirror_project = lambda i, d2D: d2D if i in MIXED else production(i, d2D)
    return mgr


def mode_mirror(mgr, i):
    """(M in the D0 principal frame, overlap chi) of mode i, as ZFSManager._mirror_project builds it."""
    M_cell, chi = mgr._mirror_parities()[i]
    R = mgr.eigen_rotation
    return R.T @ M_cell @ R, chi


def coupling_file(mgr, tmp):
    base = str(Path(tmp) / "coupling")
    mgr.process_both_orders(output_filename=base)
    return f"{base}.npz"


def rate_dict(mgr, path):
    groups = (mgr.spectrum.deg_groups or []) if C.NOGAP else None
    rs = pipeline.rate_series(path, C.TEMPERATURES, sigma=C.SIGMA, has_second_order=True, degenerate_groups=groups,
                              direct=C.DIRECT, spectrum=mgr.spectrum)
    out = {f"{p}:{d}": np.asarray(rs.rates[p][d]) for p in ("first_order", "second_order", "two_phonon")
           for d in rs.directions}
    out["spin"] = rs.spin
    return out


def zero_a_x_e(path, labels, a_irreps=("A1", "A2")):
    """Coupling file with every A x E entry (A in ``a_irreps``) of V2_0_pm and V2_p_m set to 0 (NV_512: all fill)."""
    d = dict(np.load(path, allow_pickle=True))
    lab = np.array([str(x).upper() for x in labels])
    a, e = np.isin(lab, list(a_irreps)), np.isin(lab, ["EX", "EY"])
    axe = (a[:, None] & e[None, :]) | (e[:, None] & a[None, :])
    for k in ("V2_0_pm", "V2_p_m"):
        V = np.array(d[k], dtype=float, copy=True)
        V[axe] = 0.0
        d[k] = V
    np.savez(path, **d)


# ------------------------------------------------------------------ per scheme
def analyse(scheme, L, rate_rows, rerun):
    print(f"== {scheme}")
    raw_mgr, _ = manager_for(SYSTEM, scheme, C.PAIRS, mirror_projection=False)
    d1_raw, *_ = raw_mgr.calculate_first_order_derivatives()
    d2_raw, *_ = raw_mgr.calculate_second_order_derivatives(d1_raw)
    mgr = projected_manager(scheme)
    d1, *_ = mgr.calculate_first_order_derivatives()
    d2_proj, *_ = mgr.calculate_second_order_derivatives(d1)
    labels = [str(x) for x in mgr.spectrum.symmetries]
    freqs = mgr.spectrum.frequencies_mev
    treated = sorted(mgr.treated_modes)

    # mirror checks
    M_v3 = mgr.eigen_rotation.T @ np.asarray(defect_frame_operations(mgr.spectrum)[SIGMA_V3]) @ mgr.eigen_rotation
    D0 = mgr.zfs_relaxed
    not_v3 = [i + 1 for i in treated if not np.allclose(mode_mirror(mgr, i)[0], M_v3, atol=1e-5)]
    chi = {i: mode_mirror(mgr, i)[1] for i in treated}
    clean = [i for i in treated if i not in MIXED]
    # the reused projection is exactly the even part for every projected mode
    proj_dev = max(float(np.linalg.norm(d2_proj[i, i] - even_odd(d2_raw[i, i], M_v3)[0]) / np.linalg.norm(d2_raw[i, i]))
                   for i in clean if chi[i] <= -0.8 and (i, i) in mgr.zfs_tensors_2d and np.any(d2_raw[i, i]))
    untouched = max(float(np.linalg.norm(d2_proj[i, i] - d2_raw[i, i]) / np.linalg.norm(d2_raw[i, i]))
                    for i in treated if (chi[i] > -0.8 or i in MIXED) and (i, i) in mgr.zfs_tensors_2d
                    and np.any(d2_raw[i, i]))

    def cls(i):
        if i in MIXED:
            return "mixed"
        if labels[i] in ("Ex", "Ey"):
            return "E odd" if chi[i] < 0 else "E even"
        return labels[i]

    counts = {c: sum(cls(i) == c for i in treated) for c in ("E odd", "E even", "A1", "A2", "mixed")}
    L += [f"## {scheme}", "", "### Mirror and parities", "",
          f"- M (sigma_v3, D0 principal frame): |M D0 M^T - D0| / |D0| = "
          f"{np.linalg.norm(M_v3 @ D0 @ M_v3.T - D0) / np.linalg.norm(D0):.2e}; det M = {np.linalg.det(M_v3):+.6f}",
          f"- production's per-mode mirror (mirror_parities) is sigma_v3 for "
          f"{len(treated) - len(not_v3)} of {len(treated)} simulated modes" + (f" (not: {not_v3})" if not_v3 else ""),
          f"- |overlap| with sigma_v3 over the simulated non-mixed modes: min {min(abs(chi[i]) for i in clean):.6f}",
          "- simulated modes per class: " + ", ".join(f"{c} {n}" for c, n in counts.items()),
          "- **E even: none simulated.** NV_512 runs one partner per E pair, Ex, odd under sigma_v3 for every pair; "
          "the Ey (even) partners take their twin's (projected) couplings. The unchanged class is A1 only.",
          f"- reused projection = even part: largest relative deviation over projected modes {proj_dev:.1e}; "
          f"unprojected modes (A1, mixed) unchanged to {untouched:.1e}", ""]

    # step 1: first order
    rows1 = []
    for i in treated:
        X = d1_raw[i] / MHZ
        M, _ = mode_mirror(mgr, i)
        ev, od = even_odd(X, M)
        allowed, forb = (ev, od) if chi[i] > 0 else (od, ev)
        f, a, x = channels(forb, 1), channels(allowed, 1), channels(X, 1)
        rows1.append({"mode": i + 1, "idx": i, "label": labels[i], "cls": cls(i), "E_meV": float(freqs[i]),
                      **{f"{c}_{k}": float(v[n]) for n, c in enumerate(CH) for k, v in (("full", x), ("allowed", a), ("forb", f))},
                      **{f"{c}_frac": float(f[n] / x[n]) if x[n] > 0 else float("nan") for n, c in enumerate(CH)}})
    write_csv(OUT / f"first_order_{scheme}.csv", rows1)
    L += ["### Step 1: first-order validation", "",
          "Forbidden = even part for mirror-odd modes (E odd, A2), odd part for A1. V_Δ0 is mirror-even for any "
          "tensor (zz and xx + yy are unchanged by a vertical mirror): for mirror-odd modes all of V_Δ0 is "
          "forbidden (fraction 1 by construction, its size is the check), for A1 none of it. V_Δ1 and V_Δ2 have one "
          "even and one odd component each: their fractions are the test.", ""]
    for c_ in ("E odd", "A1", "A2", "mixed"):
        sel = [r for r in rows1 if r["cls"] == c_]
        for c in ("D1", "D2"):
            L.append(f"- {c_}, {NAME[c]}: " + stats([r[f'{c}_frac'] for r in sel]))
    e_odd = [r for r in rows1 if r["cls"] == "E odd"]
    scale = float(np.median([max(r["D1_full"], r["D2_full"]) for r in e_odd]))
    a2 = [max(r["D0_full"], r["D1_full"], r["D2_full"]) for r in rows1 if r["cls"] == "A2"]
    e_d0 = [r["D0_full"] / max(r["D1_full"], r["D2_full"]) for r in e_odd if max(r["D1_full"], r["D2_full"]) > 0]
    zero = {c_: [r["mode"] for r in rows1 if r["cls"] == c_ and max(r["D0_full"], r["D1_full"], r["D2_full"]) == 0]
            for c_ in ("E odd", "A1", "A2", "mixed")}
    L += ["- first-order tensor exactly zero (no first-order derivative): "
          + ", ".join(f"{c_} {len(v)}" + (f" ({v[:10]}{' ...' if len(v) > 10 else ''})" if v else "")
                      for c_, v in zero.items())]
    a1_c3 = [np.hypot(r["D1_full"], r["D2_full"]) / r["D0_full"] for r in rows1 if r["cls"] == "A1" and r["D0_full"] > 0]
    med = {c: float(np.nanmedian([r[f"{c}_frac"] for r in e_odd])) for c in ("D1", "D2")}
    ok = max(med.values()) <= 0.05
    L += [f"- A2 tensors (must vanish): largest channel median {np.median(a2):.3g}, max {np.max(a2):.3g} MHz, "
          f"against a median E-odd channel of {scale:.3g} MHz",
          "- E odd, V_Δ0 (forbidden as a whole) / the mode's largest channel: " + stats(e_d0),
          "- A1, C3 check (not a mirror test): |(V_Δ1, V_Δ2)| / V_Δ0: " + stats(a1_c3), "",
          f"**Median E-odd forbidden fraction: V_Δ1 {med['D1']:.3g}, V_Δ2 {med['D2']:.3g}: "
          f"{'passes' if ok else 'FAILS'} (threshold 0.05).**", ""]
    if not ok:
        (OUT / "report.md").write_text("\n".join(L) + "\n")
        raise SystemExit(f"{scheme}: first-order validation failed {med}; stopped")

    # step 2: second order
    rows2 = []
    for i in treated:
        if (i, i) not in mgr.zfs_tensors_2d:
            continue
        Y = d2_raw[i, i] / MHZ
        ev, od = even_odd(Y, mode_mirror(mgr, i)[0])
        x, a, f, p = channels(Y, 2), channels(ev, 2), channels(od, 2), channels(d2_proj[i, i] / MHZ, 2)
        rows2.append({"mode": i + 1, "idx": i, "label": labels[i], "cls": cls(i), "E_meV": float(freqs[i]),
                      **{f"{c}_{k}": float(v[n]) for n, c in enumerate(CH)
                         for k, v in (("full", x), ("allowed", a), ("forb", f), ("projected", p))},
                      **{f"{c}_frac": float(f[n] / x[n]) if x[n] > 0 else float("nan") for n, c in enumerate(CH)}})
    write_csv(OUT / f"second_order_{scheme}.csv", rows2)
    L += ["### Step 2: second-order forbidden fractions (forward diagonals)", "",
          "Every diagonal is mirror-even (s^2 = +1): forbidden = odd part; V_Δ0 has none by construction. For flipped "
          "modes (E odd, A2; the mirror maps Q onto -Q) the forward error Q D''' + ... is mirror-odd and all of it "
          "is in the forbidden part, which the projection removes; for unchanged modes (A1) it is mirror-even and "
          "stays. Random noise splits about evenly between the even and the odd component of V_Δ1 and V_Δ2 for every "
          "mode (pure noise reads near 0.7); a fraction near 1 with |V| far above the noise is forward error.", ""]
    for c_ in ("E odd", "A2", "A1", "mixed"):
        sel = [r for r in rows2 if r["cls"] == c_]
        for c in ("D1", "D2"):
            L.append(f"- {c_}, {NAME[c]}: " + stats([r[f'{c}_frac'] for r in sel]))
    L.append("- A1 diagonals: V_Δ1 and V_Δ2 are also C3-forbidden (A1 x A1 = A1); production keeps only their V_Δ0, "
             "so these fractions measure noise, not a coupling that enters the rates.")
    for c in ("D1", "D2"):
        top = sorted(rows2, key=lambda r: -r[f"{c}_forb"])[:20]
        L += ["", f"20 largest forbidden parts, {NAME[c]} (MHz):", "",
              "| mode | class | E (meV) | full | allowed | forbidden | fraction |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['mode']} | {r['cls']} | {r['E_meV']:.2f} | {r[f'{c}_full']:.4g} | {r[f'{c}_allowed']:.4g} | "
              f"{r[f'{c}_forb']:.4g} | {r[f'{c}_frac']:.3f} |" for r in top]
    L.append("")

    # step 3: central reference (AO: the test runs are all-bands)
    if scheme == "AO":
        L += central_reference(mgr, d2_raw, d2_proj)

    # step 4: rates
    raw = rates(SYSTEM, scheme, mirror_projection=False)
    prod = rates(SYSTEM, scheme)
    with tempfile.TemporaryDirectory() as tmp:
        path = coupling_file(projected_manager(scheme), tmp)
        V2 = {c: np.asarray(np.load(path)[k], dtype=float) / MHZ for c, k in V2_KEYS.items()}
        proj = rate_dict(mgr, path)
        saved = dict(np.load(path, allow_pickle=True))
        zero_a_x_e(path, labels, ("A1",))
        no_a1e = rate_dict(mgr, path)
        np.savez(path, **saved)
        zero_a_x_e(path, labels)
        no_axe = rate_dict(mgr, path)
    dirs = {"raw": directional(raw), "production": directional(prod), "projected": directional(proj),
            "projected, no A x E": directional(no_axe), "projected, no A1 x E": directional(no_a1e)}
    T = C.TEMPERATURES
    idx = [int(np.flatnonzero(np.isclose(T, t))[0]) for t in QUOTE]
    s1 = table_s1(T)
    t1 = {(k, st): np.asarray(t1_details(T, dirs[k], st)[0], dtype=float)
          for k in ("raw", "production", "projected") for st in ("ms_0", "ms_1")}
    L += ["### Step 4: rates", "",
          "raw: no projection (cached); production: config.MIRROR_PROJECTION (cached; projects the mixed modes "
          "630/631 too); projected: the production projection with the 8 mixed modes unprojected, fill built from "
          "the projected diagonals. Ω = 0 -> +1, γ = +1 -> -1 (1/s), direct + two-phonon.", "",
          "| T (K) | Ω raw | Ω projected | proj/raw | proj/prod | γ raw | γ projected | proj/raw | proj/prod |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, Tq in zip(idx, QUOTE):
        o, g = {k: dirs[k]["0_to_1"][i] for k in dirs}, {k: dirs[k]["1_to_-1"][i] for k in dirs}
        L.append(f"| {Tq:g} | {o['raw']:.4g} | {o['projected']:.4g} | {o['projected'] / o['raw']:.3f} | "
                 f"{o['projected'] / o['production']:.4f} | {g['raw']:.4g} | {g['projected']:.4g} | "
                 f"{g['projected'] / g['raw']:.3f} | {g['projected'] / g['production']:.4f} |")
    L += ["", "| T (K) | T1 ms0 raw | T1 ms0 proj | T1 ms0 prod | T1 ms±1 raw | T1 ms±1 proj | T1 ms±1 prod |",
          "|---|---|---|---|---|---|---|"]
    for i, Tq in zip(idx, QUOTE):
        L.append(f"| {Tq:g} | " + " | ".join(f"{t1[(k, st)][i]:.4g}" for st in ("ms_0", "ms_1")
                                            for k in ("raw", "projected", "production")) + " |")
    L += ["", "Relative to Cambria et al. (2023) Table S1 (fit to experiment):", "",
          "| T (K) | Ω raw / S1 | Ω proj / S1 | γ raw / S1 | γ proj / S1 |", "|---|---|---|---|---|"]
    for i, Tq in zip(idx, QUOTE):
        L.append(f"| {Tq:g} | {dirs['raw']['0_to_1'][i] / s1['Omega'][i]:.3f} | "
                 f"{dirs['projected']['0_to_1'][i] / s1['Omega'][i]:.3f} | "
                 f"{dirs['raw']['1_to_-1'][i] / s1['gamma'][i]:.3f} | {dirs['projected']['1_to_-1'][i] / s1['gamma'][i]:.3f} |")
    axe = {(n, w): [1 - dirs[f"projected, no {w}"][d][i] / dirs["projected"][d][i] for i in idx]
           for n, d in (("Ω", "0_to_1"), ("γ", "1_to_-1")) for w in ("A x E", "A1 x E")}
    L += ["", "Share of the projected rate carried by A x E pairs (fill sqrt(V00_A V_E): the route of the A diagonals' "
          "V2_Δ0 into Ω and γ), and by the A1 x E pairs alone (the A1 V2_Δ0 keeps its forward error; the A2 one, a "
          "flipped mode's mirror-even channel, does not carry it), 100-600 K:", ""]
    L += [f"- {n}, {w}: " + ", ".join(f"{v:.2f}" for v in vals) for (n, w), vals in axe.items()]
    L.append("")

    # step 5: mixed share
    mask = np.zeros(V2["D0"].shape[0], bool)
    mask[list(MIXED)] = True
    parts = []
    for c, V in V2.items():
        dg = np.diag(V) ** 2
        rowcol = np.sum(V[mask] ** 2) + np.sum(V[:, mask] ** 2) - np.sum(V[np.ix_(mask, mask)] ** 2)
        parts.append(f"{NAME[c]}: diagonal {dg[mask].sum() / dg.sum():.2%}, their rows and columns (fill included) "
                     f"{rowcol / np.sum(V ** 2):.2%}")
    L += ["### Step 5: share of the summed second-order V^2 carried by the 8 mixed modes", "", "- " + "; ".join(parts), ""]

    for i, Tq in zip(idx, QUOTE):
        rate_rows.append({"scheme": scheme, "T_K": Tq, **{f"Omega {k}": dirs[k]["0_to_1"][i] for k in dirs},
                          **{f"gamma {k}": dirs[k]["1_to_-1"][i] for k in dirs},
                          **{f"T1 {st} {k}": t1[(k, st)][i] for k, st in t1},
                          "Omega S1": s1["Omega"][i], "gamma S1": s1["gamma"][i]})
    rerun[scheme] = (rows2, axe)


def central_reference(mgr, d2_raw, d2_proj):
    d = np.load(REF_FILE, allow_pickle=True)
    R = mgr.eigen_rotation
    perts = [float(p) for p in d["perts"]]
    d0 = R.T @ np.asarray(d["d0"], dtype=float) @ R
    rows, L = [], ["### Step 3: central-difference reference (AO)", "",
                   f"`{REF_FILE.relative_to(ROOT)}`: single-mode +-Q runs (all bands). Central (D(Q) + D(-Q) - 2 D0) / q^2 "
                   f"in the package's D0 principal frame, q scaled from the package's q at step {REF_STEP:g}; reference "
                   f"value: central at Q = {REF_STEP:g}. 'production' = raw forward d2D of the package, 'projected' = "
                   "the reused projection (unchanged for A1).", ""]
    for k, m1 in enumerate(int(m) for m in d["modes"]):
        i = m1 - 1
        T = {p: R.T @ np.asarray(d["tensors"][k, j], dtype=float) @ R for j, p in enumerate(perts)}
        q0 = float(mgr.zfs_tensors[i]["pert"])
        D_pkg = mgr.zfs_tensors[i]["tensor"] / MHZ
        dev = {sg: np.linalg.norm(D_pkg - T[sg * REF_STEP]) / np.linalg.norm(D_pkg - mgr.zfs_relaxed / MHZ) for sg in (1, -1)}
        sg = min(dev, key=dev.get)
        V = {"production (forward, raw)": channels(d2_raw[i, i] / MHZ, 2),
             "projected": channels(d2_proj[i, i] / MHZ, 2),
             "test runs, forward, Q = 0.05": channels((T[sg * 2 * REF_STEP] - 2 * T[sg * REF_STEP] + d0) / q0**2, 2)}
        for Q in sorted({abs(p) for p in perts}):
            V[f"central, Q = {Q:g}"] = channels((T[Q] + T[-Q] - 2 * d0) / (q0 * Q / REF_STEP) ** 2, 2)
        ref = V[f"central, Q = {REF_STEP:g}"]
        label = str(mgr.spectrum.symmetries[i])
        L += [f"Mode {m1} ({label}, {mgr.spectrum.frequencies_mev[i]:.2f} meV; package D(+Q) matches the test's "
              f"D({'+' if sg > 0 else '-'}Q) to {dev[sg]:.1e} of the change, other sign {dev[-sg]:.1e}; "
              f"|D0 test - D0 package| = {np.linalg.norm(d0 - mgr.zfs_relaxed / MHZ):.2g} MHz):", "",
              "| value | V_Δ0 | V_Δ1 | V_Δ2 | / central V_Δ0 | / central V_Δ1 | / central V_Δ2 |", "|---|---|---|---|---|---|---|"]
        for name, v in V.items():
            r = [x / y if y > 0 else float("nan") for x, y in zip(v, ref)]
            L.append(f"| {name} | " + " | ".join(f"{x:.4g}" for x in v) + " | " + " | ".join(f"{x:.3f}" for x in r) + " |")
            rows.append({"mode": m1, "label": label, "value": name, **{f"{c} MHz": float(x) for c, x in zip(CH, v)},
                         **{f"{c} / central": float(x) for c, x in zip(CH, r)}})
        L.append("")
    write_csv(OUT / "central_reference.csv", rows)
    return L


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Mirror-projection analysis, NV- (512)", "",
         "Generated by scripts/mirror_projection_nv512.py. Packages: "
         + ", ".join(f"{s} `{C.package(SYSTEM, s).relative_to(ROOT)}`" for s in C.SCHEMES)
         + f". Production settings: sigma {C.SIGMA:g} meV, {C.DIRECT} direct rate, direct + two-phonon, zero-gap "
         f"pairs excluded, pairs '{C.PAIRS}' (computed diagonals + geometric-mean fill). Mode numbers 1-based.", "",
         "<!-- SUMMARY -->", ""]
    rate_rows, rerun = [], {}
    for scheme in C.SCHEMES:
        analyse(scheme, L, rate_rows, rerun)
    write_csv(OUT / "rates.csv", rate_rows)
    L += ["## Rerun candidates", "",
          "Flipped modes (E odd, A2): the projection removes the forward error exactly at leading order; the size of "
          "the removed part (|full - projected| in V_Δ1, V_Δ2) shows where the response is most nonlinear. Unchanged "
          "modes: E even none simulated (they inherit the projected Ex value); A1 modes enter Ω and γ only through "
          "their V2_Δ0 in the A x E fill, where the forward error stays: ranked by V2_Δ0.", ""]
    for scheme, (rows2, _) in rerun.items():
        for c in ("D1", "D2"):
            top = sorted((r for r in rows2 if r["cls"] in ("E odd", "A2")),
                         key=lambda r: -abs(r[f"{c}_full"] - r[f"{c}_projected"]))[:10]
            L.append(f"- {scheme}, flipped, largest |full - projected| {NAME[c]}: " + ", ".join(
                f"{r['mode']} ({r['cls']}, {r['E_meV']:.1f} meV, {r[f'{c}_full']:.3g} -> {r[f'{c}_projected']:.3g})"
                for r in top))
        top = sorted((r for r in rows2 if r["cls"] == "A1"), key=lambda r: -r["D0_full"])[:10]
        L.append(f"- {scheme}, A1, largest V2_Δ0: " + ", ".join(
            f"{r['mode']} ({r['E_meV']:.1f} meV, {r['D0_full']:.3g} MHz)" for r in top))
        top = sorted((r for r in rows2 if r["cls"] == "A1"), key=lambda r: -r["D1_allowed"])[:10]
        L.append(f"- {scheme}, A1, largest allowed (mirror-even) V2_Δ1, not used by production (C3-forbidden): " + ", ".join(
            f"{r['mode']} ({r['E_meV']:.1f} meV, {r['D1_allowed']:.3g} MHz)" for r in top))
    L.append("")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("written", OUT / "report.md")


if __name__ == "__main__":
    main()
