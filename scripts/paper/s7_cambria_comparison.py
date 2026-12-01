"""S7: NV- (512) AO against Cambria et al., PRL 130, 256903 (2023): spectral functions and two-phonon rates.

A sanity check that does not depend on how either side counts E partners or normalizes its spectral functions:
(a) the second-order spectral functions, ours defined by the rate they give through Cambria's Eq. S14,
    Gamma = (4 pi / hbar) int n (n + 1) J2(E, E) dE: sqrt J2 = sqrt2 sum_l |V^(ll)| g(E - E_l), our diagonal couplings
    (q = b + b^dagger, both E partners as separate modes), Gaussian sigma 7.5 meV as theirs; against their Fig. 3
    curves (digitized, read against the left axis, rescaled by the measured 188.5 / 251.07 to the right axis);
(b, c) the two-phonon Omega (0 -> +1) and gamma (+1 -> -1): their ab initio values (Table S3, config.CAMBRIA) against
    ours, first in their approximation, then with the production settings added one at a time:
      their approximation  diagonal couplings only, every pair weighted sqrt(|V_ll| |V_l'l'|) within a channel (A modes
                           have no +0 / +- diagonal, so no A x E pairs), sigma 7.5 meV, zero-gap pairs kept
      + production sigma and zero-gap exclusion  sigma 3.5 meV, (l, l) and Ex-Ey pairs excluded
      + A x E pairs        the production fill sqrt(V00_A V_E) for A x E pairs: the production rates
Our rates use our golden-rule pair weights (TransitionRate.pair_weights), not their Eq. S12-S14; in (a) the sqrt2
moves that prefactor into J2, so equal curves mean equal rates. Two-phonon rates only (Cambria's ab initio rates are
Raman rates). The first-order spectral functions are not compared: their normalization cannot be tied to a rate from
the SM.
Run from the repo root: python scripts/paper/s7_cambria_comparison.py
"""

import tempfile
from pathlib import Path

import numpy as np
import scipy.constants as Cn

import config as C
from common import Record, _key, cambria_rates, couplings, manager_for, package_key, rates

from spinlabs import pipeline
from spinlabs.constants import CONSTANTS

SYSTEM, SCHEME = "NV_512", "AO"
SIGMA_CAMBRIA = 7.5  # meV, their Gaussian
CAMBRIA_SPECTRAL = C.ROOT / "figures" / "Cambria_spectral" / "Cambria_spectral_2d.csv"
# Their Fig. 3 right axis against its left axis, from the tick marks: left 188.5 px per MHz, right 251.07 px per MHz/meV
AXIS_RESCALE = 188.5 / 251.07
# channel: (our V2 key, digitized column, colour key, label)
CHANNELS = {"+0": ("V2_0_pm", "F_0pm", "V0pm", r"$+0$"), "+-": ("V2_p_m", "F_pm", "Vpm", r"$+-$"),
            "00": ("V2_0_0", "F_00", "V00", r"$00$")}
QUOTE = (100.0, 200.0, 300.0, 400.0, 500.0, 600.0)
KEYS = {"Omega": "two_phonon:0_to_1", "gamma": "two_phonon:1_to_-1"}
STEPS = {  # name: (sigma, zero-gap pairs excluded, A x E pairs kept, legend)
    "their approximation": (SIGMA_CAMBRIA, False, False, "ours, their approximation"),
    "+ sigma, zero-gap": (C.SIGMA, True, False, r"+ $\sigma$ 3.5 meV, zero-gap pairs excluded"),
    "+ A x E pairs": (C.SIGMA, True, True, r"+ A$\times$E pairs (production)"),
}
STEP_STYLES = {"their approximation": ":", "+ sigma, zero-gap": "--", "+ A x E pairs": "-"}


def cambria_curves():
    """{channel: (E meV, sqrt J2 MHz/meV)} of their Fig. 3, sorted in E."""
    rows = [line.split(",") for line in CAMBRIA_SPECTRAL.read_text().splitlines()]
    names = rows[0]
    out = {}
    for ch, (_, col, _, _) in CHANNELS.items():
        c = names.index(col)
        pts = [(float(r[c]), float(r[c + 1])) for r in rows[2:] if len(r) > c + 1 and r[c] and r[c + 1]]
        x, y = np.asarray(sorted(pts)).T
        out[ch] = (x, y * AXIS_RESCALE)
    return out


def rate_equivalent_sqrt_j2(E):
    """Our sqrt J2 per channel on E (meV): sqrt2 sum_l |V2_ll| g, both E partners, sigma 7.5 meV."""
    c = couplings(SYSTEM, SCHEME)
    e = np.asarray(c["frequencies"], dtype=float)
    keep = e > 0
    g = np.exp(-0.5 * ((E[:, None] - e[None, keep]) / SIGMA_CAMBRIA) ** 2) / (SIGMA_CAMBRIA * np.sqrt(2 * np.pi))
    return {ch: np.sqrt(2.0) * g @ np.abs(np.diag(np.asarray(c[k], dtype=float)))[keep]
            for ch, (k, _, _, _) in CHANNELS.items()}


def s14_rate(E, sqrt_j2, temps):
    """Their Eq. S14, (4 pi / hbar) int dE n (n + 1) J2(E, E), from E = 5 meV (as the comparison scripts); 1/s."""
    x = sqrt_j2 * CONSTANTS["MHz2J"] / CONSTANTS["meV2J"]
    keep = E >= 5.0
    Ej = E[keep] * CONSTANTS["meV2J"]
    out = []
    for T in temps:
        n = 1.0 / np.expm1(Ej / (Cn.k * T))
        out.append(4 * np.pi / Cn.hbar * np.trapz(n * (n + 1) * x[keep] ** 2, Ej))
    return np.asarray(out)


def step_rates(sigma, nogap, a_x_e):
    """Two-phonon Omega and gamma at C.TEMPERATURES for one step; the production rates for the last one."""
    if a_x_e:
        r = rates(SYSTEM, SCHEME, sigma=sigma, nogap=nogap)
        return {n: np.asarray(r[k], dtype=float) for n, k in KEYS.items()}
    cache = C.CACHE / (f"s7_{SYSTEM}_{SCHEME}_noaxe_s{sigma:g}_{'nogap' if nogap else 'gap'}_"
                       f"{_key(package_key(SYSTEM, SCHEME), C.PAIRS, sigma, nogap, 'no A x E', C.DIRECT)}.npz")
    if not cache.exists():
        print(f"  computing rates: {SYSTEM} {SCHEME} without A x E pairs, sigma={sigma:g} nogap={nogap}")
        manager, _ = manager_for(SYSTEM, SCHEME, C.PAIRS)
        labels = np.array([str(s).upper() for s in manager.spectrum.symmetries])
        a, e = np.isin(labels, ["A1", "A2"]), np.isin(labels, ["EX", "EY"])
        axe = (a[:, None] & e[None, :]) | (e[:, None] & a[None, :])
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "coupling")
            manager.process_both_orders(output_filename=base)
            d = dict(np.load(f"{base}.npz", allow_pickle=True))
            for k in ("V2_0_pm", "V2_p_m"):  # Omega and gamma channels: drop the A x E fill
                V = np.array(d[k], dtype=float, copy=True)
                V[axe] = 0.0
                d[k] = V
            np.savez(f"{base}.npz", **d)
            groups = (manager.spectrum.deg_groups or []) if nogap else None
            rs = pipeline.rate_series(f"{base}.npz", C.TEMPERATURES, sigma=sigma, has_second_order=True,
                                      degenerate_groups=groups, direct=C.DIRECT, spectrum=manager.spectrum)
        C.CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{n: np.asarray(rs.rates["two_phonon"][k.split(":")[1]]) for n, k in KEYS.items()})
    d = np.load(cache)
    return {n: np.asarray(d[n], dtype=float) for n in KEYS}


def pointwise(E, ours, curve):
    """median (16-84 %) of ours / theirs where theirs > 10 % of its peak, inside their digitized range."""
    x, y = curve
    win = (E >= x[0]) & (E <= x[-1])
    theirs = np.interp(E[win], x, y)
    sel = theirs > 0.1 * theirs.max()
    r = ours[win][sel] / theirs[sel]
    return [float(np.median(r)), float(np.percentile(r, 16)), float(np.percentile(r, 84))]


def main():
    plt = C.style()
    rec = Record("S7", "NV- (512) AO against Cambria et al. (2023): spectral functions and two-phonon rates",
                 "scripts/paper/s7_cambria_comparison.py", "sm")
    T = C.TEMPERATURES
    idx = [int(np.flatnonzero(np.isclose(T, t))[0]) for t in QUOTE]
    E = np.arange(0.05, 300.0, 0.05)
    cam = cambria_curves()
    ours_j = rate_equivalent_sqrt_j2(E)
    _, cam_omega, cam_gamma = cambria_rates(T, C.CAMBRIA)
    cam_rates = {"Omega": cam_omega, "gamma": cam_gamma}
    steps = {name: step_rates(*spec[:3]) for name, spec in STEPS.items()}

    fig, axes = plt.subplots(1, 3, figsize=(C.DOUBLE, 2.5), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    for ch, (_, _, ckey, lab) in CHANNELS.items():
        ax.plot(E, ours_j[ch], color=C.COLORS[ckey], lw=1.3, label=f"{lab} ours")
        x, y = cam[ch]
        ax.plot(x, y, color=C.COLORS[ckey], lw=1.0, ls="--", label=f"{lab} Cambria")
    ax.set_xlim(0, 200)
    ax.set_ylim(0, None)
    ax.set_xlabel("Phonon energy (meV)")
    ax.set_ylabel(r"$\sqrt{J^{(2)}(\hbar\omega,\hbar\omega)}$ (MHz/meV)")
    ax.legend(fontsize=C.FONT - 2.5, ncol=1, loc="upper left", handlelength=1.8)
    ok = T >= 100
    digitized = {}
    for n, ch in (("Omega", "+0"), ("gamma", "+-")):
        x, y = cam[ch]
        curve = np.where((E >= x[0]) & (E <= x[-1]), np.interp(E, x, y), 0.0)
        digitized[n] = s14_rate(E, curve, T[ok])
    for ax, n in zip(axes[1:], ("Omega", "gamma")):
        ref = cam_rates[n][ok]
        ax.axhline(1.0, color=C.COLORS["cambria"], ls="-.", lw=1.1, label="Cambria, ab initio (Table S3)")
        ax.plot(T[ok], digitized[n] / ref, color=C.COLORS["ref"], lw=0.8,
                label="Cambria, Fig. 3 curve through Eq. S14")
        for name, spec in STEPS.items():
            ax.plot(T[ok], steps[name][n][ok] / ref, color=C.COLORS["AO"], ls=STEP_STYLES[name], lw=1.3, label=spec[3])
        ax.set_xlim(100, 600)
        ax.set_ylim(0, None)
        ax.set_xlabel("Temperature (K)")
        ax.set_title(r"$\Omega$ ($0\rightarrow+1$)" if n == "Omega" else r"$\gamma$ ($+1\rightarrow-1$)", pad=3)
    axes[1].set_ylabel("Rate / Cambria (Table S3)")
    for k, ax in enumerate(axes):
        C.panel_letter(ax, k)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.66, 0.0), ncol=3, fontsize=C.FONT - 2.5,
               handlelength=2.2, columnspacing=1.2)
    rec.data["files"] = C.save(fig, C.SM, "S7_cambria_comparison")
    plt.close(fig)

    nums = {"sqrt J2 ours / Cambria, pointwise median (p16, p84) where theirs > 10 % of its peak":
            {ch: pointwise(E, ours_j[ch], cam[ch]) for ch in CHANNELS}}
    for n in ("Omega", "gamma"):
        nums[f"{n} Cambria ab initio, Table S3 (1/s)"] = {f"{t:g}": float(cam_rates[n][i]) for t, i in zip(QUOTE, idx)}
        prev = None
        for name in STEPS:
            v = steps[name][n]
            nums[f"{n} {name} / Cambria"] = {f"{t:g}": float(v[i] / cam_rates[n][i]) for t, i in zip(QUOTE, idx)}
            if prev is not None:
                nums[f"{n} {name} / previous step"] = {f"{t:g}": float(v[i] / prev[i]) for t, i in zip(QUOTE, idx)}
            prev = v
        # their own digitized curves through S14 against Table S3: the resolution of the comparison
        ch = "+0" if n == "Omega" else "+-"
        x, y = cam[ch]
        curve = np.where((E >= x[0]) & (E <= x[-1]), np.interp(E, x, y), 0.0)
        r = s14_rate(E, curve, np.asarray(QUOTE))
        nums[f"{n} Cambria digitized curve through S14 / Table S3"] = {
            f"{t:g}": float(v / cam_rates[n][i]) for t, v, i in zip(QUOTE, r, idx)}
    rec.data["numbers"] = nums
    rec.data["settings"] = {
        "system": f"{SYSTEM} {SCHEME}", "package": C.SYSTEMS[SYSTEM]["packages"][SCHEME],
        "Cambria reference": "Table S3 (their model fitted to their ab initio rates), config.CAMBRIA; Fig. 3 curves "
                             "digitized (figures/Cambria_spectral), right axis = left x 188.5 / 251.07 (measured)",
        "sqrt J2 ours": "sqrt2 sum_l |V2_ll| g, q = b + b^dagger, both E partners, sigma 7.5 meV: the J2 whose Eq. S14 "
                        "rate equals our golden-rule rate (pair weights 2 |V_ij|^2) in their approximation",
        "steps": {name: {"sigma meV": s, "zero-gap pairs excluded": g, "A x E pairs": a} for name, (s, g, a, _) in STEPS.items()},
        "rates": "two-phonon only; mirror projection " + str(C.MIRROR_PROJECTION),
    }
    rec.write()
    for k, v in nums.items():
        print(k, {t: (f"{x:.3g}" if isinstance(x, float) else [f"{y:.2f}" for y in x]) for t, x in v.items()})


if __name__ == "__main__":
    main()
