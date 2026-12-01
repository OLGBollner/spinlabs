"""Production configuration of the paper figures: every figure script in scripts/paper imports it.

Run the figure scripts from the repo root, e.g. ``python scripts/paper/m2_nv_t1.py``. Outputs go to
figures/out/main/ and figures/out/sm/ (PDF + 300 dpi PNG), one JSON record per figure to figures/out/records/
(settings, numbers, T1 fit fallbacks), from which build_reports.py writes figures/out/manifest.md and
figures/out/numbers.md. Computed rates are cached in figures/out/cache/, keyed on each package's registered sha256
(common.package_key): a package rewritten in place is re-hashed through the spinlabs registry and recomputed, an
unregistered one stops with the register command. Code changes are not tracked: delete the cache after one.

V_Si^- (S = 3/2) appears in M3, S1 and M5 (m3_rho.py, s1_coupling_scatter.py, m5_vsi_t1.py) and vsi_numbers.py.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
EXPERIMENT_DIR = ROOT / "experimental_data"
OUT = ROOT / "figures" / "out"
MAIN, SM = OUT / "main", OUT / "sm"
RECORDS, CACHE = OUT / "records", OUT / "cache"

# ------------------------------------------------------------------ physics settings
SIGMA = 3.5  # meV, Gaussian broadening of the spectral functions, all systems
DIRECT = "debye"  # one-phonon rate: J(E) = C E^3, C fitted to the folded acoustic modes (spinlabs.debye)
NOGAP = True  # two-phonon: zero-gap pairs left out by symmetry ((l, l) and Ex-Ey partners), no energy tolerance
# Second-order pairs: computed where a package has them, sqrt(V_ii V_jj) fill (E x E: V_T; A x E:
# sqrt(V00(a,a) V_T(e,e))) for the rest. "sqrt" in spinlabs.pipeline.PAIR_MODES.
PAIRS = "sqrt"
# Mirror projection of the diagonal second differences (as `spinlabs run`): forward data loses the odd-in-Q
# truncation error of mirror-odd modes (partners inherit), central data the noise of aligned modes.
MIRROR_PROJECTION = True
PROCESSES = ("first_order", "two_phonon")  # direct + two-phonon; the first-order Raman term (second_order) is out
TEMPERATURES = np.arange(0.0, 601.0, 5.0)  # K
PHONON_LIMITED_K = 125.0  # NV-: onset of the phonon-limited regime (Cambria et al. 2023), dashed line in M2
# V_Si- (M5) takes its onset from phonon_limited.py (Simin et al. 2017 fit, an upper limit since A0 <= 0.1 1/s)
FALLBACK_LIMIT_K = 50.0  # eigenvalue-fallback T1 points above this stop a figure before plotting
QUOTE_T = (100.0, 300.0, 600.0)  # K, T1 values quoted in the text
QUOTE_T_RATIO = (100.0, 300.0, 500.0)  # K, T1(fill)/T1(computed) quoted

# Cambria et al., PRL 130, 256903 (2023), supplement Table S3: their model fitted to their ab initio rates
# (no sample-dependent terms, A3 = B3 = 0); their ab initio Omega is ~8x below experiment at room temperature.
# Not Table S1 (the fit to the measured rates). Rates in s^-1, gaps in meV.
# Omega: each 0 <-> +-1 transition; gamma: +1 <-> -1.
CAMBRIA = dict(A1=0.0700e3, B1=0.910e3, Delta1=62.5, A2=0.169e3, B2=2.94e3, Delta2=139.0, A3=0.0, B3=0.0)

# ------------------------------------------------------------------ systems and packages
SCHEMES = {"AO": "AO", "UO": "UO"}  # all orbitals / unpaired orbitals (spinlabs.methods calc_method)
# Every scheme a package can be given under: FD is the full spin decontamination (calc_method full_decont), a folder
# of per-sublevel packages that loads as one dataset. All schemes go through the same loading and analysis code
# (spinlabs.pipeline.coupling_manager, rate_series, t1_details); only how the D tensors are built differs.
ALL_SCHEMES = {**SCHEMES, "FD": "full_decont"}


# The packages below were written before the rename: their folders and names still say all_bands /
# defect_band_approx (read as AO / UO). New packages are named AO / UO.
def _pkg(system, step, method, date, suffix="12d"):
    return f"{system}/pert_{step:g}/{method}/{date}/{system}_raw_zfs_data_{method}_{suffix}.npz"


SYSTEMS = {
    # NV_64 all bands: the 20261029 repackage (unweighted); defect band approx: 20261021 (diagonal pairs only)
    "NV_64": dict(defect="NV", cell=64, step=0.1, label=r"NV$^-$ (64)", packages={
        "AO": _pkg("NV_64", 0.1, "all_bands", "20261029"),
        "UO": _pkg("NV_64", 0.1, "defect_band_approx", "20261021"),
        "FD": "NV_64/pert_0.2/full_decont/20261119"}),  # step 0.2, normalized, central: a folder of sublevels
    "NV_512": dict(defect="NV", cell=512, step=0.05, label=r"NV$^-$ (512)", packages={
        "AO": _pkg("NV_512", 0.05, "all_bands", "20261030"),
        "UO": _pkg("NV_512", 0.05, "defect_band_approx", "20261030")}),
    "DiV_128": dict(defect="DiV", cell=128, step=0.05, label=r"VV$^0$ (128)", packages={
        "AO": _pkg("DiV_128", 0.05, "all_bands", "20261109"),
        "UO": _pkg("DiV_128", 0.05, "defect_band_approx", "20261109")}),
    # central differences (+-Q first-order runs): diagonal second order (f+ + f- - 2 f0)/Q^2, no off-diagonal runs
    "ClV_576": dict(defect="ClV", cell=576, step=0.05, label=r"ClV$^+$ (576)", packages={
        "AO": _pkg("ClV_576", 0.05, "all_bands", "20261103", "central"),
        "UO": _pkg("ClV_576", 0.05, "defect_band_approx", "20261103", "central")}),
    # S = 3/2 (V2, k site), central differences like ClV_576; M3, S1, M5 and vsi_numbers.py
    "V_Si_128": dict(defect="V_Si", cell=128, step=0.05, label=r"V$_\mathrm{Si}^-$ (128)", packages={
        "AO": _pkg("V_Si_128", 0.05, "all_bands", "20261105", "central"),
        "UO": _pkg("V_Si_128", 0.05, "defect_band_approx", "20261105", "central")}),
    # the 576-atom cell (M5, F4): central differences along mirror-aligned modes (phonon_data_aligned.npz). UO lacks
    # the -Q runs of modes 1712 (A1, 113.7 meV) and 1717 (Ex, 114.1 meV): no second difference for those two
    "V_Si_576": dict(defect="V_Si", cell=576, step=0.05, label=r"V$_\mathrm{Si}^-$ (576)", packages={
        "AO": _pkg("V_Si_576", 0.05, "AO", "20261124", "central"),
        "UO": _pkg("V_Si_576", 0.05, "UO", "20261124", "central")}),
    # O_C V_Si in 4H-SiC, hh configuration (S = 1); central differences along mirror-aligned modes
    # (phonon_data_aligned.npz), like V_Si_576. Neutral: 510 electrons = 63 C x 4 + O x 6 + 63 Si x 4, S = 1
    "OV_128": dict(defect="OV", cell=128, step=0.05, label=r"OV$^0$ (128)", packages={
        "AO": _pkg("OV_128", 0.05, "AO", "20261126", "central"),
        "UO": _pkg("OV_128", 0.05, "UO", "20261126", "central")}),
}


def phonon_file(system: str) -> Path:
    """The full phonon spectrum a system's packages were displaced along: data/<system>/phonon_data_aligned.npz for
    data run along mirror-aligned modes (the package's aligned tag), else phonon_data.npz."""
    from spinlabs.models import packaged_phonon_name

    with np.load(package(system, "AO"), allow_pickle=True) as d:
        aligned = d["aligned"].item() if "aligned" in d.files else None
    return DATA / system / packaged_phonon_name(bool(aligned) if aligned is not None else None)


def package(system: str, scheme: str) -> Path:
    path = DATA / SYSTEMS[system]["packages"][scheme]
    if not path.exists():
        raise SystemExit(f"missing package: {path}")
    return path


# ------------------------------------------------------------------ names
STATE_LABELS = {"ms_0": r"$m_s=0$", "ms_1": r"$m_s=\pm1$"}  # +1 and -1 relax alike at zero field
CHANNELS = ("V00", "Vpm", "V0pm")
CHANNEL_LABELS = {"V00": r"$V_{\Delta 0}$", "Vpm": r"$V_{\Delta 2}$", "V0pm": r"$V_{\Delta 1}$"}
PAIR_LABELS = {  # second-order pair treatments of S2, S4, S5
    "computed": "computed pairs",
    "fill-computed": "fill on computed pairs",
    "fill": "geometric-mean fill",
    "diagonal": "diagonal only",
    "diagonal-sqrt": "diagonal + fill",
    "no_axe": r"computed without $A\times E$",
}

# ------------------------------------------------------------------ style: one colour per quantity, everywhere
COLORS = {
    "AO": "#2a78d6", "UO": "#eb6834", "FD": "#2f9e44",  # ZFS schemes
    "cambria": "#2b2b2b",  # analytical model
    "V00": "#0f766e", "Vpm": "#7048e8", "V0pm": "#c9a227",  # coupling channels
    "computed": "#0b0b0b", "fill": "#1baf7a", "diagonal-sqrt": "#8a5a2b", "diagonal": "#898781",
    "no_axe": "#d6336c", "fill-computed": "#4dabf7",  # pair treatments
    "rho_line": "#d6336c",  # rho = 1 reference / rho line in scatter (not in the IPR Blues map)
    "longitudinal": "#c9a227", "transverse": "#0f766e", "other_modes": "#b8b6b0",  # Debye fit
    "ref": "#52514e",  # reference lines (125 K, rho = 1)
}
STATE_STYLES = {"ms_0": "-", "ms_1": "--"}
PAIR_STYLES = {"computed": "-", "fill": "--", "fill-computed": (0, (5, 1.5, 1, 1.5)), "diagonal-sqrt": "-.", "diagonal": ":", "no_axe": ":"}
# Experimental datasets: (colour, marker), the same in every figure
EXPERIMENT_STYLES = {
    ("Jarmola_2012", "S3"): ("#a8201a", "s"),
    ("Jarmola_2012", "S8"): ("#a8201a", "D"),
    ("Lin_2021", "omega"): ("#eda100", "^"),
    ("Toyli_2012", "toyli"): ("#5f3dc4", "v"),
    ("Cambria_2023_NVA", "omega"): ("#2f9e44", "P"),
    ("Cambria_2023_NVB", "omega"): ("#2f9e44", "X"),
    ("Simin_2017", "V_Si_Rate"): ("#a8201a", "o"),
    ("Dona_2026", "T1_left"): ("#0c8599", "s"),
}
EXP_EDGE = "#52514e"
CHANNEL_MARKERS = {"V00": "o", "Vpm": "s", "V0pm": "^"}

# The paper style (fonts, line widths, column widths, panel letters) lives in spinlabs.figure_style, shared with
# the figures the GUI exports in paper style
from spinlabs.figure_style import DOUBLE, FONT, SINGLE, apply_paper_style, panel_letter  # noqa: E402,F401
from spinlabs.logging_utils import configure_logging  # noqa: E402

# spinlabs' warnings and errors with their prefix and where they were logged (the scripts print their own output)
configure_logging(quiet=True)


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_paper_style()
    return plt


BAND_ALPHA = 0.18
BAND_NOTE = ("shaded: the effect of the mirror projection, from each curve (projection on: forward data without the "
             "odd-in-Q truncation error of the second differences, central data without the mirror-forbidden SCF "
             "noise) to the same quantity without it (dotted edge; common.rates(mirror_projection=False))")


def projection_band(ax, x, y, y_raw, color, ok=None, zorder=1):
    """Shade from ``y`` (the drawn curve, mirror projection on) to ``y_raw`` (projection off), dotted at y_raw."""
    m = np.isfinite(y) & np.isfinite(y_raw) & (y > 0) & (y_raw > 0)
    if ok is not None:
        m &= ok
    ax.fill_between(x[m], y[m], y_raw[m], color=color, alpha=BAND_ALPHA, lw=0, zorder=zorder)
    ax.plot(x[m], y_raw[m], color=color, ls=":", lw=0.8, zorder=zorder)


def phonon_limited_line(ax, temperature=PHONON_LIMITED_K, label="phonon-limited"):
    """Dashed line at ``temperature`` (default PHONON_LIMITED_K, the NV- value) with a short label to its right."""
    ax.axvline(temperature, color=COLORS["ref"], ls="--", lw=0.8, zorder=1)
    ax.text(temperature + 8, 0.97, label, transform=ax.get_xaxis_transform(), ha="left", va="top",
            fontsize=FONT - 2, color=COLORS["ref"])


def save(fig, folder: Path, name: str) -> list[str]:
    """PDF (vector) and 300 dpi PNG; returns the paths relative to figures/out."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = folder / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(str(path.relative_to(OUT)))
    print("saved", ", ".join(paths))
    return paths
