"""Classify every phonon mode by its overlaps s_k = <e|sigma_k e> with all three C3v mirrors.

For each mode the triple s = (s_1, s_2, s_3) (sigma_v1..3 of the defect frame) is put in one class:

  A1          s = (+1, +1, +1)
  A2          s = (-1, -1, -1)
  E even k    E vector aligned to plane k, even under it: s_k = +1, the other two -1/2
  E odd k     E vector aligned to plane k, odd under it:  s_k = -1, the other two +1/2
  E rotated   pure E at a general angle in its pair: sum s = 0, sum s^2 = 3/2; reported: the nearest
              plane k and the angle delta to it (max |s_k| = cos 2 delta, 0 < delta <= 15 deg)
  mixed       none of these within --tol: an accidental A/E mixture or broken symmetry
              (irrep weights w_A1, w_A2, w_E reported, from s and <e|C3 e>)

The class is compared with the stored / classified irrep label, and for E pairs the two partners must
have opposite s (orthonormal partners: s_k(e2) = -s_k(e1)).

Usage:
    python scripts/classify_mirror_overlaps.py [npz ...] [--data-dir DIR] [--tol 0.02] [--out DIR]

With no files, every DIR/*/phonon_data*.npz is used (DIR defaults to ./data). One CSV per file is
written to --out (one row per mode) and a summary is printed.
"""

import argparse
import collections
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from spinlabs.parsers import parse_phonon_npz  # noqa: E402
from spinlabs.symmetry import classify_and_pair, irrep_weights, mirror_overlaps  # noqa: E402

CLASSES = ["A1", "A2", "E even", "E odd", "E rotated", "mixed"]


def classify(s: np.ndarray, tol: float) -> tuple[str, int | None, float | None]:
    """(class, plane k in 1..3 or None, angle delta to that plane in degrees or None) of one overlap triple."""
    if np.all(np.abs(s - 1.0) <= tol):
        return "A1", None, None
    if np.all(np.abs(s + 1.0) <= tol):
        return "A2", None, None
    for sign, name in ((1.0, "E even"), (-1.0, "E odd")):
        for k in range(3):
            ideal = np.full(3, -0.5 * sign)
            ideal[k] = sign
            if np.all(np.abs(s - ideal) <= tol):
                return name, k + 1, None
    if abs(s.sum()) <= tol and abs(np.sum(s**2) - 1.5) <= 2 * tol:
        # s_k = cos 2(t - t_k): the nearest plane has |s_k| = cos 2 delta, delta <= 15 deg
        k = int(np.argmax(np.abs(s)))
        delta = 0.5 * np.degrees(np.arccos(min(1.0, abs(s[k]))))
        return "E rotated", k + 1, float(delta)
    return "mixed", None, None


def parent(label) -> str:
    label = str(label)
    return "E" if label.startswith("E") else label


def analyse(path: str, tol: float, out_dir: str | None) -> dict:
    spec = parse_phonon_npz(path)
    s, c3 = mirror_overlaps(spec)
    w = irrep_weights(s, c3)
    try:
        labels, groups = classify_and_pair(spec)
    except Exception as exc:  # no C3v / no defect centre: classes without the label cross-check
        print(f"  ({path}: no irrep labels: {exc})")
        labels, groups = [None] * len(s), []
    rows = []
    for m in range(len(s)):
        cls, plane, angle = classify(s[m], tol)
        rows.append(
            dict(
                mode=m,
                freq_meV=float(spec.frequencies_mev[m]),
                label=labels[m],
                s1=s[m, 0],
                s2=s[m, 1],
                s3=s[m, 2],
                c3=c3[m],
                w_A1=w[m, 0],
                w_A2=w[m, 1],
                w_E=w[m, 2],
                cls=cls,
                plane=plane,
                angle_deg=angle,
            )
        )
    # label consistency: A1 -> A1, A2 -> A2, E* -> an E class
    disagree = []
    for r in rows:
        if r["label"] is None:
            continue
        lab = parent(r["label"])
        ok = (lab == r["cls"]) or (lab == "E" and r["cls"].startswith("E"))
        if not ok:
            disagree.append(r)
    # E partners: s(e2) = -s(e1)
    pair_err = []
    for g in groups:
        if len(g) == 2 and parent(labels[g[0]]) == "E":
            pair_err.append(float(np.max(np.abs(s[g[0]] + s[g[1]]))))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.relpath(path).replace(os.sep, "__").removesuffix(".npz")
        name = name.replace("..__", "").lstrip("_")
        with open(os.path.join(out_dir, f"{name}.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    return dict(rows=rows, disagree=disagree, pair_err=pair_err, aligned=getattr(spec, "aligned", None))


def report(path: str, res: dict) -> None:
    rows = res["rows"]
    n = len(rows)
    counts = collections.Counter(r["cls"] for r in rows)
    planes = collections.Counter((r["cls"], r["plane"]) for r in rows if r["cls"] in ("E even", "E odd"))
    print(f"\n=== {path}  ({n} modes, aligned={res['aligned']}) ===")
    print("  " + "  ".join(f"{c}: {counts.get(c, 0)}" for c in CLASSES))
    if planes:
        print("  aligned E by plane: " + ", ".join(f"{c} sigma_v{k}: {v}" for (c, k), v in sorted(planes.items())))
    rot = [r["angle_deg"] for r in rows if r["cls"] == "E rotated"]
    if rot:
        print(f"  rotated E, angle to nearest plane: min {min(rot):.1f}, median {np.median(rot):.1f}, max {max(rot):.1f} deg")
    if res["pair_err"]:
        pe = np.asarray(res["pair_err"])
        print(f"  E pairs: {len(pe)}, max |s(e1) + s(e2)| = {pe.max():.2e} (median {np.median(pe):.1e})")
    mixed = [r for r in rows if r["cls"] == "mixed"]
    for r in mixed[:15]:
        print(
            f"    mixed mode {r['mode']:4d} {r['freq_meV']:8.3f} meV label {str(r['label']):4s} "
            f"s=({r['s1']:+.3f},{r['s2']:+.3f},{r['s3']:+.3f}) w(A1,A2,E)=({r['w_A1']:.3f},{r['w_A2']:.3f},{r['w_E']:.3f})"
        )
    if len(mixed) > 15:
        print(f"    ... and {len(mixed) - 15} more mixed")
    dis = [r for r in res["disagree"] if r["cls"] != "mixed"]
    if dis:
        print(f"  label/class disagreements (non-mixed): {len(dis)}")
        for r in dis[:10]:
            print(f"    mode {r['mode']}: label {r['label']}, class {r['cls']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--tol", type=float, default=0.02, help="max deviation of each s_k from its ideal value")
    ap.add_argument("--out", default=None, help="directory for per-file CSVs")
    args = ap.parse_args()
    files = args.files or sorted(glob.glob(os.path.join(args.data_dir, "*", "phonon_data*.npz")))
    if not files:
        print("no phonon files found")
        return 1
    rc = 0
    for path in files:
        try:
            res = analyse(path, args.tol, args.out)
        except Exception as exc:
            print(f"\n=== {path} ===\n  error: {type(exc).__name__}: {exc}")
            rc = 1
            continue
        report(path, res)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
