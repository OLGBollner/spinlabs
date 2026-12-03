"""Static verification of a generated perturbation-run folder.

Checks the INCAR and the prefilled SLURM script in a run folder so that
problems are caught *before* sbatch queues the job, not hours later in
the scheduler.  The checks mirror the preflight in the run templates but
run locally at generation time.  It also counts the finished runs, says
why the others did not finish (from the tree's SLURM logs, see
spinlabs.vasp.slurm_logs) and offers to fit the script's time limit to the
runs that are left
(:func:`main`, which a tree's verify_perturbation_setup.py calls).
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from spinlabs.vasp.modes import mode_numbers, pair_numbers
from spinlabs.vasp.slurm_logs import summarize, unfinished_reasons
from spinlabs.vasp.occupations import describe_kpoints, kpoints_is_gamma_only, nbands_problems
from spinlabs.vasp.settings import normalize_value, repeated_tags
from spinlabs.vasp.trees import (
    SUBLEVELS_DIR, decont_ground_state, read_outcar_time, sbatch_time, script_ranks, step_sizes,
)

PLACEHOLDER = re.compile(r"<[^<>\s]+>")
RUNNER = "scripts/cluster/perturbation_runner.sh"  # the loop the run scripts start
# Lines that legitimately contain '<...>': comments and the script's own
# preflight checks (fail messages, case patterns).
SKIP_LINE = re.compile(r"^\s*#|^\s*fail\b|^\s*case \$", re.IGNORECASE)
TIME_MARGIN = 1.2  # new time limit = runs per array task x median run time x this
TIMING_SAMPLE = 30  # finished runs whose OUTCAR times give the median


def _read(path: Path) -> str:
    return path.read_text() if path.is_file() else ""


def _tag_value(incar: str, tag: str) -> str | None:
    m = re.search(rf"^\s*{tag}\s*=\s*(\S+)", incar, re.MULTILINE | re.IGNORECASE)
    return m.group(1) if m else None


_ENV_DEFAULT = re.compile(r"\$\{(\w+):?-(.*)\}")  # ${VAR:-default}


def _env_value(val: str, env: dict[str, str] | None) -> str | None:
    """The value of a ``${VAR:-default}`` assignment that ``env`` overrides (set and non-empty), else None."""
    m = _ENV_DEFAULT.fullmatch(val)
    return env.get(m.group(1)) or None if (m and env) else None


def script_config(text: str, env: dict[str, str] | None = None) -> dict[str, str]:
    """The script's VAR=value assignments, keys upper-cased (scripts may use binary=, BINARY=, ...).

    A ``${VAR:-default}`` value gives the value the job runs with: VAR from ``env`` (the environment
    the script is submitted with) when set there, else the default; quotes and a trailing comment are
    dropped. The first assignment of a name wins.
    """
    config: dict[str, str] = {}
    for line in text.splitlines():
        if SKIP_LINE.match(line):
            continue
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
        if not m:
            continue
        val = re.sub(r"\s+#.*$", "", m.group(2).strip())
        default = _ENV_DEFAULT.fullmatch(val)
        value = _env_value(val, env) or (default.group(2) if default else val)
        config.setdefault(m.group(1).upper(), value.strip("'\""))
    return config


def tag_repeats(folder: Path) -> list[str]:
    """Every tag set more than once in the INCARs the tree runs with (input/INCAR and, in a decontamination
    tree, input/sublevels/<name>/INCAR): a WARNING when the values differ (only one of them takes effect, and
    the checks here may read another), a NOTE when they agree (no OK then either, but no failing exit)."""
    folder = Path(folder)
    incars = [folder / "input" / "INCAR"]
    if is_decont_tree(folder):
        incars += sorted((folder / "input" / SUBLEVELS_DIR).glob("*/INCAR"))
    problems: list[str] = []
    for incar in incars:
        if not incar.is_file():
            continue
        name = incar.relative_to(folder)
        for tag, values in repeated_tags(_read(incar)).items():
            where = ", ".join(f"line {line_no}: {value}" for value, line_no in values)
            if len({normalize_value(value) for value, _ in values}) > 1:
                problems.append(f"WARNING: {name}: {tag} is set {len(values)} times with different values ({where})")
            else:
                problems.append(f"NOTE: {name}: {tag} is set {len(values)} times, each to {values[0][0]} ({where})")
    return problems


def is_decont_tree(folder: Path) -> bool:
    """Whether a tree runs the full spin decontamination (its input/ has the sublevels/ folder)."""
    return (Path(folder) / "input" / SUBLEVELS_DIR).is_dir()


def _check_decont_incars(folder: Path) -> list[str]:
    """A decontamination tree's INCARs: input/INCAR the SCF that writes the WAVECAR, each
    input/sublevels/<name>/INCAR an ALGO=None ZFS run reading it."""
    problems: list[str] = []
    scf = _read(folder / "input" / "INCAR")
    if (_tag_value(scf, "LWAVE") or "").lower() != ".true.":
        problems.append("FAIL: INCAR (the SCF) has no LWAVE = .TRUE. -- the sublevels need its WAVECAR")
    if (_tag_value(scf, "ALGO") or "").lower() == "none":
        problems.append("FAIL: INCAR (the SCF) has ALGO=None -- the WAVECAR would not be the perturbed state's")
    levels = sorted(p for p in (folder / "input" / SUBLEVELS_DIR).iterdir() if p.is_dir())
    if not levels:
        problems.append(f"FAIL: input/{SUBLEVELS_DIR} has no spin sublevel folders")
    for level in levels:
        name = f"{SUBLEVELS_DIR}/{level.name}/INCAR"
        text = _read(level / "INCAR")
        if not text:
            problems.append(f"FAIL: missing input/{name}")
            continue
        for tag, want in (("ALGO", "none"), ("ISTART", "1"), ("LDMATRIX", ".true."), ("LWAVE", ".false."),
                          ("ISMEAR", "-2")):
            if (_tag_value(text, tag) or "").lower() != want:
                problems.append(f"FAIL: {name}: {tag} is {_tag_value(text, tag)}, should be {want}")
        isym = _tag_value(text, "ISYM")
        if isym != "0":
            problems.append(f"WARNING: {name}: ISYM={isym if isym is not None else 'unset'}, trees are built with ISYM=0")
        for tag in ("NUPDOWN", "FERWE", "FERDO", "DOCCUP", "DOCCDO"):
            if _tag_value(text, tag) is None:
                problems.append(f"FAIL: {name}: {tag} not set")
    return problems


def verify_setup(folder: Path, script_name: str, env: dict[str, str] | None = None) -> list[str]:
    """Verify the folder's INCAR and SLURM script. ``env``: the environment the script is submitted with
    (a placeholder it overrides is filled).

    Returns a list of problem descriptions (empty when everything is
    consistent).  Path problems are FAILs; INCAR policy issues that only
    risk slow or unusual runs are WARNINGs; NOTEs (a tag repeated with the
    same value) do not fail the check but are not "consistent" either.
    """
    problems: list[str] = []
    folder = folder.resolve()

    # --- SLURM script: no leftover template placeholders -------------------
    script = folder / script_name
    if not script.is_file():
        problems.append(f"FAIL: missing run script {script}")
    else:
        text = _read(script)
        for line_no, line in enumerate(text.splitlines(), 1):
            if SKIP_LINE.match(line):
                continue
            assign = re.match(r"^\s*\w+=(\S+)", line)
            if assign and _env_value(assign.group(1).strip("'\""), env):
                continue  # set by the environment it is submitted with
            for ph in PLACEHOLDER.findall(line):
                problems.append(f"FAIL: {script_name}:{line_no} placeholder not filled: {ph}")
        # path existence for the referenced files
        assigns = script_config(text, env)
        # The structure scripts come from the code snapshot of SPINLABS_REPO; older
        # self-contained scripts name them directly (checked only when present).
        required = ("BINARY", "PHONON_PATH", "SPINLABS_REPO")
        for key in (*required, "CREATE_STRUCT", "GET_N_MODES"):
            if key not in assigns:
                if key in required:
                    problems.append(f"FAIL: {script_name}: {key} not set")
                continue
            val = assigns[key]
            if not val or PLACEHOLDER.search(val):
                continue  # placeholder already reported above
            if not Path(val).exists():
                problems.append(f"FAIL: {script_name}: {key} path missing: {val}")
            elif key == "SPINLABS_REPO" and not (Path(val) / RUNNER).is_file():
                problems.append(f"FAIL: {script_name}: SPINLABS_REPO has no {RUNNER}: {val}")

    # --- INCAR: policy checks ---------------------------------------------
    incar = folder / "input" / "INCAR"
    ranks = script_ranks(_read(script)) if script.is_file() else None
    if incar.is_file():
        # NBANDS fitted to the job and occupations listing NBANDS bands, or VASP changes NBANDS and stops
        problems.extend(f"FAIL: INCAR {p}" for p in nbands_problems(_read(incar), ranks))
    kpoints = folder / "input" / "KPOINTS"
    if kpoints.is_file() and not kpoints_is_gamma_only(ktext := _read(kpoints)):
        problems.append(
            f"FAIL: KPOINTS is {describe_kpoints(ktext)}, not Gamma 1 1 1 -- the ZFS runs are far too slow "
            "or fail on a finer grid"
        )
    problems.extend(tag_repeats(folder))
    if not incar.is_file():
        problems.append(f"FAIL: missing {incar}")
    elif is_decont_tree(folder):
        problems.extend(_check_decont_incars(folder))
    else:
        itext = _read(incar)
        if (_tag_value(itext, "LDMATRIX") or "").lower() != ".true.":
            problems.append("FAIL: INCAR LDMATRIX is not .TRUE. -- no ZFS tensor")
        if (_tag_value(itext, "ALGO") or "").lower() == "none":
            problems.append("FAIL: INCAR ALGO=None is not self-consistent -- eigenvalues/occupations are meaningless")
        ibrion = _tag_value(itext, "IBRION")
        nsw = int(_tag_value(itext, "NSW") or "0")
        if ibrion is not None and int(ibrion) >= 0 and nsw > 0:
            problems.append(f"FAIL: INCAR relaxes ions (IBRION={ibrion}, NSW>0) -- ZFS must be static")
        isym = _tag_value(itext, "ISYM")
        if isym is not None and int(isym) in (1, 2) and (_tag_value(itext, "LDMATRIX") or "").lower() == ".true.":
            problems.append("FAIL: INCAR ISYM=1/2 together with LDMATRIX -- use ISYM=3")
        elif isym != "0":
            problems.append(
                f"WARNING: INCAR ISYM={isym if isym is not None else 'unset'} -- perturbed structures can make VASP "
                "fail to find inverse rotations; trees are built with ISYM=0"
            )
        gam = "gam" in (_tag_value(_read(script), "BINARY") or "").lower()
        ncore = _tag_value(itext, "NCORE")
        # Gamma-only 5.4.4 builds gave broken D tensors with NCORE > 1 (issue 33); NCORE = 1 (VASP's default,
        # and what HSE runs use: spinlabs init zfs --hse) is the safe setting
        if gam and ncore is not None and ncore.isdigit() and int(ncore) > 1:
            problems.append(
                f"WARNING: gamma-only VASP build with NCORE={ncore}; 5.4.4 gamma-only builds produced broken "
                "D tensors with NCORE>1 (issue 33) -- use NCORE = 1 with vasp_gam"
            )
    return problems


# --------------------------------------------------------------------------- #
# progress of the runs and the time limit for the ones left
# --------------------------------------------------------------------------- #
_ARRAY = re.compile(r"^(#SBATCH\s+(?:-a\s+|--array[= ]))(\S+)", re.M)
_TIME = re.compile(r"^(#SBATCH\s+(?:-t\s+|--time[= ]))(\S+)", re.M)


def expected_runs(config: dict[str, str], order: str) -> list[str]:
    """Run folder names (below runs/) the job script's runner works through, in its order.

    Mirrors the walk in scripts/cluster/perturbation_runner.sh: first order ``<i>``, second
    order ``<i>_<j>`` (PAIR_MODE diag, or all, i <= j nearest in frequency first: modes.pair_numbers), convergence ``<i>_pert_<step>`` for each
    of MODES at -p and +p for every step size p in PERTS.
    """
    if order == "convergence":
        modes = config["MODES"].split()
        steps = [f"{s:g}" for p in step_sizes([float(x) for x in config["PERTS"].split()]) for s in (-p, p)]
        return [f"{i}_pert_{p}" for p in steps for i in modes]
    modes = mode_numbers(Path(config["PHONON_PATH"]))
    if order == "first_order":
        return [str(i) for i in modes]
    pair_mode = config.get("PAIR_MODE")
    if pair_mode not in ("diag", "all"):
        raise ValueError(f"PAIR_MODE must be diag or all, got {pair_mode!r}")
    if pair_mode == "diag":
        return [f"{i}_{i}" for i in modes]
    return [f"{i}_{j}" for i, j in pair_numbers(Path(config["PHONON_PATH"]))]


@dataclass
class RunProgress:
    """Which of a tree's runs are finished (``.done``) and which failed (``.attempted``, no ``.done``)."""

    expected: list[str]
    done: list[str]
    failed: list[str]

    @property
    def left(self) -> int:
        return len(self.expected) - len(self.done)


def run_progress(folder: Path, expected: list[str]) -> RunProgress:
    """The finished and failed runs among ``expected`` in folder/runs/."""
    runs = Path(folder) / "runs"
    done = [r for r in expected if (runs / r / ".done").is_file()]
    finished = set(done)
    failed = [r for r in expected if r not in finished and (runs / r / ".attempted").is_file()]
    return RunProgress(expected, done, failed)


def median_run_seconds(folder: Path, done: list[str], sample: int = TIMING_SAMPLE) -> float | None:
    """Median VASP wall time (s) of up to ``sample`` finished runs, spread evenly over ``done``."""
    if not done:
        return None
    step = max(1, len(done) // sample)
    times = [t for r in done[::step][:sample] if (t := run_seconds(Path(folder) / "runs" / r)) is not None]
    return statistics.median(times) if times else None


def run_seconds(run: Path) -> float | None:
    """VASP wall time (s) of one run: its OUTCAR plus, in a decontamination run, its sublevels' OUTCARs."""
    times = [read_outcar_time(run)] + [read_outcar_time(d) for d in sorted(run.iterdir()) if d.is_dir()]
    times = [t for t in times if t is not None]
    return sum(times) if times else None


def array_tasks(spec: str) -> tuple[int, int]:
    """(number of tasks, how many run at once) of an sbatch --array spec such as 0-9, 1,3,5-7 or 0-31%8."""
    indices, _, throttle = spec.partition("%")
    n = 0
    for part in indices.split(","):
        rng, _, stride = part.partition(":")
        lo, _, hi = rng.partition("-")
        n += len(range(int(lo), int(hi or lo) + 1, int(stride or 1)))
    return n, min(n, int(throttle)) if throttle else n


def rescaled_limits(text: str, n_left: int, seconds_per_run: float) -> tuple[str, str]:
    """(time limit, array spec) for the runs left, keeping the script's array size.

    The runner shares runs between the tasks, so the busiest task does ceil(left / tasks
    running at once) of them; the limit is that x seconds_per_run x TIME_MARGIN. An array with
    more tasks than runs left shrinks to one task per run.
    """
    m = _ARRAY.search(text)
    if m is None:
        raise ValueError("the script has no #SBATCH -a/--array line")
    spec = m.group(2)
    n_tasks, at_once = array_tasks(spec)
    if n_tasks > n_left:
        throttle = spec.partition("%")[2]
        spec = f"0-{n_left - 1}" + (f"%{throttle}" if throttle else "")
        n_tasks, at_once = array_tasks(spec)
    seconds = math.ceil(n_left / at_once) * seconds_per_run * TIME_MARGIN
    return sbatch_time(seconds), spec


def set_limits(text: str, time: str, array: str) -> str:
    """The script with its #SBATCH time limit and array spec replaced (-t/--time, -a/--array)."""
    return _ARRAY.sub(lambda m: m.group(1) + array, _TIME.sub(lambda m: m.group(1) + time, text))


def _script_order(script_name: str, config: dict[str, str]) -> str:
    """first_order, second_order or convergence: the script's ORDER, else its file name."""
    order = config.get("ORDER", "")
    if order in ("first_order", "second_order", "convergence"):
        return order
    if script_name == "run_convergence.sh":
        return "convergence"
    return "second_order" if "second_order" in script_name else "first_order"


def unfinished_runs(folder: Path) -> dict[str, str] | None:
    """Why each of the tree's runs without ``.done`` did not finish (see :func:`unfinished_reasons`).

    None when the folder has no single run_*.sh job script or its runs cannot be listed.
    """
    scripts = sorted(Path(folder).glob("run_*.sh"))
    if len(scripts) != 1:
        return None
    config = script_config(_read(scripts[0]))
    try:
        expected = expected_runs(config, _script_order(scripts[0].name, config))
    except (KeyError, ValueError, OSError):
        return None
    finished = set(run_progress(folder, expected).done)
    return unfinished_reasons(folder, [r for r in expected if r not in finished])


def offer_rescale(folder: Path, script_name: str, ask=None) -> None:
    """Print how many runs are done and offer to fit the script's time limit to the ones left.

    ``ask`` (default: input) gets the question and returns the answer (empty or y/yes: update);
    no stdin is a no.
    """
    ask = ask or input
    script = Path(folder) / script_name
    text = _read(script)
    config = script_config(text)
    try:
        expected = expected_runs(config, _script_order(script_name, config))
    except (KeyError, ValueError, OSError) as error:
        print(f"Cannot count the runs: {error}")
        return
    progress = run_progress(folder, expected)
    failed = f"; {len(progress.failed)} attempted but failed" if progress.failed else ""
    print(f"{len(progress.done)}/{len(expected)} runs done ({progress.left} left{failed}).")
    if is_decont_tree(folder):
        ground = decont_ground_state(folder)
        state = "not found" if ground is None else "done" if (ground / ".done").is_file() else "not done yet"
        print(f"Ground state {ground or 'of the full decontamination'}: {state}")
    if progress.left == 0:
        print("All runs are done; nothing to update.")
        return
    finished = set(progress.done)
    print("Not finished (from the slurm-*.out logs here):")
    for line in summarize(unfinished_reasons(folder, [r for r in expected if r not in finished])):
        print(f"  {line}")
    per_run = median_run_seconds(folder, progress.done)
    if per_run is None:
        print("No finished run with an OUTCAR wall time yet; cannot estimate a new time limit.")
        return
    try:
        time, array = rescaled_limits(text, progress.left, per_run)
    except ValueError as error:
        print(f"Cannot update the limits: {error}")
        return
    old_time = m.group(2) if (m := _TIME.search(text)) else "unset"
    old_array = _ARRAY.search(text).group(2)
    print(
        f"Median run time {per_run / 60:.1f} min -> -t {old_time} -> {time}, "
        f"-a {old_array} -> {array} ({TIME_MARGIN:g}x margin)"
    )
    try:
        answer = ask(f"Update {script_name} with new arrays and time allocations? [Y/n]: ")
    except EOFError:
        answer = "n"
    if answer.strip().lower() not in ("", "y", "yes"):
        print(f"{script_name} left as it is.")
        return
    script.write_text(set_limits(text, time, array))
    print(f"Updated {script_name}: -t {time}, -a {array}")


def submit_check(folder: Path, script_name: str, env: dict[str, str] | None = None, ask=None) -> int:
    """The check a job script runs before it submits (sh run_*.sh, on the login node): 0 lets it submit.

    A FAIL stops it: each is printed as "unable to start simulations: <reason>". WARNINGs and NOTEs are
    printed and need a yes (``ask``, default input; no stdin is a no). ``env``: the environment the
    script is submitted with.
    """
    problems = verify_setup(Path(folder), script_name, env)
    fails = [p for p in problems if p.startswith("FAIL")]
    for p in fails:
        print(f"unable to start simulations: {p.removeprefix('FAIL:').strip()}")
    if fails:
        return 1
    if problems:
        for p in problems:
            print(p)
        try:
            answer = (ask or input)("Start the simulations anyway? [y/N]: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("unable to start simulations: the setup check found the problems above (not confirmed)")
            return 1
    print(f"setup check passed: {Path(folder) / script_name}")
    return 0


def main(folder: Path, argv: list[str] | None = None) -> int:
    """verify_perturbation_setup.py in a tree folder: check the setup, then the runs' progress.

    Exit 1 when a setup check FAILs.
    """
    ap = argparse.ArgumentParser(description="Verify the INCAR and SLURM script of this run folder")
    ap.add_argument("--script", default=None, help="run script name (default: the single run_*.sh here)")
    args = ap.parse_args(argv)

    folder = Path(folder).resolve()
    script = args.script
    if script is None:
        candidates = sorted(folder.glob("run_*.sh"))
        if len(candidates) != 1:
            ap.exit(1, "Error: cannot decide which run script to check; pass --script\n")
        script = candidates[0].name

    problems = verify_setup(folder, script)
    for p in problems:
        print(p)
    if not problems:
        print("OK: setup looks consistent -- ready for sbatch")
    offer_rescale(folder, script)
    return 1 if any(p.startswith("FAIL") for p in problems) else 0


if __name__ == "__main__":  # python -m spinlabs.vasp.verify --submit-check SCRIPT: the job scripts' gate
    import os
    import sys

    _ap = argparse.ArgumentParser(description="Check this tree folder before its job script submits")
    _ap.add_argument("--submit-check", metavar="SCRIPT", required=True, help="the job script being submitted")
    _args = _ap.parse_args()
    sys.exit(submit_check(Path.cwd(), _args.submit_check, dict(os.environ)))
