"""The login-node part of ``sh run_*.sh``: snapshot the code, preview the job with it, then sbatch.

A tree's job script (run_perturbation_{first,second}_order.sh, run_convergence.sh, run_ground_state.sh)
only calls

    python -m spinlabs.vasp.submit --repo <SPINLABS_REPO> <script> [sbatch options]

with SPINLABS_REPO/src on the PYTHONPATH, from the tree folder. Everything else happens here, so a
change to submitting reaches every tree without touching its script:

1. snapshot: SPINLABS_REPO at its HEAD commit into ``<tree>/.spinlabs-code/<commit>/`` (``git archive``
   of src and scripts/cluster; an existing snapshot of that commit is reused);
2. this module is started again from the snapshot (``--from-snapshot``), so the preview below and the
   job run the same code;
3. preview: whatever must hold before the job may leave for a compute node (:func:`preview`); a
   refusal prints ``unable to start simulations: <reason>`` and submits nothing;
4. ``sbatch --export=ALL,SPINLABS_CODE=<snapshot> [sbatch options] <script>``.

Only the standard library is imported at the top: step 1 runs with whatever python the login node has.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

RUNNER = "scripts/cluster/perturbation_runner.sh"  # what the job starts; a snapshot without it is unusable
SNAPSHOT_DIR = ".spinlabs-code"  # in the tree folder: one <commit>/ per submitted version
SNAPSHOT_PARTS = ("src", "scripts/cluster")
REFUSED = "unable to start simulations"


class Refused(Exception):
    """A reason not to submit."""


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise Refused(f"git {' '.join(args)} failed in {repo}: {result.stderr.strip()}")
    return result.stdout


def snapshot(repo: Path, tree: Path) -> Path:
    """``tree/SNAPSHOT_DIR/<commit>``: SPINLABS_REPO's src and scripts/cluster at its HEAD commit."""
    if not (repo / ".git").exists():
        raise Refused(f"SPINLABS_REPO is not a git checkout: {repo}")
    commit = _git(repo, "rev-parse", "--short=12", "HEAD").strip()
    if _git(repo, "status", "--porcelain", "--untracked-files=no", "--", *SNAPSHOT_PARTS).strip():
        print(f"WARNING: {repo} has uncommitted changes in {' or '.join(SNAPSHOT_PARTS)}; the job runs commit "
              f"{commit} without them", file=sys.stderr)
    code = tree / SNAPSHOT_DIR / commit
    if not (code / RUNNER).is_file():
        partial = code.with_name(f"{code.name}.tmp.{os.getpid()}")
        partial.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "-C", str(repo), "archive", commit, *SNAPSHOT_PARTS], capture_output=True)
        untar = subprocess.run(["tar", "-x", "-C", str(partial)], input=archive.stdout, capture_output=True)
        if archive.returncode != 0 or untar.returncode != 0:
            shutil.rmtree(partial, ignore_errors=True)
            raise Refused(f"could not snapshot {repo} at {commit} into {code}")
        try:
            partial.rename(code)
        except OSError:  # another submission made it meanwhile
            shutil.rmtree(partial, ignore_errors=True)
    if not (code / RUNNER).is_file():
        raise Refused(f"commit {commit} of {repo} has no {RUNNER} -- update the checkout (git pull)")
    return code


def preview(tree: Path, script: str, env: dict[str, str]) -> None:
    """What must hold before the job is submitted; raises Refused otherwise.

    A tree (its input/ holds the runs' input: perturbation and convergence trees) gets its setup check,
    spinlabs.vasp.verify.submit_check, which prints its own reasons (and asks about warnings).
    """
    if (tree / "input").is_dir():
        from spinlabs.vasp.verify import submit_check

        if submit_check(tree, script, env) != 0:
            raise Refused()  # submit_check printed its reasons


def _from_snapshot(code: Path, script: str, sbatch_args: list[str]) -> int:
    """Steps 3 and 4, run by the snapshot's own copy of this module."""
    tree = Path.cwd()
    preview(tree, script, dict(os.environ))
    sbatch = shutil.which("sbatch")
    if sbatch is None:
        raise Refused("sbatch not found -- submit from a login node")
    print(f"Submitting {tree / script} with spinlabs commit {code.name} (snapshot {code})")
    sys.stdout.flush()
    os.execv(sbatch, [sbatch, f"--export=ALL,SPINLABS_CODE={code}", *sbatch_args, script])
    return 0  # not reached


def _submit(repo: Path, script: str, sbatch_args: list[str]) -> int:
    """Steps 1 and 2: snapshot, then hand over to the snapshot's copy of this module."""
    tree = Path.cwd()
    if not (tree / script).is_file() or Path(script).parent != Path("."):
        raise Refused(f"run {Path(script).name} from its own folder (cd there, then sh {Path(script).name}); "
                      f"the job runs in the folder it is submitted from, here {tree}")
    if shutil.which("sbatch") is None:
        raise Refused("sbatch not found -- submit from a login node")
    code = snapshot(repo, tree)
    if not (code / "src" / "spinlabs" / "vasp" / "submit.py").is_file():
        raise Refused(f"the snapshot {code} has no spinlabs.vasp.submit -- commit and pull the checkout")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(code / "src"), os.environ.get("PYTHONPATH")]))}
    return subprocess.run([sys.executable, "-m", "spinlabs.vasp.submit", "--from-snapshot", str(code), script,
                           *sbatch_args], env=env).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spinlabs.vasp.submit", description=__doc__.splitlines()[0])
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", type=Path, help="SPINLABS_REPO, the checkout to snapshot")
    source.add_argument("--from-snapshot", type=Path, help=argparse.SUPPRESS)  # step 2: the snapshot's copy
    ap.add_argument("script", help="the job script, in the current folder")
    ap.add_argument("sbatch_args", nargs=argparse.REMAINDER, help="passed on to sbatch")
    args = ap.parse_args(argv)
    try:
        if args.from_snapshot is not None:
            return _from_snapshot(args.from_snapshot.resolve(), args.script, args.sbatch_args)
        return _submit(args.repo.expanduser().resolve(), args.script, args.sbatch_args)
    except Refused as reason:
        if str(reason):
            print(f"{REFUSED}: {reason}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
