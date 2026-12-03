"""spinlabs.vasp.submit: the login-node part of ``sh run_*.sh`` (snapshot, preview with the snapshot's code,
sbatch), run against a git checkout of this src and a stand-in sbatch."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


@pytest.fixture
def checkout(tmp_path):
    """A committed checkout holding this src and a runner, and a stand-in sbatch on the PATH."""
    if shutil.which("git") is None:
        pytest.skip("needs git")
    repo = tmp_path / "spinlabs"
    shutil.copytree(SRC, repo / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    (repo / "scripts" / "cluster").mkdir(parents=True)
    (repo / "scripts" / "cluster" / "perturbation_runner.sh").write_text("echo runner\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "v1")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {tmp_path}/sbatch_args\n')
    (bin_dir / "sbatch").chmod(0o755)
    return repo


def _tree(tmp_path: Path, incar: str) -> Path:
    tree = tmp_path / "tree"
    (tree / "input").mkdir(parents=True)
    (tree / "input" / "INCAR").write_text(incar)
    (tmp_path / "phon.npz").write_bytes(b"x")
    (tree / "run_x.sh").write_text(f"BINARY=/bin/true\nPHONON_PATH={tmp_path / 'phon.npz'}\n"
                                   f"SPINLABS_REPO={tmp_path / 'spinlabs'}\n")
    return tree


def _submit(tmp_path: Path, folder: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
           "PYTHONPATH": str(tmp_path / "spinlabs" / "src")}
    return subprocess.run([sys.executable, "-m", "spinlabs.vasp.submit", "--repo", str(tmp_path / "spinlabs"), *args],
                          cwd=folder, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def test_a_clean_tree_is_snapshotted_checked_and_submitted(checkout, tmp_path):
    tree = _tree(tmp_path, "LDMATRIX = .TRUE.\nISYM = 0\n")
    commit = _git(checkout, "rev-parse", "--short=12", "HEAD")

    r = _submit(tmp_path, tree, "run_x.sh", "--array=0-3")

    assert r.returncode == 0, r.stderr
    code = tree / ".spinlabs-code" / commit
    assert (code / "src" / "spinlabs" / "vasp" / "submit.py").is_file()
    assert "setup check passed" in r.stdout and f"spinlabs commit {commit}" in r.stdout
    assert (tmp_path / "sbatch_args").read_text().splitlines() == [
        f"--export=ALL,SPINLABS_CODE={code}", "--array=0-3", "run_x.sh"]


def test_a_failed_setup_check_submits_nothing(checkout, tmp_path):
    tree = _tree(tmp_path, "LDMATRIX = .TRUE.\nALGO = None\nISYM = 0\n")

    r = _submit(tmp_path, tree, "run_x.sh")

    assert r.returncode == 1
    assert "unable to start simulations: INCAR ALGO=None" in r.stdout
    assert r.stdout.count("unable to start simulations") == 1 and "unable" not in r.stderr  # said once
    assert not (tmp_path / "sbatch_args").exists()


def test_warnings_without_a_terminal_to_confirm_them_submit_nothing(checkout, tmp_path):
    tree = _tree(tmp_path, "LDMATRIX = .TRUE.\nISYM = 0\nENCUT = 520\nENCUT = 600\n")

    r = _submit(tmp_path, tree, "run_x.sh")

    assert r.returncode == 1
    assert "ENCUT is set 2 times with different values" in r.stdout
    assert not (tmp_path / "sbatch_args").exists()


def test_a_script_outside_the_current_folder_is_refused(checkout, tmp_path):
    tree = _tree(tmp_path, "LDMATRIX = .TRUE.\nISYM = 0\n")

    r = _submit(tmp_path, tmp_path, str(tree / "run_x.sh"))

    assert r.returncode == 1 and "unable to start simulations: run run_x.sh from its own folder" in r.stderr
    assert not (tmp_path / "sbatch_args").exists() and not (tmp_path / ".spinlabs-code").exists()


def test_a_ground_state_folder_has_no_tree_check(checkout, tmp_path):
    folder = tmp_path / "ZFS_AO"
    folder.mkdir()
    (folder / "run_ground_state.sh").write_text("ORDER=ground_state\n")

    r = _submit(tmp_path, folder, "run_ground_state.sh")

    assert r.returncode == 0, r.stderr
    assert "setup check" not in r.stdout and (tmp_path / "sbatch_args").exists()


def test_not_a_git_checkout_is_refused(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "sbatch").write_text("#!/bin/sh\n")
    (tmp_path / "bin" / "sbatch").chmod(0o755)
    tree = _tree(tmp_path, "LDMATRIX = .TRUE.\n")
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "PYTHONPATH": str(SRC)}

    r = subprocess.run([sys.executable, "-m", "spinlabs.vasp.submit", "--repo", str(tmp_path / "nowhere"), "run_x.sh"],
                       cwd=tree, env=env, capture_output=True, text=True)

    assert r.returncode == 1 and f"SPINLABS_REPO is not a git checkout: {tmp_path / 'nowhere'}" in r.stderr
