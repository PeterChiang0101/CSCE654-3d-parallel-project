#!/usr/bin/env python
"""Convenience E2E runner for the 3dpar 4-tier verification suite.

Examples:
  python tests/run_e2e.py                     # Mode A (offline/fixture/stable CLI checks)
  python tests/run_e2e.py --live-workspace    # Mode B (full 154-test live workspace check)
  python tests/run_e2e.py -k test_tier4       # Pass-through pytest arguments
"""
from __future__ import annotations

import glob
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent


def _resolve_pytest_cmd() -> list[str]:
    env_pytest = os.environ.get("THREEDPAR_PYTEST")
    if env_pytest and Path(env_pytest).exists():
        return [env_pytest]
    if importlib.util.find_spec("pytest") is not None:
        return [sys.executable, "-m", "pytest"]
    which_pytest = shutil.which("pytest")
    if which_pytest:
        return [which_pytest]
    candidates = [
        "/global/common/software/nersc/pe/conda-envs/26.11.0/python-3.13/nersc-python/bin/pytest",
        *sorted(glob.glob("/global/common/software/nersc/pe/conda-envs/*/python-*/nersc-python/bin/pytest")),
    ]
    for cand in candidates:
        if Path(cand).exists():
            return [cand]
    raise SystemExit("ERROR: pytest executable not found (source env/perlmutter_env.sh or set THREEDPAR_PYTEST).")


_VALUE_OPTIONS = {
    "-k", "-m", "-c", "-o", "-p", "-r", "-W",
    "--live-workspace-root", "--config-file", "--override-ini", "--tb",
    "--maxfail", "--rootdir", "--confcutdir", "--basetemp", "--junitxml",
    "--junit-xml", "--junitprefix", "--junit-prefix", "--pythonwarnings",
    "--assert", "--capture", "--color", "--code-highlight", "--durations",
    "--durations-min", "--verbosity", "--show-capture", "--deselect",
    "--ignore", "--ignore-glob", "--pastebin", "--pdbcls", "--lfnf",
    "--last-failed-no-failures", "--import-mode", "--doctest-report",
    "--doctest-glob", "--max-warnings", "--log-level", "--log-format",
    "--log-date-format", "--log-cli-level", "--log-cli-format",
    "--log-cli-date-format", "--log-file", "--log-file-mode",
    "--log-file-level", "--log-file-format", "--log-file-date-format",
    "--log-auto-indent", "--log-disable", "--anyio-mode",
}


def _has_explicit_target(args: list[str]) -> bool:
    skip_next = False
    after_double_dash = False
    for a in args:
        if skip_next:
            skip_next = False
            continue
        if after_double_dash:
            return True
        if a == "--":
            after_double_dash = True
            continue
        if a in _VALUE_OPTIONS:
            skip_next = True
            continue
        if a.startswith("-"):
            continue
        return True
    return False


def _normalize_args(args: list[str]) -> list[str]:
    """Fold `--live-workspace-root <val>` into `--live-workspace-root=<val>` so pytest's pre-plugin conftest loader never mistakes the path for a test root."""
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--live-workspace-root" and i + 1 < len(args):
            out.append(f"--live-workspace-root={args[i + 1]}")
            i += 2
        else:
            out.append(args[i])
            i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    args = _normalize_args(list(sys.argv[1:] if argv is None else argv))
    cmd = _resolve_pytest_cmd()
    has_target = _has_explicit_target(args)
    has_config = any(
        a in ("-c", "--config-file")
        or a.startswith(("-c=", "--config-file="))
        or (a.startswith("-c") and len(a) > 2)
        for a in args
    )
    if not has_config:
        cmd += ["-c", str(TESTS_DIR / "pytest.ini")]
    has_verbosity = any(
        a in ("-q", "-v", "--verbose", "--quiet")
        or a.startswith("--verbosity")
        or (a.startswith("-") and not a.startswith("--") and len(a) > 1 and set(a[1:]) <= {"q", "v"})
        for a in args
    )
    if not has_verbosity:
        cmd += ["-v"]
    cmd += args
    if not has_target:
        cmd.append(str(TESTS_DIR))
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
