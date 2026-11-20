"""Execute every code cell in the standalone Phase-B notebooks.

This dependency-light runner is used when ``nbclient`` is unavailable.  Each
notebook runs in a fresh Python process, matching a fresh-kernel execution and
preventing class/module state from leaking between experiments.  The notebook
defaults guarantee that this launches smoke runs, never the evidence campaign.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK_ROOT = PROJECT / "experiments" / "phase_b" / "notebooks"


def execute_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        exec(compile(source, f"{path}:cell-{index}", "exec"), namespace)


def _run_one(path: Path) -> tuple[str, str]:
    environment = os.environ.copy()
    environment.setdefault("MPLBACKEND", "Agg")
    environment.setdefault("MPLCONFIGDIR", "/tmp/alopex-u-mpl")
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(path)]
    completed = subprocess.run(
        command,
        cwd=PROJECT,
        env=environment,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(
            f"{path.name} failed\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    saved = next(
        (
            line
            for line in reversed(completed.stdout.splitlines())
            if "Saved unique Phase-B bundle:" in line
        ),
        "executed without a save message",
    )
    return path.name, saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        execute_notebook(args.worker)
        return
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")

    notebooks = sorted(NOTEBOOK_ROOT.glob("*.ipynb"))
    if len(notebooks) != 10:
        raise RuntimeError(f"expected 10 Phase-B notebooks, found {len(notebooks)}")
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(_run_one, path): path for path in notebooks}
        for future in as_completed(futures):
            name, saved = future.result()
            print(f"PASS {name}: {saved}", flush=True)


if __name__ == "__main__":
    main()
