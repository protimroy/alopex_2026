"""Build the v6 controlled Alopex-B MNIST benchmark as a standalone notebook.

The generated notebook contains the complete implementation as ordinary cells.
It does not import earlier experiment notebooks or modules.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "alopex_b_mnist_v6_controlled_benchmark_standalone.py"
OUTPUT = HERE / "alopex_b_mnist_v6_controlled_benchmark_standalone.ipynb"


def _markdown_source(lines: List[str]) -> str:
    rendered: List[str] = []
    for line in lines:
        if line.startswith("# "):
            rendered.append(line[2:])
        elif line.startswith("#"):
            rendered.append(line[1:])
        else:
            rendered.append(line)
    return "".join(rendered)


def parse_percent_source(path: Path) -> List[Dict[str, Any]]:
    cells: List[Dict[str, Any]] = []
    kind: str | None = None
    buffer: List[str] = []
    marker = re.compile(r"^# %%(?: \[markdown\])?\s*$")

    def flush() -> None:
        nonlocal buffer
        if kind is None:
            return
        source = _markdown_source(buffer) if kind == "markdown" else "".join(buffer)
        cell: Dict[str, Any] = {
            "id": hashlib.sha1(
                f"{len(cells)}:{kind}:{source}".encode("utf-8")
            ).hexdigest()[:12],
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
        buffer = []

    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if marker.match(line.rstrip("\r\n")):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
        else:
            buffer.append(line)
    flush()
    return cells


def main() -> None:
    cells = parse_percent_source(SOURCE)
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
            "v6_standalone": {
                "controlled_benchmark": True,
                "imports_previous_experiments": False,
                "generator": Path(__file__).name,
                "source": SOURCE.name,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUTPUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote {OUTPUT} with {len(cells)} cells")


if __name__ == "__main__":
    main()
