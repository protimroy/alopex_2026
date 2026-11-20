"""Package the v59 percent source and its Python dependencies into one notebook.

The generated ipynb does not import adjacent experiment modules at runtime.  It
contains compressed copies of the v53 model/data helpers and the complete v59
credit-engine implementation in its first code cell.
"""

from __future__ import annotations

import base64
import json
import re
import zlib
from pathlib import Path
from typing import Any, Dict, List


HERE = Path(__file__).resolve().parent
PERCENT_SOURCE = HERE / "alopex_v59_char_rnn_standalone_notebook.py"
OUTPUT = HERE / "alopex_v59_char_rnn_standalone.ipynb"
V53_SOURCE = HERE / "alopex_v53_char_rnn_v42_correlative.py"
V59_SOURCE = HERE / "alopex_v59_char_rnn_forward_credit.py"


def compressed_payload(path: Path) -> str:
    data = zlib.compress(path.read_bytes(), level=9)
    return base64.b85encode(data).decode("ascii")


def embedded_bootstrap(original: str) -> str:
    start = original.index("def find_experiment_dir()")
    end_marker = 'print("PyTorch:", torch.__version__, "| device:", DEVICE)'
    end = original.index(end_marker) + len(end_marker)
    bootstrap = f'''# The following modules are embedded by build_v59_standalone_notebook.py.
import base64
import types
import zlib


def _load_embedded_module(name: str, payload: str):
    source = zlib.decompress(base64.b85decode(payload.encode("ascii"))).decode("utf-8")
    module = types.ModuleType(name)
    module.__file__ = f"<embedded {{name}}>"
    module.__package__ = ""
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


_V53_PAYLOAD = {compressed_payload(V53_SOURCE)!r}
_V59_PAYLOAD = {compressed_payload(V59_SOURCE)!r}
_v53 = _load_embedded_module("alopex_v53_char_rnn_v42_correlative", _V53_PAYLOAD)
v59 = _load_embedded_module("alopex_v59_char_rnn_forward_credit", _V59_PAYLOAD)

EXPERIMENT_DIR = Path.cwd().resolve()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("v59 core: embedded in this notebook")
print("PyTorch:", torch.__version__, "| device:", DEVICE)'''
    # importlib belongs only to the repository adapter and is unnecessary here.
    prefix = original[:start].replace("import importlib\n", "")
    return prefix + bootstrap + original[end:]


def markdown_source(lines: List[str]) -> str:
    output = []
    for line in lines:
        if line.startswith("# "):
            output.append(line[2:])
        elif line.startswith("#"):
            output.append(line[1:])
        else:
            output.append(line)
    return "".join(output)


def parse_percent_source(path: Path) -> List[Dict[str, Any]]:
    cells: List[Dict[str, Any]] = []
    kind: str | None = None
    buffer: List[str] = []

    def flush() -> None:
        nonlocal buffer
        if kind is None:
            return
        source = markdown_source(buffer) if kind == "markdown" else "".join(buffer)
        cells.append(
            {
                "cell_type": kind,
                "metadata": {},
                "source": source.splitlines(keepends=True),
                **({"execution_count": None, "outputs": []} if kind == "code" else {}),
            }
        )
        buffer = []

    marker = re.compile(r"^# %%(?: \[markdown\])?\s*$")
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if marker.match(line.rstrip("\n")):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
        else:
            buffer.append(line)
    flush()
    code_indices = [index for index, cell in enumerate(cells) if cell["cell_type"] == "code"]
    first_code = code_indices[0]
    original = "".join(cells[first_code]["source"])
    cells[first_code]["source"] = embedded_bootstrap(original).splitlines(keepends=True)
    return cells


def main() -> None:
    notebook = {
        "cells": parse_percent_source(PERCENT_SOURCE),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "v59_standalone": {
                "embedded_modules": [V53_SOURCE.name, V59_SOURCE.name],
                "generator": Path(__file__).name,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUTPUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Wrote {OUTPUT} with {len(notebook['cells'])} cells")


if __name__ == "__main__":
    main()
