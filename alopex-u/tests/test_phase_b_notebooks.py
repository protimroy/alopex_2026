from __future__ import annotations

import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PHASE_B = PROJECT / "experiments" / "phase_b"
SOURCE = PROJECT / "src" / "alopex_u"

EXPECTED_EXPERIMENTS = (
    ("adamw_null", "null", "adamw"),
    ("adamw_small", "small", "adamw"),
    ("adamw_medium", "medium", "adamw"),
    ("adamw_strong", "strong", "adamw"),
    ("adamw_orthogonal", "orthogonal", "adamw"),
    ("adamw_conflict", "conflict", "adamw"),
    ("adamw_noisy", "noisy", "adamw"),
    ("adamw_nondifferentiable", "nondifferentiable", "adamw"),
    ("muon_medium", "medium", "muon"),
    ("muon_orthogonal", "orthogonal", "muon"),
)


def _manifest() -> dict[str, object]:
    return json.loads((PHASE_B / "manifest.json").read_text(encoding="utf-8"))


def _builder():
    path = PROJECT / "scripts" / "build_phase_b_notebooks.py"
    spec = importlib.util.spec_from_file_location("phase_b_notebook_builder", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PhaseBNotebookTest(unittest.TestCase):
    def test_phase_b_manifest_is_complete_and_predeclared(self) -> None:
        manifest = _manifest()
        self.assertEqual(manifest["protocol_id"], "phase_b_1")
        self.assertEqual(manifest["schema_id"], "phase_b_1")
        self.assertEqual(manifest["package_version"], "0.0.1")
        self.assertEqual(manifest["count"], 10)
        self.assertIs(manifest["standalone"], True)
        self.assertIs(manifest["evidence_default"], False)

        entries = manifest["experiments"]
        observed = tuple(
            (entry["experiment"], entry["regime"], entry["optimizer"])
            for entry in entries
        )
        self.assertEqual(observed, EXPECTED_EXPERIMENTS)
        self.assertEqual(len({entry["notebook"] for entry in entries}), 10)

    def test_embedded_source_hashes_match_current_implementation(self) -> None:
        manifest = _manifest()
        builder = _builder()
        module_names = manifest["embedded_modules"]
        hashes = manifest["embedded_source_sha256"]
        self.assertEqual(set(module_names), set(hashes))
        self.assertIn("phase_b_controller.py", module_names)
        for name in module_names:
            actual = hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
            self.assertEqual(
                hashes[name],
                actual,
                f"regenerate Phase-B notebooks after changing {name}",
            )
        aggregate = hashlib.sha256(
            builder.standalone_source().strip().encode("utf-8")
        ).hexdigest()
        self.assertEqual(manifest["standalone_source_sha256"], aggregate)

    def test_every_notebook_is_standalone_and_every_code_cell_compiles(self) -> None:
        manifest = _manifest()
        expected_embedded_source = _builder().standalone_source().strip()
        for entry in manifest["experiments"]:
            path = PHASE_B / entry["notebook"]
            self.assertTrue(path.is_file())
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                entry["notebook_sha256"],
            )
            notebook = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(notebook["nbformat"], 4)
            metadata = notebook["metadata"]["alopex_u"]
            self.assertEqual(metadata["protocol_id"], "phase_b_1")
            self.assertEqual(metadata["schema_id"], "phase_b_1")
            self.assertEqual(metadata["experiment"], entry["experiment"])
            self.assertIs(metadata["standalone"], True)
            code_cells = [
                cell for cell in notebook["cells"] if cell["cell_type"] == "code"
            ]
            self.assertTrue(code_cells)
            combined = "\n".join(cell["source"] for cell in code_cells)
            self.assertNotIn("from alopex_u", combined)
            self.assertNotIn("import alopex_u", combined)
            self.assertIn("EVIDENCE_RUN = False", combined)
            self.assertIn("run_phase_b_experiment", combined)
            self.assertIn("save_phase_b_bundle", combined)
            embedded_cells = [
                cell for cell in code_cells
                if "# ---- embedded verbatim from src/alopex_u/" in cell["source"]
            ]
            self.assertEqual(len(embedded_cells), 1)
            self.assertEqual(embedded_cells[0]["source"], expected_embedded_source)
            for index, cell in enumerate(code_cells):
                compile(cell["source"], f"{path.name}:cell-{index}", "exec")

    def test_generation_did_not_place_phase_a_artifacts_under_phase_b(self) -> None:
        names = {path.name for path in (PHASE_B / "notebooks").glob("*.ipynb")}
        self.assertNotIn("00_quadratic_validation.ipynb", names)
        self.assertEqual(len(names), 10)


if __name__ == "__main__":
    unittest.main()
