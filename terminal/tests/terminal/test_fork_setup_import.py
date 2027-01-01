"""The one import of setup.py is shared by threads (upstream #13149: with a stored hardware answer, `strata launch` lost
every family except the six Qwen3.8 ones, because the hardware refresh was still importing when the menu asked)."""
from __future__ import annotations

import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import strata_mcp as M  # noqa: E402

SETUP = """import fork_import_gate as gate
gate.runs.append(1)
gate.started.set()
gate.go.wait(30)
MODELS, FAMILIES, CONTEXTS = {"m": {}}, {"only-in-setup": {}}, [1]
"""


class SharedImport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="strata-setup-import-")
        self.addCleanup(temp.cleanup)
        (Path(temp.name) / "setup.py").write_text(SETUP, encoding="utf-8")
        self.gate = types.ModuleType("fork_import_gate")
        self.gate.started, self.gate.go, self.gate.runs = threading.Event(), threading.Event(), []
        sys.modules["fork_import_gate"] = self.gate
        self.addCleanup(sys.modules.pop, "fork_import_gate", None)
        path = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), path))
        self.strata = M.Strata(temp.name)

    def test_a_second_reader_waits_for_the_import_that_is_running(self):
        first = threading.Thread(target=self.strata.setup_module, daemon=True)
        first.start()
        self.assertTrue(self.gate.started.wait(30))
        seen = []
        second = threading.Thread(target=lambda: seen.append(self.strata.tables()), daemon=True)
        second.start()
        second.join(0.3)
        early = list(seen)
        self.gate.go.set()
        first.join(30)
        second.join(30)
        self.assertEqual(early, [], "the reader answered before the import was done")
        self.assertIn("only-in-setup", seen[0][1])
        self.assertEqual(seen[0][3], "setup.py")
        self.assertEqual(self.gate.runs, [1], "setup.py is imported once")

    def test_a_setup_that_cannot_be_imported_still_gives_the_built_in_tables(self):
        (self.strata.src / "setup.py").write_text("raise SystemExit(3)\n", encoding="utf-8")
        self.assertIn("built-in", self.strata.tables()[3])
        self.assertIn("built-in", self.strata.tables()[3])


if __name__ == "__main__":
    unittest.main()
