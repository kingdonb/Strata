"""Deleting a Hy4-Flash build left its Engram file (67.6 GB) on the disk and did not name it, and Storage did not count it.

Cause: tools/strata_mcp.py Strata.FILE_FLAGS had no `--engram`, and the Engram is a .strata file, so the search for other .gguf files did not find it either.  Every Hy4-Flash build uses
the same Engram file: it stays while another installed build names it and goes with the last one.

    python -m pytest tools/test_hy4_delete.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import strata_mcp as mcp  # noqa: E402
from strata_control import hy4_family as F, provenance  # noqa: E402


class DeleteHy4(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "strata"
        self.models = self.root / "models" / F.FAMILY
        self.models.mkdir(parents=True)
        state = Path(self.tmp.name) / "state"                      # the provenance ledger lives in the state folder
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(state), "XDG_STATE_HOME": str(state)})
        env.start()
        self.addCleanup(env.stop)
        self.engram, self.vision = self.file(F.ENGRAM_FILE), self.file(F.VISION_FILE)
        self.sq64, self.sq96 = self.config("SQ-64"), self.config("SQ-96")

    def file(self, name: str) -> Path:
        """A 10-byte model file Strata downloaded: only a file in the ledger is ever deleted."""
        p = self.models / name
        p.write_bytes(b"x" * 10)
        provenance.record_download(p, what="test")
        return p

    def config(self, build: str) -> Path:
        """The run config of one build, with the arguments setup.py's install_hy4_flash writes."""
        args = ["--native", str(self.file(F.build_file(build))), "--engram", str(self.engram), "--max-context", "32768", "--session-reuse", "1", "--vision", str(self.vision)]
        path = self.root / f"strata-{F.model_key(build)}.json"
        path.write_text(json.dumps({"arch": F.ARCH, "model_name": F.model_key(build), "args": args}), encoding="utf-8")
        return path

    def names(self, items) -> set:
        return {Path(i["path"]).name for i in items}

    def test_storage_counts_the_shared_engram_once(self):
        usage = mcp.Strata(self.root).disk_usage()
        self.assertEqual(usage["total_bytes"], 40, usage)            # two builds, one Engram file, one Vision file
        self.assertEqual(usage["shared_bytes"], 20, usage)

    def test_the_engram_stays_while_another_build_uses_it(self):
        plan = mcp.Strata(self.root).removal_plan(self.sq64)
        self.assertEqual(self.names(plan["remove"]), {F.build_file("SQ-64"), self.sq64.name}, plan)
        self.assertEqual(self.names(plan["keep"]), {F.ENGRAM_FILE, F.VISION_FILE}, plan)

    def test_the_engram_goes_with_the_last_build(self):
        self.sq96.unlink()
        plan = mcp.Strata(self.root).removal_plan(self.sq64)
        self.assertEqual(self.names(plan["remove"]), {F.build_file("SQ-64"), F.ENGRAM_FILE, F.VISION_FILE, self.sq64.name}, plan)
        self.assertEqual(plan["keep"], [], plan)


if __name__ == "__main__":
    unittest.main()
