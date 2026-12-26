"""kingdonb fork: `strata launch` adopting a model keeps a run config with a key owner-only (strata_cli/launch/adopt.py write).

Every other writer is upstream's and is tested in test_private_run_configs.py. The two run configs that only the fork writes
(setup.py write_fork_config) are tested with their models: test_cascade3_control.py and tools/test_setup_mac_q36.py."""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_cli.launch import adopt  # noqa: E402

TICKETS = {"chudmax-tickets": {"url": "http://chudmax/mcp", "headers": {"Authorization": "Bearer x"}}}


@unittest.skipIf(os.name == "nt", "the mode bits do not decide who reads a file on Windows")
class Adopt(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o002))      # Ubuntu's default for a user: new files 0664, the case seen on chudmax
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "strata-model.json"

    def mode(self) -> int:
        return stat.S_IMODE(os.stat(self.path).st_mode)

    def test_the_kept_mcp_servers_are_private(self):
        self.path.write_text(json.dumps({"mcp_servers": TICKETS}))
        os.chmod(self.path, 0o664)                      # an earlier Strata left it like this
        adopt.write(self.path, {"args": []})
        self.assertEqual(json.loads(self.path.read_text())["mcp_servers"], TICKETS)
        self.assertEqual(self.mode(), 0o600)

    def test_a_config_without_a_key_is_written_as_before(self):
        adopt.write(self.path, {"args": []})
        self.assertEqual(self.mode(), 0o664)


if __name__ == "__main__":
    unittest.main()
