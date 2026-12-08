"""kingdonb fork: run configs that hold a key stay owner-only (strata_control/private_config.py, docs/FORK.md).

On chudmax (2026-12-08) an update rewrote strata-qwen4-35b-a3b-compact.json, which held an MCP server's Authorization
header and was 0600, as 0664, and wrote its .bak as 0664 too."""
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
sys.path.insert(0, str(ROOT / "tools"))

import setup  # noqa: E402
from strata_cli.launch import adopt  # noqa: E402
from strata_control import private_config  # noqa: E402

TICKETS = {"chudmax-tickets": {"url": "http://chudmax/mcp", "headers": {"Authorization": "Bearer x"}}}


def mode(p) -> int:
    return stat.S_IMODE(os.stat(p).st_mode)


@unittest.skipIf(os.name == "nt", "the mode bits do not decide who reads a file on Windows")
class PrivateRunConfigs(unittest.TestCase):
    def setUp(self):
        self._umask = os.umask(0o002)                   # Ubuntu's default for a user: new files 0664, the case seen on chudmax
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir / "strata-model.json"

    def tearDown(self):
        os.umask(self._umask)

    def test_what_counts_as_a_secret(self):
        self.assertTrue(private_config.holds_secret({"api_key": "k"}))
        self.assertTrue(private_config.holds_secret({"mcp_servers": TICKETS}))
        self.assertTrue(private_config.holds_secret({"mcpServers": {"x": {"command": "x", "env": {"TOKEN": "t"}}}}))
        self.assertFalse(private_config.holds_secret({"mcp_servers": {"x": {"url": "http://127.0.0.1/mcp"}}}))
        self.assertFalse(private_config.holds_secret({"api_key": "", "args": []}))
        self.assertFalse(private_config.holds_secret(None))

    def test_setup_rewrites_a_config_with_an_mcp_header_owner_only(self):
        self.path.write_text("{}")
        os.chmod(self.path, 0o664)
        setup.write_config(self.path, {"args": [], "mcp_servers": TICKETS})
        self.assertEqual(mode(self.path), 0o600)

    def test_setup_never_widens_a_private_config(self):
        self.path.write_text("{}")
        os.chmod(self.path, 0o600)
        setup.write_config(self.path, {"args": []})
        self.assertEqual(mode(self.path), 0o600)

    def test_a_new_config_without_a_secret_keeps_the_default_mode(self):
        setup.write_config(self.path, {"args": []})
        self.assertEqual(mode(self.path), 0o664)

    def test_the_backup_copy_keeps_the_configs_mode(self):
        self.path.write_text(json.dumps({"mcp_servers": TICKETS}))
        os.chmod(self.path, 0o600)
        bak = self.dir / "strata-model.json.bak"
        private_config.copy_keeping_mode(self.path, bak)
        self.assertEqual(mode(bak), 0o600)
        self.assertEqual(bak.read_text(), self.path.read_text())

    def test_launch_adopt_keeps_the_mcp_servers_private(self):
        self.path.write_text(json.dumps({"mcp_servers": TICKETS}))
        os.chmod(self.path, 0o664)
        adopt.write(self.path, {"args": []})
        self.assertEqual(json.loads(self.path.read_text())["mcp_servers"], TICKETS)
        self.assertEqual(mode(self.path), 0o600)


if __name__ == "__main__":
    unittest.main()
