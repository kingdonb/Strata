"""kingdonb fork: run configs that hold a key stay owner-only (strata_control/private_config.py, docs/FORK.md).

On chudmax (2026-12-08) an update rewrote strata-qwen4-35b-a3b-compact.json, which held an MCP server's Authorization
header and was 0600, as 0664, and wrote its .bak as 0664 too. The web page's Model settings, the Qwen4 engine move, the move
of the model files and `strata models reset` did the same (found by reading, 2026-12-23)."""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import setup  # noqa: E402
from serve import runconfig  # noqa: E402
from strata_cli.launch import adopt  # noqa: E402
from strata_control import model_reset, models_move, private_config, qwen4_move  # noqa: E402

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
        self.assertTrue(private_config.holds_secret({"api_keys": {"hermes-key": {"max_concurrent": 1}}}))      # the keys are the names in the block
        self.assertTrue(private_config.holds_secret({"telemetry_read_key": "t"}))
        self.assertFalse(private_config.holds_secret({"api_keys": {}, "telemetry_read_key": ""}))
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

    def test_a_copy_of_a_readable_config_with_a_key_is_private(self):
        self.path.write_text(json.dumps({"api_key": "k"}))
        os.chmod(self.path, 0o664)                      # an earlier Strata left it like this
        bak = self.dir / "strata-model.json.bak"
        bak.write_text("{}")
        os.chmod(bak, 0o664)
        private_config.copy_keeping_mode(self.path, bak)
        self.assertEqual(mode(bak), 0o600)


@unittest.skipIf(os.name == "nt", "the mode bits do not decide who reads a file on Windows")
class EveryWriter(unittest.TestCase):
    """The writers outside setup.py: the web page's Model settings, the Qwen4 engine move, the move of the model files, the model reset."""

    def setUp(self):
        self._umask = os.umask(0o022)
        self.addCleanup(os.umask, self._umask)
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir / "strata-model.json"
        self.bak = self.dir / "strata-model.json.bak"
        self.new = self.dir / "new"
        (self.new / "models").mkdir(parents=True)
        (self.new / "models" / "m.gguf").write_text("x")

    def web_page(self, cfg):
        self.assertEqual(runconfig.save(self.path, {**cfg, "idle_unload_s": 600}), self.bak)
        return self.bak

    def engine_move(self, cfg):
        qwen4_move.write_config(self.path, {**cfg, "idle_unload_s": 600})
        return self.bak

    def models_moved(self, cfg):
        self.assertTrue(models_move.repoint_config(self.path, self.dir / "old", self.new))
        return None                                     # it keeps no copy

    def model_reset(self, cfg):
        setup_module = types.SimpleNamespace(SETUP_KEYS=frozenset(), SETUP_ENV=frozenset(), hardware_key=lambda *a: None, load_settings=dict, save_settings=lambda s: None)
        return Path(model_reset.apply(self.path, setup_module=setup_module)["backup"])      # the config itself is gone after a reset

    def check(self, extra, before, after):
        for umask in (0o022, 0o002):
            for name in ("web_page", "engine_move", "models_moved", "model_reset"):
                with self.subTest(writer=name, umask=oct(umask), extra=extra):
                    os.umask(umask)
                    for old in self.dir.glob("strata-model.json*"):
                        old.unlink()
                    cfg = {"args": [str(self.dir / "old" / "models" / "m.gguf")], **extra}
                    self.path.write_text(json.dumps(cfg))
                    os.chmod(self.path, before)
                    copy = getattr(self, name)(cfg)
                    written = [p for p in (self.path, copy) if p is not None and p.is_file()]
                    self.assertTrue(written)
                    self.assertEqual({p.name: oct(mode(p)) for p in written}, {p.name: oct(after) for p in written})
                    self.assertEqual([p.name for p in self.dir.glob("*tmp*")], [])

    def test_a_config_with_a_key_stays_private_and_so_does_its_copy(self):
        for extra in ({"api_key": "k"}, {"mcp_servers": TICKETS}, {"telemetry_read_key": "t"}):
            self.check(extra, 0o600, 0o600)

    def test_a_key_in_a_readable_config_is_made_private(self):
        self.check({"api_keys": {"k": {}}}, 0o664, 0o600)

    def test_a_config_without_a_key_keeps_its_mode(self):
        for before in (0o600, 0o640, 0o644, 0o664):
            self.check({}, before, before)

    def test_nobody_else_can_read_the_file_while_it_is_written(self):
        """The temporary file and the .bak are owner-only before the first byte goes in, also where a stopped run left a readable one."""
        cfg = {"api_key": "k", "args": [str(self.dir / "old" / "models" / "m.gguf")]}
        self.path.write_text(json.dumps(cfg))
        os.chmod(self.path, 0o600)
        stale = self.dir / "strata-model.json.tmp"
        stale.write_text("{}")
        os.chmod(stale, 0o664)
        seen, write_text, copyfile = [], Path.write_text, private_config.shutil.copyfile

        def watched_write(p, *a, **k):
            seen.append((p.name, mode(p) if p.exists() else None))
            return write_text(p, *a, **k)

        def watched_copy(src, dst, *a, **k):
            seen.append((Path(dst).name, mode(dst) if Path(dst).exists() else None))
            return copyfile(src, dst, *a, **k)
        with mock.patch.object(Path, "write_text", watched_write), mock.patch.object(private_config.shutil, "copyfile", watched_copy), \
                mock.patch.object(setup, "migrate_ram_budget", lambda old: {**old, "moved": True}):
            runconfig.save(self.path, {**cfg, "lazy_load": True})
            qwen4_move.write_config(self.path, cfg)
            setup.write_config(self.path, cfg)
            self.assertEqual(setup.migrate_run_configs(self.dir), [self.path.name])
            self.assertTrue(models_move.repoint_config(self.path, self.dir / "old", self.new))
        bak, tmp = ("strata-model.json.bak", 0o600), ("strata-model.json.tmp", 0o600)
        self.assertEqual(seen, [bak, tmp, bak, ("strata-model.json.move.tmp", 0o600), tmp, bak, tmp, ("strata-model.json.move-tmp", 0o600)])


if __name__ == "__main__":
    unittest.main()
