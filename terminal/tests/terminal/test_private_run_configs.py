"""A run config that holds a key (the server's API key, the headers of an MCP server) is readable by its owner only, whoever in Strata writes it and whichever copy it leaves beside it.
`strata launch` writes its own configs 0600 (Runner write_private); these are the other writers. Every one of them is called as Strata calls it, on a file in a temporary folder."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from serve import runconfig  # noqa: E402
from strata_control import model_reset, models_move, qwen4_move  # noqa: E402

SECRETS = ({"api_key": "k"}, {"api_key": ["k1", "k2"]}, {"api_keys": {"k": {"max_concurrent": 1}}}, {"telemetry_read_key": "t"},
           {"mcp_servers": {"search": {"url": "http://127.0.0.1:3000/mcp", "headers": {"Authorization": "Bearer t"}}}},
           {"mcpServers": {"search": {"command": "search-server", "env": {"TOKEN": "t"}}}})
NO_SECRETS = ({}, {"api_key": ""}, {"api_key": "none"}, {"api_keys": {}}, {"mcp_servers": {"search": {"url": "http://127.0.0.1:3000/mcp"}}})


@unittest.skipIf(os.name == "nt", "the mode bits do not decide who reads a file on Windows")
class PrivateRunConfigs(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o022))
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)
        self.path = self.dir / "strata-model.json"
        self.new = self.dir / "new"
        (self.new / "models").mkdir(parents=True)
        (self.new / "models" / "m.gguf").write_text("x")

    # ---- the writers

    def web_page(self, cfg):
        runconfig.save(self.path, {**cfg, "idle_unload_s": 600})

    def setup_again(self, cfg):
        with contextlib.redirect_stdout(io.StringIO()):
            setup.write_setup_config(self.path, {**cfg, "model_name": "model"})

    def setup_moves_the_ram_budget(self, _cfg):
        with mock.patch.object(setup, "migrate_ram_budget", lambda old: {**old, "moved": True}):
            self.assertEqual(setup.migrate_run_configs(self.dir), [self.path.name])

    def engine_move(self, cfg):
        qwen4_move.write_config(self.path, {**cfg, "idle_unload_s": 600})

    def models_moved(self, _cfg):
        self.assertTrue(models_move.repoint_config(self.path, self.dir / "old", self.new))

    def model_reset(self, _cfg):
        setup_module = types.SimpleNamespace(SETUP_KEYS=frozenset(), SETUP_ENV=frozenset(), hardware_key=lambda *a: None, load_settings=dict, save_settings=lambda s: None)
        model_reset.apply(self.path, setup_module=setup_module)

    # ---- the check: the mode of everything the writer leaves

    def written(self, writer, extra, before):
        for old in self.dir.glob("strata-model.json*"):
            old.unlink()
        cfg = {"args": [str(self.dir / "old" / "models" / "m.gguf")], **extra}
        self.path.write_text(json.dumps(cfg))
        os.chmod(self.path, before)
        writer(cfg)
        return {p.name.split("-20")[0]: oct(stat.S_IMODE(p.stat().st_mode)) for p in self.dir.glob("strata-model.json*")}

    def check(self, writer, names):
        for umask in (0o022, 0o002):                    # new files are 0644 with the first, 0664 with the second (the usual one on Ubuntu)
            os.umask(umask)
            for extra in SECRETS:
                for before in (0o600, 0o664):           # as `strata launch` or the person left it; as an earlier Strata left it
                    self.assertEqual(self.written(writer, extra, before), dict.fromkeys(names, "0o600"), (oct(umask), extra, oct(before)))
            self.assertEqual(self.written(writer, {}, 0o600), dict.fromkeys(names, "0o600"), "a file the person made private stays private")

    def test_a_model_setting_saved_on_the_web_page(self):
        self.check(self.web_page, ("strata-model.json", "strata-model.json.bak"))

    def test_setup_run_again(self):
        self.check(self.setup_again, ("strata-model.json", "strata-model.json.bak"))

    def test_setup_moving_the_ram_budget(self):
        self.check(self.setup_moves_the_ram_budget, ("strata-model.json", "strata-model.json.bak"))

    def test_the_move_to_the_main_engine(self):
        self.check(self.engine_move, ("strata-model.json", "strata-model.json.bak"))

    def test_the_move_of_the_model_files(self):
        self.check(self.models_moved, ("strata-model.json",))

    def test_the_copy_a_reset_keeps(self):
        self.check(self.model_reset, ("strata-model.json.reset",))

    def test_the_first_config_setup_writes(self):
        for extra in SECRETS:
            self.path.unlink(missing_ok=True)
            setup.write_config(self.path, {"args": [], **extra})
            self.assertEqual(oct(stat.S_IMODE(self.path.stat().st_mode)), "0o600", extra)

    def test_a_config_without_a_key_is_written_as_before(self):
        for umask, default in ((0o022, "0o644"), (0o002, "0o664")):
            os.umask(umask)
            for extra in NO_SECRETS:
                for writer in (self.web_page, self.setup_again, self.setup_moves_the_ram_budget, self.engine_move, self.models_moved, self.model_reset):
                    self.assertEqual(set(self.written(writer, extra, 0o644).values()), {default}, (writer.__name__, extra))

    def test_nobody_else_can_read_a_file_while_it_is_written(self):
        """Owner-only before the first byte goes in, also where a stopped run left a readable temporary file of that name."""
        cfg = {"api_key": "k", "args": [str(self.dir / "old" / "models" / "m.gguf")]}
        self.path.write_text(json.dumps(cfg))
        os.chmod(self.path, 0o600)
        for left in (".tmp", ".move.tmp", ".move-tmp"):
            (self.dir / (self.path.name + left)).write_text("{}")
        seen = {}

        def watched(real, at):
            def call(*a, **k):
                p = Path(a[at])
                seen.setdefault(p.name.split("-20")[0], set()).add(oct(stat.S_IMODE(p.stat().st_mode)) if p.exists() else "not there yet")
                return real(*a, **k)
            return call
        with mock.patch.object(Path, "write_text", watched(Path.write_text, 0)), mock.patch.object(Path, "write_bytes", watched(Path.write_bytes, 0)), \
                mock.patch.object(shutil, "copyfile", watched(shutil.copyfile, 1)):
            for writer in (self.web_page, self.setup_again, self.setup_moves_the_ram_budget, self.engine_move, self.models_moved, self.model_reset):
                writer(cfg)
        self.assertEqual(seen, dict.fromkeys(["strata-model.json" + end for end in (".bak", ".tmp", ".move.tmp", ".move-tmp", ".reset")], {"0o600"}))

    @unittest.skipIf(getattr(os, "geteuid", lambda: 1)() == 0, "root reads every file")
    def test_a_config_that_cannot_be_read_does_not_cost_its_last_copy(self):
        """Another account's 0600 config: no copy can be made of it, so the copy from before has to stay."""
        self.path.write_text(json.dumps({"api_key": "k"}))
        bak = self.dir / (self.path.name + ".bak")
        bak.write_text("the last good one")
        os.chmod(self.path, 0)
        self.setup_again({"api_key": "k"})
        self.assertEqual(bak.read_text(), "the last good one")

    def test_a_config_rewritten_by_root_still_belongs_to_its_account(self):
        """0600 and root's would lock the person out of their own config after one `sudo`."""
        self.path.write_text(json.dumps({"api_key": "k"}))
        st = self.path.stat()
        with mock.patch.object(os, "fchown") as chown:
            runconfig.save(self.path, {"api_key": "k", "idle_unload_s": 600})
        self.assertEqual([c.args[1:] for c in chown.call_args_list], [(st.st_uid, st.st_gid)] * 2)       # the .bak and the config


if __name__ == "__main__":
    unittest.main()
