"""kingdonb fork: `strata launch` adopting a model keeps a run config with a key owner-only (strata_cli/launch/adopt.py write).

Every other writer is upstream's and is tested in test_private_run_configs.py. The two run configs that only the fork writes
(setup.py write_fork_config) are tested with their models: test_cascade3_control.py and tools/test_setup_mac_q36.py.

KeyListAsText: a run config can hold several keys as a list, and setup, a launch and --show-key pass a config's keys on as one text."""
from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_cli import cli  # noqa: E402
from strata_cli.launch import access, adopt, cmd as launch_cmd  # noqa: E402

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


class KeyListAsText(unittest.TestCase):
    """["k1", "k2"] became the text "['k1', 'k2']". The server read that as the two keys "['k1'" and "'k2']", so k1 and k2 were refused."""

    KEYS = ["sk-1", " sk-2 "]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "strata-q2_0.json"

    def config(self, key):
        args = ["--native", "x", "--max-context", "65536"]
        cfg = {"model_name": "Q2_0", "args": args, "args_written": args, "state_epoch": 1, "api_key": key}
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        return cfg

    def accepted(self, text):
        from serve.server_parts.http_api import api_key_of, matched_key
        self.assertIsInstance(text, str)
        return [k for k in ("sk-1", "sk-2") if matched_key(k, api_key_of(text))]

    def test_a_shared_launch_keeps_every_key(self):
        self.config(self.KEYS)
        profile = {"id": "launch-office", "source_config": str(self.path)}
        with mock.patch("strata_control.profiles.load", return_value=(profile, 1)), \
                mock.patch("strata_control.profiles.list_profiles", return_value=[profile]):
            for name in ("office", None):
                self.assertEqual(self.accepted(access.kept_key(name)), ["sk-1", "sk-2"], name)

    def test_show_key_prints_keys_and_not_a_python_list(self):
        self.config(self.KEYS)
        with mock.patch("strata_control.models.list_installed", return_value={"models": [{"id": "q2_0", "source_config": str(self.path)}]}):
            (_, _, text), = launch_cmd.setup_config_keys()
        self.assertEqual(self.accepted(text), ["sk-1", "sk-2"])
        with mock.patch.object(launch_cmd, "running_launches", return_value=[{"config": str(self.path), "port": 8080}]):
            self.assertEqual(self.accepted(launch_cmd.launch_info()["key"]), ["sk-1", "sk-2"])

    def refresh(self, key):
        """The --api-key that setup's own refresh of an old config gives to the setup it starts; None: it starts none."""
        import setup
        cfg = self.config(key)
        with mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(returncode=1)) as run:
            self.assertFalse(setup.refresh_untouched_config(self.path, cfg))
        if not run.called:
            return None
        cmd = run.call_args.args[0]
        return cmd[cmd.index("--api-key") + 1] if "--api-key" in cmd else ""

    def test_the_refresh_after_an_update_keeps_every_key(self):
        self.assertEqual(self.accepted(self.refresh(self.KEYS)), ["sk-1", "sk-2"])

    def test_one_key_and_no_key_are_passed_on_as_before(self):
        for key, text in (("sk-1", "sk-1"), ("sk-1, sk-2", "sk-1, sk-2"), ("none", "none"), ("", ""), (None, "")):
            self.assertEqual(self.refresh(key), text, key)

    def test_a_list_that_is_no_text_is_left_alone(self):
        """A key with a comma in it would become two keys that nobody chose, and the one key "none" would open the server to everybody."""
        for keys in (["sk-1", "sk,2"], ["None"]):
            with self.subTest(keys=keys):
                self.assertIsNone(self.refresh(keys), "the config stays as it is")
                other = self.path.with_name("other.json")
                other.write_text(json.dumps({"api_key": "sk-of-another-launch"}), encoding="utf-8")
                rows = [{"id": "launch-office", "source_config": str(self.path)}, {"id": "launch-other", "source_config": str(other)}]
                with mock.patch("strata_control.profiles.load", return_value=(rows[0], 1)), \
                        mock.patch("strata_control.profiles.list_profiles", return_value=rows):
                    self.assertIsNone(access.kept_key("office"), "a new key is made, and the launch says so")
                    self.assertEqual(access.kept_key(), "sk-of-another-launch")

    def show_key(self, running, models):
        out, err = io.StringIO(), io.StringIO()
        rows = [{"config": str(self.path), "port": 8080, "name": "office"}] if running else []
        listed = {"models": [{"id": "q2_0", "source_config": str(self.path)}] if models else []}
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(launch_cmd, "running_launches", return_value=rows), \
                mock.patch("strata_control.models.list_installed", return_value=listed):
            code = cli.main(["launch", "--show-key"])
        return code, out.getvalue().strip(), err.getvalue()

    def test_show_key_says_where_keys_without_a_text_are(self):
        for where in ({"running": True, "models": False}, {"running": False, "models": True}):
            with self.subTest(**where):
                self.config(["sk-1", "sk,2"])
                code, out, err = self.show_key(**where)
                self.assertEqual((code, out), (5, ""))
                self.assertIn("run config", err)
                self.assertNotIn("sk", err)
                self.config(self.KEYS)
                self.assertEqual(self.show_key(**where)[:2], (0, "sk-1,sk-2"))
                self.config(" None ")                    # no key on purpose
                self.assertIn("There is no API key", self.show_key(**where)[2])


if __name__ == "__main__":
    unittest.main()
