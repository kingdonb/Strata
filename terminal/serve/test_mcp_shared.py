"""serve/test_mcp_shared.py - one mcp.json in the Strata settings folder gives every model its MCP servers: what a
model's own run config and --mcp-config do to it, what a damaged or readable-by-all file does, and that the server
program finds it whatever model it starts.  No GPU, no pack, no network beyond loopback.

    python -m pytest serve/test_mcp_shared.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mcp  # noqa: E402
from serve.test_mcp import stdio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TICKETS = {"url": "http://127.0.0.1:9/mcp", "headers": {"Authorization": "Bearer made-up"}}


class Shared(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name) / "mcp.json"

    def hub(self, shared, cfg=None, **more):
        """(names and entries, settings, what was printed) with this shared file and this run config"""
        if shared is not None:
            self.file.write_text(shared if isinstance(shared, str) else json.dumps(shared), encoding="utf-8")
            self.file.chmod(0o600)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            hub = mcp.hub_from_config(cfg or {}, shared=self.file, **more)
        return ({}, {}, out.getvalue()) if hub is None else \
            ({name: server.cfg for name, server in hub.servers.items()}, hub.settings, out.getvalue())

    def test_a_model_without_servers_gets_the_shared_ones(self):
        for key in ("mcpServers", "mcp_servers"):
            with self.subTest(key=key):
                servers, settings, said = self.hub({key: {"tickets": TICKETS}, "mcp": {"max_rounds": 16}},
                                                   defaults={"strata": stdio()})
                self.assertEqual(sorted(servers), ["strata", "tickets"])      # beside Strata's own, not instead of it
                self.assertEqual(servers["tickets"]["url"], TICKETS["url"])
                self.assertEqual(settings["max_rounds"], 16)
                self.assertIn(f"from {self.file}: tickets", said)
                self.assertNotIn("made-up", said)

    def test_no_file_changes_nothing(self):
        self.assertEqual(self.hub(None), ({}, {}, ""))
        self.assertEqual(sorted(self.hub(None, {"mcp_servers": {"own": stdio()}})[0]), ["own"])

    def test_the_model_has_the_last_word(self):
        shared = {"mcpServers": {"tickets": TICKETS, "search": {"command": "shared"}, "strata": {"command": "x", "disabled": True}},
                  "mcp": {"max_rounds": 16, "timeout_s": 5}}
        cfg = {"mcp_servers": {"search": {"command": "own"}, "tickets": {"disabled": True}}, "mcp": {"max_rounds": 3}}
        servers, settings, said = self.hub(shared, cfg, defaults={"strata": stdio()})
        self.assertEqual({name: entry["command"] for name, entry in servers.items()}, {"search": "own"})
        self.assertEqual((settings["max_rounds"], settings["timeout_s"]), (3, 5.0))
        self.assertNotIn("tickets", said)                                     # only what this model really gets

    def test_the_command_line_file_comes_before_it(self):
        other = self.file.with_name("other.json")
        other.write_text(json.dumps({"mcpServers": {"search": {"command": "line"}, "off": {"disabled": True}}}), encoding="utf-8")
        servers, _, _ = self.hub({"mcpServers": {"search": {"command": "shared"}, "off": TICKETS, "tickets": TICKETS}},
                                 mcp_config_path=str(other))
        self.assertEqual({name: entry.get("command") for name, entry in servers.items()}, {"search": "line", "tickets": None})

    def test_a_damaged_file_stops_the_start_and_names_itself(self):
        for text in ('{"mcpServers": {', '[]', '{"servers": {}}', '{"mcpServers": []}', '{"mcpServers": {"a": {}}}',
                     '{"mcpServers": {}, "mcp": {"max_rounds": 0}}', '{"mcpServers": {}, "mcp": [1]}'):
            with self.subTest(text=text):
                with self.assertRaises(SystemExit) as stopped:
                    self.hub(text)
                self.assertIn(str(self.file), str(stopped.exception))

    @unittest.skipIf(os.name == "nt", "the mode bits do not decide on Windows")
    def test_a_key_that_others_can_read_is_said(self):
        for servers, mode, loud in (({"tickets": TICKETS}, 0o644, True), ({"tickets": TICKETS}, 0o640, True),
                                    ({"tickets": TICKETS}, 0o600, False),
                                    ({"search": {"command": "x"}}, 0o644, False)):
            with self.subTest(servers=list(servers), mode=oct(mode)):
                self.hub({"mcpServers": servers})
                self.file.chmod(mode)
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    mcp.hub_from_config({}, shared=self.file)
                self.assertEqual("WARNING" in out.getvalue(), loud, out.getvalue())
                self.assertEqual(f"chmod 600 {self.file}" in out.getvalue(), loud)

    def test_a_file_saved_by_windows_notepad(self):
        self.assertIn("tickets", self.hub("\ufeff" + json.dumps({"mcpServers": {"tickets": TICKETS}}))[0])

    @unittest.skipIf(os.name == "nt", "a link needs a right of its own on Windows")
    def test_a_link_to_nothing_is_not_no_file(self):
        self.file.symlink_to(self.file.with_name("gone.json"))
        with self.assertRaisesRegex(SystemExit, "mcp.json"):
            self.hub(None)

    def test_where_the_file_is(self):
        from strata_control import profiles
        self.assertEqual(mcp.shared_config(), profiles.profile_dir().parent / "mcp.json")
        if os.name != "nt":
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": ""}):           # set and empty is not set: never the working folder
                os.environ.pop("STRATA_PROFILE_DIR", None)
                self.assertEqual(mcp.shared_config(), Path.home() / ".config" / "strata" / "mcp.json")
        with mock.patch("pathlib.Path.home", side_effect=RuntimeError("no home")), mock.patch.dict(os.environ):
            for name in ("XDG_CONFIG_HOME", "APPDATA", "STRATA_PROFILE_DIR"):
                os.environ.pop(name, None)
            self.assertIsNone(mcp.shared_config())


class Start(unittest.TestCase):
    """The server program: two models' run configs that name no servers, one shared file."""

    def start(self, home, *flags):
        """(the servers GET /mcp lists or None, the output)"""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if k not in ("STRATA_PROFILE_DIR", "STRATA_API_KEY")}
        env.update(HOME=str(home), USERPROFILE=str(home), APPDATA=str(home / ".config"), XDG_CONFIG_HOME=str(home / ".config"),
                   PYTHONPATH=str(ROOT))
        with tempfile.TemporaryFile("w+", encoding="utf-8") as out:
            p = subprocess.Popen([sys.executable, "-c", "import sys; from serve import server; sys.exit(server.main(sys.argv[1:]))",
                                  "--engine", "mock", "--host", "127.0.0.1", "--port", str(port), *flags],
                                 cwd=home, env=env, stdout=out, stderr=subprocess.STDOUT)
            names, until = None, time.monotonic() + 45
            try:
                while names is None and p.poll() is None and time.monotonic() < until:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/mcp", timeout=5) as r:
                            names = sorted(server["name"] for server in json.load(r)["servers"])
                    except OSError:
                        time.sleep(0.1)
            finally:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=15)
            out.seek(0)
            return names, out.read()

    def test_every_model_gets_it(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            folder = home / ".config" / ("Strata" if os.name == "nt" else "strata")
            folder.mkdir(parents=True)
            shared = folder / "mcp.json"
            shared.write_text(json.dumps({"mcpServers": {"tickets": TICKETS}}), encoding="utf-8")
            shared.chmod(0o600)
            for model in ("first", "second"):
                with self.subTest(model=model):
                    cfg = home / f"strata-{model}.json"
                    cfg.write_text(json.dumps({"model_name": model}), encoding="utf-8")
                    names, said = self.start(home, "--config", str(cfg))
                    self.assertIn("tickets", names or [], said)
                    self.assertIn(f"from {shared}: tickets", said)
            with self.subTest("a strictly offline start leaves it out and says so"):
                names, said = self.start(home, "--offline")
                self.assertEqual(names, [], said)
                self.assertIn(f"--offline: the MCP servers in {shared} are left out", said)


if __name__ == "__main__":
    unittest.main()
