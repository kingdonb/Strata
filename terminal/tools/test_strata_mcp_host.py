"""The Strata tools when a Strata server starts them for its own chat (this fork: serve/mcp.py builtin_strata_server
sets STRATA_MCP_HOST_PORT / _CONFIG / _KEY).  The tools must say which server is the chat's own, find its config
and log outside the code folder, use its key, and refuse to stop it.

A small stand-in server answers /health, /status, /v1/status and /unload on a loopback port; nothing real starts.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))                 # strata_control, which the Hy4 test patches (it failed run alone)
import strata_mcp as M  # noqa: E402

KEY = "sk-host-test"


class Fake(BaseHTTPRequestHandler):
    busy = False
    loaded = True
    unloads = 0

    def log_message(self, *a):
        pass

    def _send(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _keyed(self):
        if self.headers.get("Authorization") == f"Bearer {KEY}":
            return True
        self._send(401, {"error": {"message": "missing or wrong API key"}})
        return False

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"service": "strata", "model": "qwen-test", "max_context": 131072, "images": False,
                                    "loaded": type(self).loaded, "api_key": True})
        if not self._keyed():
            return
        if self.path == "/v1/status":
            return self._send(200, {"engine": "0.1.60", "uptime_s": 5, "activity": {"requests": 3},
                                    "last_timings": {"prompt_n": 100, "prompt_per_second": 900.0, "predicted_n": 50,
                                                     "predicted_per_second": 58.5}})
        if self.path == "/status":
            return self._send(200, {"busy": type(self).busy})
        self._send(404, {})

    def do_POST(self):
        if not self._keyed():
            return
        if self.path == "/unload":
            type(self).unloads += 1
        self._send(200, {"status": "unloaded"})


class HostedTools(unittest.TestCase):
    def setUp(self):
        Fake.busy, Fake.loaded, Fake.unloads = False, True, 0
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.code = Path(tmp.name) / "code"              # where the Terminal's code is: no config lives here
        self.data = Path(tmp.name) / "data"              # where the running model's config and log are
        self.code.mkdir()
        self.data.mkdir()
        self.log = self.data / "strata-q2_0.log"
        self.log.write_text("engine line 1\nengine line 2\n", encoding="utf-8")
        self.config = self.data / "strata-q2_0.json"
        self.config.write_text(json.dumps({"port": self.port, "log": str(self.log), "model_name": "qwen-test"}), encoding="utf-8")

    def tools(self, hosted=True, key=KEY):
        env = {M.ENV_HOST_PORT: str(self.port), M.ENV_HOST_CONFIG: str(self.config), M.ENV_HOST_KEY: key} if hosted else {}
        with mock.patch.dict(os.environ, env):
            for k in (() if hosted else (M.ENV_HOST_PORT, M.ENV_HOST_CONFIG, M.ENV_HOST_KEY)):
                os.environ.pop(k, None)
            s = M.Strata(self.code, ROOT)
        s.health_timeout = 3
        return M.Tools(s), s

    def test_the_environment_is_read_strictly(self):
        self.assertIsNone(M.host_from_env({}))
        self.assertIsNone(M.host_from_env({M.ENV_HOST_PORT: "eighty"}))
        self.assertIsNone(M.host_from_env({M.ENV_HOST_PORT: "70000"}))
        host = M.host_from_env({M.ENV_HOST_PORT: "8080", M.ENV_HOST_CONFIG: str(self.code / "missing.json")})
        self.assertEqual(host, {"port": 8080, "config": None, "key": None})

    def test_the_chats_own_server_is_found_with_its_key_and_its_config(self):
        t, s = self.tools()
        self.assertEqual(s.ports(None)[0], self.port, "the chat's own port is looked at first")
        self.assertEqual(s.api_key_for(self.port), KEY)
        self.assertEqual(s.configs(), [self.config], "the config is found although it is not in the code folder")
        info = s.probe(self.port)
        self.assertNotIn("note", info)                   # no "wants an API key this folder's configs do not have"
        self.assertEqual(info["last_request"]["predicted_per_second"], 58.5)

    def test_a_config_with_several_keys_gives_one_the_server_accepts(self):
        from serve.server_parts.http_api import api_key_of, matched_key
        for keys in (f"{KEY},sk-second", f" , {KEY} , sk-second", [KEY, "sk-second"], [f" {KEY}\n", "sk-second"], ["sk,with,commas", KEY]):
            (self.code / "strata-q2_0.json").write_text(json.dumps({"port": self.port, "api_key": keys}), encoding="utf-8")
            with self.subTest(keys=keys):
                sent = self.tools(hosted=False)[1].api_key_for(self.port)
                self.assertTrue(matched_key(sent, api_key_of(keys)), sent)
        (self.code / "strata-q2_0.json").write_text(json.dumps({"port": self.port, "api_key": f"{KEY},sk-second"}), encoding="utf-8")
        self.assertEqual(self.tools(hosted=False)[1].probe(self.port)["last_request"]["predicted_per_second"], 58.5)

    def test_keys_with_limits_of_their_own_are_keys_too(self):
        for own in ({}, {"api_key": ""}):                # "api_keys" alone: the server accepts these keys and no others
            cfg = {"port": self.port, "api_keys": {f" {KEY}": {"name": "one", "max_concurrent": 1}, "sk-second": None}, **own}
            (self.code / "strata-q2_0.json").write_text(json.dumps(cfg), encoding="utf-8")
            with self.subTest(own=own):
                self.assertEqual(self.tools(hosted=False)[1].api_key_for(self.port), KEY)
        for wrong in (5, "sk-second", ["sk-second"], None):    # the server does not start with these; the tools must not fail over them
            (self.code / "strata-q2_0.json").write_text(json.dumps({"port": self.port, "api_keys": wrong}), encoding="utf-8")
            self.assertIsNone(self.tools(hosted=False)[1].api_key_for(self.port), wrong)

    def test_the_one_key_of_a_config(self):
        limits = {"sk-3": None}
        for cfg, key in (({"api_key": "sk-1", "api_keys": limits}, "sk-1"), ({"api_key": "sk-1,sk-2"}, "sk-1"), ({"api_keys": limits}, "sk-3"),
                         ({"api_key": "none"}, None), ({"api_key": " None "}, None), ({}, None)):
            for port in (self.port, self.port + 1):      # a server can run on another port than its config says
                (self.code / "strata-q2_0.json").write_text(json.dumps({"port": port, **cfg}), encoding="utf-8")
                t, s = self.tools(hosted=False)
                with self.subTest(cfg=cfg, port=port):
                    self.assertEqual(s.api_key_for(self.port), key)
            with self.subTest(cfg=cfg, asked="how to connect"), mock.patch.object(s, "probe", return_value=None):    # the server is not running
                self.assertEqual(t.strata_connect_info()["api_key"].startswith("required"), key is not None)

    def test_status_names_the_chats_own_server_and_tells_busy_from_idle(self):
        t, s = self.tools()
        with mock.patch.object(s, "installed", return_value={"models": []}), mock.patch.object(s, "install_job", return_value=None):
            idle = t.strata_status(hardware=False)
            Fake.busy = True
            busy = t.strata_status(hardware=False)
        row = idle["running"][0]
        self.assertTrue(row["this_chat"])
        self.assertEqual(row["started_by"], M.HOST_WORDS)
        self.assertIn(", idle (this is the server and the model this chat runs on)", idle["summary"])
        self.assertIn(", busy (this is the server and the model this chat runs on; the request", busy["summary"])

    def launch_config(self):
        """A config as `strata launch` writes it: its own file name, and the engine named as a package."""
        cfg = self.data / "q2_0-128k.json"
        cfg.write_text(json.dumps({"port": self.port, "log": str(self.log), "model_name": "qwen-test",
                                   "exe": "component:strata-engine", "args": []}), encoding="utf-8")
        self.config.unlink()
        self.config = cfg

    def hy4_config(self):
        """A Hy4-Flash config as `strata launch` writes it (0.2.18): the shape engine as a package, and three .strata files."""
        models = self.data / "models" / "hy4-flash"
        models.mkdir(parents=True)
        files = {}
        for name, size in (("Hy4-Flash-SQ-64.strata", 4000), ("Hy4-Flash-Engram-Q8.strata", 5000), ("Hy4-Flash-Vision.strata", 300)):
            f = models / name
            f.write_bytes(b"\0" * size)
            f.with_name(name + ".done").write_text("{}", encoding="utf-8")   # Strata downloaded it
            files[name] = f
        cfg = self.data / "sq-64-128k.json"
        cfg.write_text(json.dumps({"port": self.port, "log": str(self.log), "model_name": "hy4-flash-sq-64", "exe": "component:strata-hy4",
                                   "args": ["--native", str(files["Hy4-Flash-SQ-64.strata"]), "--engram", str(files["Hy4-Flash-Engram-Q8.strata"]),
                                            "--max-context", "131072", "--vision", str(files["Hy4-Flash-Vision.strata"]),
                                            "--vram-experts-gb", "2.31"]}), encoding="utf-8")
        self.config.unlink()
        self.config = cfg
        return files

    def test_a_hy4_model_counts_its_engram_and_picture_files(self):
        files = self.hy4_config()
        t, s = self.tools()
        usage = s.disk_usage()["models"]["sq-64-128k"]
        self.assertEqual((usage["files"], usage["bytes"]), (3, 9300), "the Engram table and the picture reader are the model's too")
        plan = s.removal_plan(self.config)
        self.assertEqual(sorted({Path(r["path"]).name for r in plan["remove"]} & set(files)), sorted(files), "Delete takes all three files")

    def test_a_hy4_model_names_its_shape_engine_package(self):
        self.hy4_config()
        t, s = self.tools()
        found = mock.Mock(root=Path("/c/shapes/hy4/engine/0.1.64-linux-x86_64-cuda-cuda13"), version="0.1.64", backend="cuda")
        from strata_control import shape_engine
        with mock.patch.object(shape_engine, "find", return_value=found) as find, \
                mock.patch.object(s, "component_engine", side_effect=AssertionError("not the Strata engine")):
            row = s.describe_config(self.config)
            with mock.patch.object(s, "installed", return_value={"models": []}), mock.patch.object(s, "install_job", return_value=None):
                status = t.strata_status(hardware=False)
        find.assert_called_once_with("hy4")                  # looked up once, then cached
        self.assertEqual(row["engine"], {"component": "strata-hy4", "version": "0.1.64", "backend": "cuda"})
        own = status["running"][0]
        self.assertTrue(own["this_chat"])
        self.assertEqual(own["engine_version"], "0.1.60", "what the engine calls itself is kept")
        self.assertEqual(own["engine_package"]["component"], "strata-hy4")
        self.assertEqual(own["engine_package"]["version"], "0.1.64")

    def test_every_launch_config_is_listed_and_its_side_files_are_not(self):
        """`strata launch` keeps <name>.json, <name>.choices.json, <name>.tune.json and <name>.engine.log in one folder (chudmax, 0.2.18)."""
        self.hy4_config()
        other = self.data / "q2_0-256k-2.json"
        other.write_text(json.dumps({"exe": "component:strata-engine", "args": ["--max-context", "262144"], "port": 8080}), encoding="utf-8")
        os.utime(other, (2e9, 2e9))                      # the newest file: the chat's own config is still listed first
        for name, body in (("q2_0-256k-2.choices.json", {"exe": "x", "args": []}), ("q2_0-256k-2.tune.json", {"state": "done"}),
                           ("sq-64-128k.choices.json", {"model": "sq-64"}), ("notes.json", {"exe": "x"}), ("list.json", [1, 2]),
                           ("broken.json", None)):
            (self.data / name).write_text("{not json" if body is None else json.dumps(body), encoding="utf-8")
        self.code = self.data                            # serve/mcp.py starts the hosted tools with --root = the config's folder
        t, s = self.tools()
        self.assertEqual([p.name for p in s.configs()], ["sq-64-128k.json", "q2_0-256k-2.json"])
        self.assertEqual(s.find_config(None).resolve(), self.config.resolve())
        self.assertEqual(s.find_config("q2_0-256k-2").resolve(), other.resolve())
        self.assertEqual(sorted(s.disk_usage()["models"]), ["q2_0-256k-2", "sq-64-128k"])

    def test_a_launch_config_keeps_its_name_and_is_ready_with_the_engine_package(self):
        self.assertEqual(M.config_tag(Path("strata-q2_0.json")), "q2_0")
        self.assertEqual(M.config_tag(Path("q2_0-128k.json")), "q2_0-128k", "not cut by the length of 'strata-'")
        self.launch_config()
        t, s = self.tools()
        engine = self.data / "engine" / "strata"
        engine.parent.mkdir()
        engine.write_text("", encoding="utf-8")
        found = {"exe": str(engine), "root": str(engine.parent), "version": "0.1.60", "backend": "cuda"}
        # describe_config asks upstream's engine_here (0.2.16) whether the component is installed; engine_info asks the fork's lookup
        with mock.patch.object(s, "component_engine", return_value=found), \
                mock.patch.object(M.Strata, "engine_here", staticmethod(lambda reference, cfg: True)):
            d = s.describe_config(self.config)
            info = s.engine_info()
        self.assertEqual((d["model"], d["ready"], d["missing_files"]), ("q2_0-128k", True, []))
        self.assertEqual((info["version"], info["folder"], info["backend"]), ("0.1.60", str(engine.parent), "cuda"))
        with mock.patch.object(s, "component_engine", return_value=None):
            d = s.describe_config(self.config)
            self.assertEqual(s.engine_info(), {"folder": None, "version": None})
        self.assertEqual((d["ready"], d["missing_files"]), (False, ["component:strata-engine"]), "no engine package: said as before")

    def test_the_engine_package_lookup_never_raises(self):
        t, s = self.tools()
        with mock.patch.dict(os.environ, {"STRATA_COMPONENTS_DIR": str(self.data / "none")}):
            self.assertIsNone(s.component_engine())

    def test_asking_for_the_server_log_of_the_chats_own_server_gives_its_engine_log(self):
        t, s = self.tools()
        out = t.strata_logs(source="server")
        self.assertEqual(out["log"], str(self.log))
        self.assertIn("was not started by these tools", out["summary"])
        self.assertEqual(out["lines"][-1], "engine line 2")
        t2, _ = self.tools(hosted=False)
        self.assertEqual(t2.strata_logs(source="server")["lines"], [], "started by hand: the tools' own (empty) server log, as before")

    def test_without_a_host_nothing_changes(self):
        t, s = self.tools(hosted=False)
        self.assertIsNone(s.host)
        self.assertEqual(s.configs(), [])
        self.assertIsNone(s.api_key_for(self.port))
        self.assertEqual(M.McpServer(s).host_words(), "")

    def test_the_instructions_say_which_server_is_the_chats_own(self):
        t, s = self.tools()
        words = M.McpServer(s).host_words()
        self.assertIn(f"port {self.port}", words)
        self.assertIn("this_chat", words)
        self.assertIn("strata_remove and strata_reset_model only show their plan", words)
        self.assertNotIn(KEY, words)

    def test_the_log_of_the_chats_own_server_is_the_default(self):
        t, s = self.tools()
        out = t.strata_logs()
        self.assertEqual(out["log"], str(self.log))
        self.assertEqual(out["lines"][-1], "engine line 2")

    def test_stop_refuses_the_chats_own_server_even_with_force(self):
        t, s = self.tools()
        for force in (False, True):
            with self.assertRaises(M.ToolError) as e:
                t.strata_stop(force=force)
            self.assertIn("this chat runs on", str(e.exception))
        self.assertEqual(Fake.unloads, 0)

    def test_stop_refuses_the_chats_own_server_when_strata_start_started_it(self):
        self.code = self.data                            # serve/mcp.py starts the hosted tools with --root = the config's folder, where strata_start left its record
        t, s = self.tools()
        s.save_state("server", {"pid": 4242, "ident": "x", "port": self.port, "model": "q2_0"})
        with mock.patch.object(M, "proc_alive", return_value=True), mock.patch.object(M, "proc_terminate") as end, \
                mock.patch.object(M, "wait_gone", return_value=True), mock.patch.object(M, "end_group_leftovers"):
            for force in (False, True):
                with self.assertRaises(M.ToolError) as e:
                    t.strata_stop(force=force)
                self.assertIn("this chat runs on", str(e.exception))
        end.assert_not_called()
        self.assertEqual(Fake.unloads, 0)

    # ---- deleting and resetting a model (release review, NS-3)
    def other_config(self, folder, model_name="other-model"):
        cfg = folder / "strata-iq3_s.json"
        cfg.write_text(json.dumps({"exe": "component:strata-engine", "args": [], "port": self.port, "model_name": model_name}), encoding="utf-8")
        return cfg

    def ask(self, s, name, **arguments):
        """One tools/call as the hub sends it -> (it was refused, the summary or the refusal). setup.py is not imported: a stand-in has what a reset reads."""
        setup = SimpleNamespace(SETUP_KEYS=("exe", "args", "port", "model_name", "log"), SETUP_ENV=(), hardware_key=lambda cfg: None,
                                load_settings=dict, save_settings=lambda st: None)
        tables = (M.FALLBACK_MODELS, M.FALLBACK_FAMILIES, M.FALLBACK_CONTEXTS, "test")
        with mock.patch.object(s, "setup_module", return_value=setup), mock.patch.object(s, "tables", return_value=tables):
            r = M.McpServer(s).handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}})["result"]
        body = json.loads(r["content"][0]["text"])
        return r["isError"], body["error"] if r["isError"] else body["summary"]

    def test_every_tool_marked_destructive_has_a_rule_for_the_chat(self):
        marked = [d["name"] for d in M.tool_defs({}, {}, []) if d["annotations"].get("destructiveHint")]
        self.assertEqual(marked, ["strata_remove", "strata_reset_model", "strata_stop"], "a new one needs a decision: what may a chat with no approval step do with it?")

    def test_the_chat_cannot_delete_or_reset_the_model_it_runs_on(self):
        t, s = self.tools()
        for name in ("strata_remove", "strata_reset_model"):
            for model in ("q2_0", "qwen-test"):          # its id, and the name the server gives it
                for yes in (True, "true"):               # some models write a boolean as a string
                    refused, words = self.ask(s, name, model=model, confirm=yes)
                    self.assertTrue(refused, f"{name} {model} {yes!r}: {words}")
                    self.assertIn(f"port {self.port} is the Strata server this chat runs on", words)
                    self.assertIn("`strata launch --stop`", words)
        self.assertTrue(self.config.is_file())
        self.assertTrue(self.log.is_file())

    def test_the_chat_cannot_delete_or_reset_another_model_and_says_how_the_person_does_it(self):
        self.code = self.data                            # as serve/mcp.py starts the tools: --root is the config's folder
        other = self.other_config(self.data)
        t, s = self.tools()
        for name, how in (("strata_remove", "`strata launch`"), ("strata_reset_model", "`strata models reset iq3_s --yes`")):
            refused, words = self.ask(s, name, model="iq3_s", confirm=True)
            self.assertTrue(refused, words)
            self.assertIn("cannot tell whether a person agreed", words)
            self.assertIn(how, words)
            refused, words = self.ask(s, name, model="iq3_s")
            self.assertFalse(refused, "the plan still works")
            self.assertIn(how, words)
            self.assertNotIn("confirm=true", words, "the plan does not send the model to a call that is refused")
        self.assertTrue(other.is_file())
        launch = self.data / "q2_0-128k.json"            # `strata models` does not know a config `strata launch` wrote by its file name
        launch.write_text(other.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertIn("`strata models reset ID --yes`", self.ask(s, "strata_reset_model", model="q2_0-128k", confirm=True)[1])

    def test_an_outside_client_cannot_delete_a_running_model_and_deletes_the_others(self):
        running = self.other_config(self.code, model_name="qwen-test")       # served by a server these tools did not start
        idle = running.with_name("strata-iq2_xs.json")
        idle.write_text(running.read_text(encoding="utf-8").replace("qwen-test", "other-model"), encoding="utf-8")
        t, s = self.tools(hosted=False)
        for name in ("strata_remove", "strata_reset_model"):
            refused, words = self.ask(s, name, model="iq3_s", confirm=True)
            self.assertTrue(refused, words)
            self.assertIn(f"port {self.port}", words)
            self.assertIn("stop it first", words)
        self.assertTrue(running.is_file())
        self.assertIn("confirm=true", self.ask(s, "strata_reset_model", model="iq2_xs")[1], "the plan's words are as before")
        self.assertFalse(self.ask(s, "strata_remove", model="iq2_xs", confirm=True)[0])
        self.assertFalse(idle.exists())
        Fake.loaded = False                              # unloaded by strata_stop: the engine holds no file any more
        self.assertFalse(self.ask(s, "strata_remove", model="iq3_s", confirm=True)[0])
        self.assertFalse(running.exists())

    def test_a_reset_sees_a_launch_config_that_is_still_loading(self):
        cfg = self.code / "q2_0-128k.json"
        cfg.write_text(json.dumps({"exe": "component:strata-engine", "args": [], "port": self.port, "model_name": "still-loading"}), encoding="utf-8")
        t, s = self.tools(hosted=False)
        with mock.patch.object(s, "tracked_server", return_value={"model": "q2_0-128k", "port": self.port}):
            refused, words = self.ask(s, "strata_reset_model", model="q2_0-128k", confirm=True)
        self.assertTrue(refused, words)
        self.assertIn("stop it first", words)
        self.assertTrue(cfg.is_file())

    def test_a_speed_test_from_inside_the_chats_own_turn_reports_the_last_request(self):
        Fake.busy = True                                 # the running request is the chat's own turn
        t, s = self.tools()
        out = t.strata_benchmark()
        self.assertTrue(out["this_chat"])
        self.assertEqual(out["last_request"]["predicted_per_second"], 58.5)
        t2, _ = self.tools(hosted=False)
        with self.assertRaises(M.ToolError) as e:        # started by hand, with no key: what the chat saw before (HTTP 401)
            t2.strata_benchmark(port=self.port)
        self.assertIn("401", str(e.exception))

    def test_no_answer_carries_the_key(self):
        t, s = self.tools()
        self.assertNotIn(KEY, json.dumps(t.strata_logs()) + json.dumps(s.probe(self.port)) + json.dumps(s.describe_config(self.config)))


class EngineOnAnotherComputer(unittest.TestCase):
    """The page as a front-end (`--engine remote`) for an engine on another computer, a pod in a cluster for example (kingdonb fork).
    The tools run beside the page: they must tell of the engine's computer, not of their own, and offer nothing they cannot do there."""

    def setUp(self):
        Fake.busy, Fake.loaded, Fake.unloads = False, True, 0
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.code = Path(tmp.name)
        (self.code / "strata-other.json").write_text(json.dumps({"port": 8080, "api_key": "sk-of-this-computer"}), encoding="utf-8")

    def tools(self, url=None, key=KEY):
        env = {M.ENV_HOST_PORT: "18097", M.ENV_HOST_KEY: "sk-page", M.ENV_HOST_ENGINE_URL: url or self.url, M.ENV_HOST_ENGINE_KEY: key}
        with mock.patch.dict(os.environ, env):
            os.environ.pop(M.ENV_HOST_CONFIG, None)
            s = M.Strata(self.code, ROOT)
        s.health_timeout = 3
        for name in ("hardware", "installed", "recommend"):   # this computer's facts: never looked at
            setattr(s, name, mock.Mock(side_effect=AssertionError(name + "() is about the page's computer")))
        return M.Tools(s), s

    def handle(self, s, method, **params):
        return M.McpServer(s).handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})

    def test_only_looking_is_offered_and_the_other_tools_are_refused_by_name(self):
        t, s = self.tools()
        self.assertEqual([d["name"] for d in self.handle(s, "tools/list")["result"]["tools"]], ["strata_status"])
        for name in ("strata_install", "strata_stop", "strata_remove", "strata_logs"):
            self.assertIn("unknown tool", self.handle(s, "tools/call", name=name, arguments={})["error"]["message"])
        self.assertEqual(Fake.unloads, 0)

    def test_status_tells_of_the_engine(self):
        t, s = self.tools()
        Fake.busy = True
        out = t.call("strata_status", {})
        row, = out["running"]
        self.assertEqual((row["model"], row["context"], row["engine_version"]), ("qwen-test", 131072, "0.1.60"))
        self.assertEqual((row["url"], row["this_chat"], row["busy"]), (self.url, True, True))
        self.assertEqual(row["last_request"]["predicted_per_second"], 58.5)
        self.assertIn("qwen-test", out["summary"])
        self.assertIn("another computer", out["summary"])
        self.assertNotIn("installed", json.dumps(out), "what is installed there is not known, so nothing is said about it")
        self.assertNotIn(KEY, json.dumps(out))

    def test_an_engine_that_does_not_answer_is_said_so(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        t, s = self.tools()
        out = t.strata_status()
        self.assertEqual(out["running"], [])
        self.assertIn(f"does not answer at {self.url}", out["summary"])

    def test_a_broken_answer_is_no_answer(self):
        for raw in (b"this is not HTTP\r\n\r\n", b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{", b"HTTP/1.1 503 Busy\r\nContent-Length: 500\r\n\r\n{"):
            door = socket.create_server(("127.0.0.1", 0))
            self.addCleanup(door.close)

            def answer(door=door, raw=raw):
                with contextlib.suppress(OSError):
                    peer = door.accept()[0]
                    peer.recv(4096)
                    peer.sendall(raw)
                    peer.close()
            threading.Thread(target=answer, daemon=True).start()
            t, s = self.tools(url=f"http://127.0.0.1:{door.getsockname()[1]}")
            out = t.strata_status()
            self.assertEqual(out["running"], [], raw)

    def test_the_engine_is_asked_through_the_proxy_the_chat_goes_through(self):
        class Proxy(Fake):
            def do_GET(self):
                self.path = "/" + self.path.split("/", 3)[3]    # a proxy is asked for the whole address
                super().do_GET()
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        t, s = self.tools(url="http://engine.invalid:8080")
        with mock.patch.dict(os.environ, {"http_proxy": f"http://127.0.0.1:{proxy.server_address[1]}", "no_proxy": ""}):
            row, = t.strata_status()["running"]
        self.assertEqual((row["model"], row["engine_version"]), ("qwen-test", "0.1.60"))

    def test_a_refused_key_is_the_pages_and_no_other_key_is_tried(self):
        for key in ("sk-wrong", ""):
            t, s = self.tools(key=key)
            asked = []
            real = M.http_json
            with mock.patch.object(M, "http_json", side_effect=lambda url, **kw: asked.append(kw.get("api_key")) or real(url, **kw)):
                row, = t.strata_status()["running"]
            self.assertIn("STRATA_ENGINE_API_KEY", row["note"])
            self.assertEqual(row["model"], "qwen-test", "/health needs no key")
            self.assertEqual({k for k in asked if k}, {key} - {""}, "a key of this computer's configs, or the page's own, is not for the engine")

    def test_the_instructions_do_not_send_the_model_to_tools_that_are_not_there(self):
        words = self.handle(self.tools()[1], "initialize")["result"]["instructions"]
        self.assertIn("another computer", words)
        for name in ("strata_install", "strata_start", "strata_stop", "127.0.0.1:8080"):
            self.assertNotIn(name, words)

    def test_the_page_passes_the_engines_address_on_only_when_it_is_another_computer(self):
        from serve.mcp import builtin_strata_server
        env = builtin_strata_server(port=8097, api_key="sk-page", engine_url="http://engine.example:8080", engine_key=" sk-e\n")["env"]
        self.assertEqual(env, {M.ENV_HOST_PORT: "8097", M.ENV_HOST_KEY: "sk-page", M.ENV_HOST_ENGINE_URL: "http://engine.example:8080",
                               M.ENV_HOST_ENGINE_KEY: "sk-e"})
        for here in ("http://127.0.0.1:8080", "http://localhost:8080", "http://[::1]:8080", "http://0.0.0.0:8080", None):
            env = builtin_strata_server(port=8097, engine_url=here, engine_key="sk-e")["env"]
            self.assertEqual(env, {M.ENV_HOST_PORT: "8097"}, f"{here}: the engine is on this computer, all tools are true")


if __name__ == "__main__":
    unittest.main()


class LaunchConfigsInTheModelTable(unittest.TestCase):
    """The model table's "installed" for configs `strata launch` writes (kingdonb fork, seen on chudmax 2026-11-22: every
    model it set up was listed as not installed, Inkling-2-Mini SQ-10 while it was serving). Its configs are named after the
    size and context (sq-10-32k.json), not after the table's tag (inkling-2-mini-sq-10); the size is found through the
    config's <name>.choices.json, or its model_name."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "launch"
        self.models = Path(tmp.name) / "models"
        self.root.mkdir()
        self.models.mkdir()
        env = mock.patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        for k in (M.ENV_HOST_PORT, M.ENV_HOST_CONFIG, M.ENV_HOST_KEY):
            os.environ.pop(k, None)

    def config(self, name, model_name, exe, files=(), choices=None, mtime=None):
        """A config as `strata launch` writes it (the engine as a package, the model's .strata files), and its choices file."""
        args = []
        for flag, fname in files:
            f = self.models / fname
            f.write_bytes(b"\0" * 64)
            args += [flag, str(f)]
        cfg = self.root / f"{name}.json"
        cfg.write_text(json.dumps({"exe": exe, "args": args + ["--max-context", "32768"], "model_name": model_name, "port": 8080}),
                       encoding="utf-8")
        if choices:
            (self.root / f"{name}.choices.json").write_text(json.dumps({"family": choices[0], "model": choices[1]}), encoding="utf-8")
        if mtime is not None:
            os.utime(cfg, (mtime, mtime))
        return cfg

    def strata(self):
        return M.Strata(self.root, ROOT)

    def chudmax_folder(self):
        """The launch folder of chudmax on 2026-11-22, cut down: Inkling SQ-10 (with choices), SQ-15 twice (no choices, the older
        launcher), Hy4-Flash SQ-64, Flash-Next Q2_0, and a config setup.py named after the tag."""
        ink = "component:strata-inkling"
        self.config("sq-10-32k", "inkling-2-mini-sq-10", ink,
                    [("--native", "Inkling-2-Mini-SQ-10.strata"), ("--vision", "Inkling-2-Mini-Vision.strata")],
                    choices=("inkling-2-mini", "SQ-10"))
        self.config("sq-15-32k", "inkling-2-mini-sq-15", ink, [("--native", "Inkling-2-Mini-SQ-15.strata")], mtime=1_000_000)
        self.config("sq-15-32k-2", "inkling-2-mini-sq-15", ink, [("--native", "Inkling-2-Mini-SQ-15.strata")], mtime=2_000_000)
        self.config("sq-64-128k", "hy4-flash-sq-64", "component:strata-hy4",
                    [("--native", "Hy4-Flash-SQ-64.strata"), ("--engram", "Hy4-Flash-Engram-Q8.strata")], choices=("hy4-flash", "SQ-64"))
        self.config("q2_0-256k", "qwen3.8-flash-next-q2_0", "component:strata-engine", choices=("qwen", "Q2_0"))
        self.config("strata-iq3_s", "qwen3.8-flash-next-iq3_s", "component:strata-engine")

    def test_each_size_strata_launch_set_up_is_installed_and_points_at_its_config(self):
        self.chudmax_folder()
        s = self.strata()
        have = s.installed_index()
        row = s.installed_row
        self.assertEqual(row(have, "inkling-2-mini", "SQ-10", "inkling-2-mini-sq-10"), {"installed": True, "id": "sq-10-32k"},
                         "the serving Inkling size, found through its choices file")
        self.assertEqual(row(have, "hy4-flash", "SQ-64", "hy4-flash-sq-64"), {"installed": True, "id": "sq-64-128k"})
        self.assertEqual(row(have, "qwen", "Q2_0", "q2_0"), {"installed": True, "id": "q2_0-256k"},
                         "a Flash-Next size: its model_name is not the tag, its choices file names it")

    def test_a_config_without_choices_is_found_by_its_model_name_and_the_newest_wins(self):
        self.chudmax_folder()
        s = self.strata()
        self.assertEqual(s.installed_row(s.installed_index(), "inkling-2-mini", "SQ-15", "inkling-2-mini-sq-15"),
                         {"installed": True, "id": "sq-15-32k-2"})

    def test_a_config_named_after_the_tag_is_still_found_and_an_absent_size_is_not(self):
        self.chudmax_folder()
        s = self.strata()
        have = s.installed_index()
        self.assertEqual(s.installed_row(have, "qwen", "IQ3_S", "iq3_s"), {"installed": True, "id": "iq3_s"})
        self.assertEqual(s.installed_row(have, "inkling-2-mini", "SQ-20", "inkling-2-mini-sq-20"),
                         {"installed": False, "id": "inkling-2-mini-sq-20"})
        self.assertEqual(s.installed_row(have, "hy4-flash", "SQ-96", "hy4-flash-sq-96"), {"installed": False, "id": "hy4-flash-sq-96"})
        self.assertIn("sq-10-32k", have, "`tag in index` still answers by config name (the Mac's Qwen3.6 rows)")

    def test_side_files_are_not_configs(self):
        self.chudmax_folder()
        names = sorted(M.config_tag(c) for c in self.strata().configs())
        self.assertEqual(names, ["iq3_s", "q2_0-256k", "sq-10-32k", "sq-15-32k", "sq-15-32k-2", "sq-64-128k"])

    def test_the_serving_inkling_config_is_ready_with_every_file(self):
        # the "not fully downloaded" report: Terminal 0.1.51's tools did not know the Inkling package; these do
        self.chudmax_folder()
        s = self.strata()
        cfg = self.root / "sq-10-32k.json"
        with mock.patch.object(M.Strata, "engine_here", staticmethod(lambda ref, cfg: ref == "component:strata-inkling")):
            d = s.describe_config(cfg)
        self.assertTrue(d["ready"])
        self.assertEqual(d["missing_files"], [])
        (self.models / "Inkling-2-Mini-Vision.strata").unlink()
        with mock.patch.object(M.Strata, "engine_here", staticmethod(lambda ref, cfg: True)):
            d = s.describe_config(cfg)
        self.assertFalse(d["ready"])
        self.assertEqual([Path(p).name for p in d["missing_files"]], ["Inkling-2-Mini-Vision.strata"])
        with mock.patch.object(M.Strata, "engine_here", staticmethod(lambda ref, cfg: False)):
            d = self.strata().describe_config(cfg)
        self.assertIn("component:strata-inkling", d["missing_files"], "an engine package that is not installed is reported")
