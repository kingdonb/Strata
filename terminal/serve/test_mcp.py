"""serve/test_mcp.py - tools from MCP servers (serve/mcp.py) and the web app's tool loop, against the mock engine and
the fake MCP server in serve/mcp_fake_server.py (no GPU, no pack, no MCP SDK).

    python -m unittest serve.test_mcp -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mcp, mcp_fake_server as fake  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpCancelled, McpHub, builtin_strata_server, hub_from_config  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "serve" / "mcp_fake_server.py")
CTX = 8192


def stdio(*args, **extra):
    return {"command": sys.executable, "args": [FAKE, *args], **extra}


def call_script(name, **params):
    """The model's text for one tool call, as Qwen's template asks for it."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"</think>\n\nLet me check.\n\n<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class ScriptedEngine(MockEngine):
    """A mock engine with one script per call (the last one repeats): a tool call first, then the answer."""

    def __init__(self, tok, scripts, max_context=CTX, delay_s=0.0):
        super().__init__(tok, list(scripts), max_context=max_context, delay_s=delay_s)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def prompt_text(self, i):
        return bytes(t for t in self.prompts[i] if t < 256).decode("utf-8", "replace")


# ------------------------------------------------------------------------------------------------ the client
class Client(unittest.TestCase):
    """The stdio client against the fake server: start, pagination, calls, errors, crashes, timeouts, the cap."""

    @classmethod
    def setUpClass(cls):
        cls.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        cls.log.close()
        os.environ["FAKE_MCP_LOG"] = cls.log.name
        cls.hub = McpHub({"fake": stdio(), "paged": stdio("--page", "4"), "broken": stdio("--crash-at-start"),
                          "missing": {"command": "strata-no-such-program"}},
                         {"timeout_s": 1.5, "max_result_chars": 1000})
        cls.hub.start(wait=True)

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(cls.log.name)

    def test_initialize_and_list_every_page(self):
        s = self.hub.servers["fake"]
        self.assertEqual(s.status, "ready")
        self.assertEqual(s.info["name"], "fake")
        self.assertEqual(s.info["protocol"], "2025-06-18")
        want = [t["name"] for t in fake.TOOLS]
        self.assertEqual([t["name"] for t in s.tools], want)         # 3 pages of 2
        self.assertEqual([t["name"] for t in self.hub.servers["paged"].tools], want)   # 2 pages of 4

    def test_namespaced_openai_tools(self):
        tools = self.hub.openai_tools()
        names = [t["function"]["name"] for t in tools]
        self.assertIn("fake__echo", names)
        self.assertIn("paged__echo", names)
        echo = next(t for t in tools if t["function"]["name"] == "fake__echo")
        self.assertEqual(echo["type"], "function")
        self.assertEqual(echo["function"]["parameters"]["properties"]["text"]["type"], "string")

    def test_a_server_that_fails_is_left_out(self):
        for name, why in (("broken", "missing configuration"), ("missing", "could not start")):
            with self.subTest(name=name):
                s = self.hub.servers[name]
                self.assertEqual(s.status, "failed")
                self.assertIn(why, s.error)
                self.assertFalse([t for t in self.hub.template_tools() if t["name"].startswith(name + "__")])
        st = {s["name"]: s for s in self.hub.status()["servers"]}
        self.assertEqual(st["broken"]["status"], "failed")
        self.assertEqual(st["fake"]["status"], "ready")

    def test_call(self):
        self.hub.routes()
        r = self.hub.call("fake__echo", {"text": "hello wörld"})
        self.assertEqual((r["ok"], r["text"], r["server"], r["tool"]), (True, "hello wörld", "fake", "echo"))
        self.assertEqual(self.hub.call("fake__add", {"a": 2, "b": 40})["text"], "42")

    def test_errors_become_text(self):
        self.hub.routes()
        r = self.hub.call("fake__fail", {})                         # the tool's own error (isError)
        self.assertFalse(r["ok"])
        self.assertEqual(r["text"], "error: it failed on purpose")
        r = self.hub.call("nobody__nothing", {})                    # not a tool at all
        self.assertTrue(r["text"].startswith("error: there is no tool"))
        # a JSON-RPC error from the server
        s = self.hub.servers["fake"]
        with self.assertRaises(Exception) as ctx:
            s.call("no-such-tool", {}, 5)
        self.assertIn("unknown tool", str(ctx.exception))

    def test_timeout(self):
        self.hub.routes()
        t0 = time.monotonic()
        r = self.hub.call("fake__sleep", {"seconds": 5})
        self.assertLess(time.monotonic() - t0, 4)
        self.assertFalse(r["ok"])
        self.assertIn("timed out after 1.5 s", r["text"])
        self.assertEqual(self.hub.call("fake__echo", {"text": "still here"})["text"], "still here")

    def test_truncation(self):
        self.hub.routes()
        r = self.hub.call("fake__big", {"n": 50000})
        self.assertTrue(r["ok"])
        self.assertTrue(r["truncated"])
        self.assertEqual(r["chars"], 50000)
        self.assertTrue(r["text"].startswith("y" * 1000 + "\n\n[... truncated"))
        self.assertIn("50,000 characters", r["text"])
        self.assertLess(len(r["text"]), 1200)

    def test_crash_mid_call_then_restart(self):
        hub = McpHub({"solo": stdio()}, {"timeout_s": 5})
        hub.start(wait=True)
        try:
            hub.routes()
            r = hub.call("solo__die", {})
            self.assertFalse(r["ok"])
            self.assertIn("the server stopped", r["text"])
            self.assertIn("dying on purpose", r["text"])
            self.assertEqual(hub.servers["solo"].status, "stopped")
            self.assertIn("solo__echo", hub.routes())                # its tools stay: the next call restarts it
            self.assertEqual(hub.call("solo__echo", {"text": "back"})["text"], "back")
            self.assertEqual(hub.servers["solo"].status, "ready")
        finally:
            hub.close()

    def test_cancel(self):
        self.hub.routes()
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        t0 = time.monotonic()
        with self.assertRaises(McpCancelled):
            self.hub.call("fake__sleep", {"seconds": 1.2}, cancel)
        self.assertLess(time.monotonic() - t0, 1.0)
        time.sleep(0.3)
        seen = [json.loads(line) for line in Path(self.log.name).read_text().splitlines()]
        self.assertTrue(any("cancelled" in e for e in seen), seen)   # notifications/cancelled reached the server


class HttpClient(unittest.TestCase):
    """Streamable HTTP: JSON answers, an event-stream answer, the session id."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = fake.http_server(0)
        url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/mcp"
        cls.hub = McpHub({"web": {"url": url}, "down": {"url": "http://127.0.0.1:9/mcp"}}, {"timeout_s": 1.5})
        cls.hub.start(wait=True)

    @classmethod
    def tearDownClass(cls):
        cls.hub.close()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_list_and_call(self):
        s = self.hub.servers["web"]
        self.assertEqual(s.status, "ready", s.error)
        self.assertEqual(len(s.tools), len(fake.TOOLS))             # pages, with the session id on each request
        self.assertEqual(s.transport.session, "s-1")
        self.hub.routes()
        self.assertEqual(self.hub.call("web__echo", {"text": "over http"})["text"], "over http")   # event stream
        self.assertEqual(self.hub.call("web__fail", {})["text"], "error: it failed on purpose")

    def test_timeout_and_unreachable(self):
        self.hub.routes()
        r = self.hub.call("web__sleep", {"seconds": 4})
        self.assertIn("timed out", r["text"])
        self.assertEqual(self.hub.servers["down"].status, "failed")
        self.assertIn("could not reach", self.hub.servers["down"].error)


class HttpLateServer(unittest.TestCase):
    """An address that does not answer when Strata starts, or for a moment later, is not lost until Strata is started
    again: it is tried in the background when somebody asks for the tools, at most every RETRY_S seconds."""

    def setUp(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        out = contextlib.redirect_stdout(io.StringIO())
        self.said = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.hub = McpHub({"late": {"url": f"http://127.0.0.1:{self.port}/mcp"},
                           "broken": {"command": "strata-no-such-program"}}, {"timeout_s": 5.0, "start_timeout_s": 5.0})
        self.late, self.broken = self.hub.servers["late"], self.hub.servers["broken"]
        self.addCleanup(self.hub.close)

    def serve(self):
        httpd = fake.http_server(self.port)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd

    def pause_over(self):
        for server in (self.late, self.broken):
            server.last_start = time.monotonic() - mcp.RETRY_S - 1

    def settled(self):
        until = time.monotonic() + 10
        while self.late.status == "starting" and time.monotonic() < until:
            time.sleep(0.02)
        return self.late.status

    def test_a_server_that_comes_up_later_is_found(self):
        self.hub.start(wait=True)
        self.assertEqual((self.late.status, self.broken.status), ("failed", "failed"))
        self.serve()
        self.assertEqual({s["name"]: s["status"] for s in self.hub.status()["servers"]}["late"], "failed")   # not at once
        self.pause_over()
        tried = self.broken.last_start
        listed = {s["name"]: s["status"] for s in self.hub.status()["servers"]}
        self.assertEqual(listed, {"late": "starting", "broken": "failed"})      # the page asks again after "starting"
        self.assertEqual(self.settled(), "ready", self.late.error)
        self.assertIn("late__echo", [t["name"] for t in self.hub.template_tools()])
        self.assertEqual(self.hub.call("late__echo", {"text": "hello"})["text"], "hello")
        self.assertEqual(self.broken.last_start, tried)                         # a program fails the same way each time

    def test_a_chat_that_asks_for_tools_does_not_wait_for_it(self):
        self.hub.start(wait=True)
        self.pause_over()
        with mock.patch.object(self.late, "_start", side_effect=lambda: time.sleep(1.5)):
            t0 = time.monotonic()
            self.assertEqual(self.hub.template_tools(), [])
            self.assertLess(time.monotonic() - t0, 1.0)

    def test_one_try_however_many_ask(self):
        self.hub.start(wait=True)
        self.pause_over()
        go = threading.Event()
        with mock.patch.object(self.late, "_start", side_effect=lambda: go.wait(5)):
            for _ in range(5):
                self.hub.routes()
            tries = [t for t in threading.enumerate() if t.name == "mcp-late"]
            go.set()
            for t in tries:
                t.join(5)
            self.assertEqual(self.late._start.call_count, 1)

    def test_a_ready_server_is_left_alone(self):
        self.serve()
        self.hub.start(wait=True)
        session = self.late.transport
        self.pause_over()
        self.hub.routes()
        self.late.start_again()                                                 # a call started it while this waited
        self.assertIs(self.late.transport, session)

    def test_a_server_that_hangs(self):
        """Each try ends at start_timeout_s.  The reason is there to read before the next one, and Strata stops at once."""
        self.hub.settings["start_timeout_s"] = self.late.settings["start_timeout_s"] = 0.5
        with socket.create_server(("127.0.0.1", self.port)), mock.patch.object(mcp, "RETRY_S", 0.4):
            self.hub.start(wait=True)
            self.assertEqual({s["name"]: (s["status"], s["error"]) for s in self.hub.status()["servers"]}["late"],
                             ("failed", "initialize timed out after 0.5 s"))
            time.sleep(0.5)
            self.late.settings["start_timeout_s"] = 20
            self.hub.routes()
            self.assertEqual(self.late.status, "starting")
            time.sleep(0.1)
            t0 = time.monotonic()
            self.hub.close()
            self.assertLess(time.monotonic() - t0, 2)

    def test_the_end_of_an_old_call_does_not_hide_a_failure(self):
        self.serve()
        self.hub.start(wait=True)
        self.hub.routes()
        old = self.late.transport

        def cut_off(*_):                                                        # meanwhile another call started it anew: in vain
            self.late.transport, self.late.status, self.late.error = mcp.HttpTransport("late", self.late.cfg), "failed", "HTTP 503"
            old.broken = mcp.McpError("cut off")
            raise old.broken
        with mock.patch.object(old, "request", side_effect=cut_off):
            self.assertFalse(self.hub.call("late__echo", {"text": "x"})["ok"])
        self.assertEqual((self.late.status, self.late.error), ("failed", "HTTP 503"))

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_open_page_asks_again(self):
        """Without any tool the page's questions do not ask for tools, so the page itself has to look again."""
        app = (Path(mcp.__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
        load = app[app.index("async function loadMcp()"):app.index("const MCP_STATE")]
        page = """let mcpInfo = {}, mcpRetry = null, mcpVersion = 0, authBlocked = false, apiKey = "", waits = [];
            const renderMcp = () => {}, clearTimeout = () => {}, setTimeout = (f, ms) => waits.push(ms);
            let servers; const metadata = async () => ({ok: true, json: async () => ({servers, tools: 0})});
            """ + load + """
            (async () => { const out = [];
              for (const [status, transport] of [["starting", "http"], ["starting", "stdio"], ["failed", "http"], ["failed", "stdio"], ["ready", "http"]]) {
                servers = [{name: "a", status, transport}]; waits = []; await loadMcp(); out.push(waits); }
              console.log(JSON.stringify(out)); })();"""
        r = subprocess.run([shutil.which("node"), "-e", page], capture_output=True, text=True, timeout=30)
        self.assertEqual(json.loads(r.stdout or "null"), [[3000], [3000], [30000], [], []], r.stderr)

    def test_a_server_that_was_away_during_a_call_comes_back(self):
        httpd = self.serve()
        self.hub.start(wait=True)
        self.assertEqual(self.late.status, "ready", self.late.error)
        httpd.shutdown()
        httpd.server_close()
        self.late.transport.close()
        self.late.transport = None
        self.assertFalse(self.hub.call("late__echo", {"text": "x"})["ok"])
        self.assertEqual(self.late.status, "failed")
        self.serve()
        self.pause_over()
        self.hub.routes()
        self.assertEqual(self.settled(), "ready", self.late.error)
        self.assertEqual(self.hub.call("late__echo", {"text": "back"})["text"], "back")

    def test_an_answer_cut_off_is_a_failure_and_tried_again(self):
        for answer in (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{", b"what?\r\n\r\n",
                       b"HTTP/1.1 503 Wait\r\nContent-Length: 100\r\n\r\n{"):
            with self.subTest(answer=answer):
                with socket.create_server(("127.0.0.1", self.port)) as listener:
                    def reply():
                        c, _ = listener.accept()
                        with c:
                            c.recv(65536)
                            c.sendall(answer)
                    threading.Thread(target=reply, daemon=True).start()
                    self.late.start()
                self.assertEqual(self.late.status, "failed", answer)
        self.serve()
        self.pause_over()
        self.hub.routes()
        self.assertEqual(self.settled(), "ready", self.late.error)

    def test_the_same_failure_is_said_once(self):
        self.hub.start(wait=True)
        for _ in range(3):
            self.pause_over()
            self.hub.routes()
            self.assertEqual(self.settled(), "failed")
            self.hub.routes()
            self.assertEqual(self.late.status, "failed")                        # a pause after each try
        self.assertEqual(self.said.getvalue().count("MCP server 'late' did not start"), 1, self.said.getvalue())


def dns_server(known, answer=None):
    """A DNS server on loopback -> (its "address:port", the names it was asked).  `known`: {name: IPv4 address}, read at
    each question; `answer(question packet)` -> the packets to send instead."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    asked = []

    def reply(q):
        labels, i = [], 12
        while q[i]:
            labels.append(q[i + 1:i + 1 + q[i]].decode())
            i += q[i] + 1
        asked.append(".".join(labels))
        address = known.get(asked[-1])
        if address is None:                                                      # NXDOMAIN
            return [q[:2] + b"\x81\x83" + q[4:6] + b"\0\0" * 3 + q[12:]]
        alias = b"\xc0\x0c\0\x05\0\x01\0\0\0\x05\0\x04\x01a\xc0\x0c"        # a CNAME first: a.<the name>
        there = b"\x01a\xc0\x0c\0\x01\0\x01\0\0\0\x05\0\x04" + socket.inet_aton(address)
        return [q[:2] + b"\x81\x80" + q[4:6] + b"\0\x02" + b"\0\0" * 2 + q[12:] + alias + there]

    def run():
        while True:
            try:
                q, who = s.recvfrom(512)
            except OSError:
                return
            for packet in (answer or reply)(q):
                s.sendto(packet, who)
    threading.Thread(target=run, daemon=True).start()
    return f"127.0.0.1:{s.getsockname()[1]}", asked, s


class HttpNameFromAnotherDns(unittest.TestCase):
    """"dns" in an entry: the host name of its "url" is looked up there, for each connection.  A program on a Kubernetes
    node reaches the cluster's services, but only the cluster's own DNS knows their names."""
    NAME = "tickets.tools.svc.cluster.local"

    def dns(self, known=None, answer=None):
        address, asked, s = dns_server(known if known is not None else {}, answer)
        self.addCleanup(s.close)
        return address, asked

    def hub(self, dns, scheme="http"):
        httpd = fake.http_server(0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.hosts = hosts = []
        plain = httpd.RequestHandlerClass

        class Noting(plain):
            def do_POST(self):
                hosts.append(self.headers["Host"])
                plain.do_POST(self)
        httpd.RequestHandlerClass = Noting
        self.port = httpd.server_address[1]
        hub = McpHub({"web": {"url": f"{scheme}://{self.NAME}:{self.port}/mcp", "dns": dns}},
                     {"timeout_s": 5.0, "start_timeout_s": 5.0})
        self.addCleanup(hub.close)
        with contextlib.redirect_stdout(io.StringIO()):
            hub.start(wait=True)
        return hub, hub.servers["web"]

    def test_the_name_is_looked_up_for_each_connection(self):
        dns, asked = self.dns({self.NAME: "127.0.0.1"})
        with mock.patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"}):
            hub, server = self.hub(dns)                                          # a proxy would not know the name either
            self.assertEqual(server.status, "ready", server.error)
            before = len(asked)
            hub.routes()
            self.assertEqual(hub.call("web__echo", {"text": "found"})["text"], "found")
        self.assertGreater(len(asked), before)                                   # a service made anew has a new address
        self.assertEqual(set(asked), {self.NAME})
        self.assertEqual(set(self.hosts), {f"{self.NAME}:{self.port}"})          # the server still sees the name

    def test_a_name_that_is_not_there_yet(self):
        known = {}
        dns, _ = self.dns(known)
        hub, server = self.hub(dns)
        self.assertEqual(server.status, "failed")
        self.assertIn(f"the DNS server {dns} does not know {self.NAME}", server.error)
        known[self.NAME] = "127.0.0.1"
        server.last_start = time.monotonic() - mcp.RETRY_S - 1
        with contextlib.redirect_stdout(io.StringIO()):
            hub.routes()
            until = time.monotonic() + 10
            while server.status == "starting" and time.monotonic() < until:
                time.sleep(0.02)
        self.assertEqual(server.status, "ready", server.error)

    def test_tls_still_asks_for_the_name(self):
        dns, _ = self.dns({self.NAME: "127.0.0.1"})
        with socket.create_server(("127.0.0.1", 0)) as listener:
            hello = []

            def take():
                c, _ = listener.accept()
                with c:
                    hello.append(c.recv(4096))
            t = threading.Thread(target=take, daemon=True)
            t.start()
            with self.assertRaises(OSError):
                mcp.opener(dns)(f"https://{self.NAME}:{listener.getsockname()[1]}/", timeout=5)
            t.join(5)
        self.assertIn(self.NAME.encode(), hello[0])

    def test_answers_that_cannot_be_used(self):
        for what, packets in (("nothing", lambda q: []), ("another question's", lambda q: [b"xx" + q[2:]]),
                              ("cut off", lambda q: [q[:2] + b"\x81\x80\0\x01\0\x01\0\0\0\0" + q[12:] + b"\xc0"]),
                              ("a name without end", lambda q: [q[:2] + b"\x81\x80\0\x01\0\x01\0\0\0\0\x3f"]),
                              ("has no IPv4 address", lambda q: [q[:2] + b"\x81\x80" + q[4:6] + b"\0\0" * 3 + q[12:]]),
                              ("does not know", lambda q: [q[:2] + b"\x81\x83" + q[4:6] + b"\0\0" * 3 + q[12:]]),
                              ("(code 2)", lambda q: [q[:2] + b"\x81\x82" + q[4:6] + b"\0\0" * 3 + q[12:]])):
            with self.subTest(what):
                dns, _ = self.dns(answer=packets)
                t0 = time.monotonic()
                with self.assertRaises(OSError) as e:
                    mcp.lookup(self.NAME, dns, timeout=0.3)
                self.assertIn(dns, str(e.exception))
                if what[0] in "hd(":                                             # what the person reads
                    self.assertIn(what, str(e.exception))
                self.assertLess(time.monotonic() - t0, 3)

    def test_an_address_is_not_looked_up(self):
        dns, asked = self.dns()
        for name, address in (("10.43.12.7", "10.43.12.7"), ("::1", "::1")):
            self.assertEqual(mcp.lookup(name, dns), address)
        self.assertEqual(asked, [])

    def test_the_certificate_is_checked(self):
        made = []

        def connect(connection):
            made.append(connection)
            raise OSError("far enough")
        with mock.patch.object(mcp.http.client.HTTPSConnection, "connect", connect), self.assertRaises(OSError):
            mcp.opener("127.0.0.1")(f"https://{self.NAME}/", timeout=5)
        self.assertEqual((made[0]._context.verify_mode, made[0]._context.check_hostname), (ssl.CERT_REQUIRED, True))

    def test_a_lost_question_is_asked_again(self):
        seen = []

        def answer(q):
            seen.append(q)
            return [] if len(seen) == 1 else [b"xx" + q[2:], q[:2] + b"\x81\x80" + q[4:6] + b"\0\x01\0\0\0\0" + q[12:]
                                              + b"\xc0\x0c\0\x01\0\x01\0\0\0\x05\0\x04\x0a\x2b\x01\x02"]
        dns, _ = self.dns(answer=answer)
        self.assertEqual(mcp.lookup(self.NAME, dns, timeout=0.3), "10.43.1.2")

    def test_a_wrong_entry_stops_the_start(self):
        for dns in ("coredns", "10.43.0.10:x", "10.43.0.10:0", 53, ["10.43.0.10"], ""):
            with self.subTest(dns=dns), self.assertRaisesRegex(SystemExit, '"dns"'):
                hub_from_config({"mcp_servers": {"a": {"url": "http://a.b/mcp", "dns": dns}}})
        for dns in ("10.43.0.10", "10.43.0.10:5353"):
            self.assertIsNotNone(hub_from_config({"mcp_servers": {"a": {"url": "http://a.b/mcp", "dns": dns}}}))


class HttpSessionRestart(unittest.TestCase):
    """#6014: an HTTP server restarted under a running engine (UE5's editor) forgets the session.  The next call starts
    a new session (initialize + initialized) and runs once, whether the server says so with a 404 or with a JSON-RPC
    "-32600 Unknown session id ...; client should reinitialize" in a 400 or a 200.  Nothing runs twice."""

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        self.old_log = os.environ.get("FAKE_MCP_LOG")
        os.environ["FAKE_MCP_LOG"] = self.log.name

    def tearDown(self):
        if self.old_log is None:
            os.environ.pop("FAKE_MCP_LOG", None)
        else:
            os.environ["FAKE_MCP_LOG"] = self.old_log
        os.unlink(self.log.name)

    def events(self):
        return [json.loads(line) for line in Path(self.log.name).read_text().splitlines()]

    def hub_for(self, mode, timeout_s=5.0):
        httpd = fake.http_server(0, unknown_session=mode)
        hub = McpHub({"web": {"url": f"http://127.0.0.1:{httpd.server_address[1]}/mcp"}}, {"timeout_s": timeout_s})
        hub.start(wait=True)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(hub.close)
        hub.routes()
        return httpd, hub

    def test_a_restarted_server_gets_a_new_session_and_the_call_runs_once(self):
        for mode in ("404", "jsonrpc-400", "jsonrpc-200"):
            with self.subTest(mode=mode):
                httpd, hub = self.hub_for(mode)
                self.assertEqual(hub.call("web__echo", {"text": "before"})["text"], "before")
                first = hub.servers["web"].transport.session
                httpd.restart()
                open(self.log.name, "w").close()
                r = hub.call("web__echo", {"text": "after"})
                self.assertTrue(r["ok"], r["text"])
                self.assertEqual(r["text"], "after")
                self.assertNotEqual(hub.servers["web"].transport.session, first)
                self.assertEqual(hub.servers["web"].status, "ready")
                seen = self.events()
                self.assertEqual(sum(1 for e in seen if e.get("call") == "echo"), 1, seen)
                self.assertEqual(sum(1 for e in seen if "initialize" in e), 1, seen)

    def test_two_callers_at_once_start_one_session(self):
        httpd, hub = self.hub_for("jsonrpc-200")
        httpd.restart()
        open(self.log.name, "w").close()
        out = {}
        threads = [threading.Thread(target=lambda k=k: out.__setitem__(k, hub.call("web__echo", {"text": k})))
                   for k in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        self.assertEqual({k: v["text"] for k, v in out.items()}, {"a": "a", "b": "b"})
        seen = self.events()
        self.assertEqual(sum(1 for e in seen if "initialize" in e), 1, seen)
        self.assertEqual(sum(1 for e in seen if e.get("call") == "echo"), 2, seen)

    def test_a_server_that_keeps_forgetting_is_not_retried_for_ever(self):
        httpd, hub = self.hub_for("jsonrpc-200")
        httpd.restart()
        httpd.forget_sessions = True
        open(self.log.name, "w").close()
        r = hub.call("web__echo", {"text": "x"})
        self.assertFalse(r["ok"])
        seen = self.events()
        self.assertEqual(sum(1 for e in seen if e.get("call") == "echo"), 0, seen)
        self.assertLessEqual(sum(1 for e in seen if "initialize" in e), 1, seen)

    def test_other_errors_do_not_start_a_new_session_or_run_again(self):
        httpd, hub = self.hub_for("jsonrpc-200", timeout_s=1.0)
        first = hub.servers["web"].transport.session
        open(self.log.name, "w").close()
        self.assertEqual(hub.call("web__fail", {})["text"], "error: it failed on purpose")
        self.assertIn("timed out", hub.call("web__sleep", {"seconds": 2})["text"])     # an answer lost after the work
        time.sleep(1.2)                                                                # let the slow call finish
        seen = self.events()
        self.assertEqual([e.get("call") for e in seen if "call" in e], ["fail", "sleep"], seen)
        self.assertFalse(any("initialize" in e for e in seen), seen)
        self.assertEqual(hub.servers["web"].transport.session, first)


class Config(unittest.TestCase):
    def test_both_spellings_and_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "claude_desktop_config.json")
            Path(path).write_text(json.dumps({"mcpServers": {"b": {"url": "http://x/mcp"}, "a": stdio()}}),
                                  encoding="utf-8")
            hub = hub_from_config({"mcp_servers": {"a": {"command": "old"}},
                                   "mcpServers": {"c": stdio(), "off": {"command": "x", "disabled": True}},
                                   "mcp": {"timeout_s": 5, "max_result_chars": 100, "max_rounds": 3}}, path)
            self.assertEqual(sorted(hub.servers), ["a", "b", "c"])
            self.assertEqual(hub.servers["a"].cfg["command"], sys.executable)   # the file wins a name clash
            self.assertEqual(hub.servers["b"].kind, "http")
            self.assertEqual((hub.settings["timeout_s"], hub.settings["max_result_chars"], hub.settings["max_rounds"]),
                             (5.0, 100, 3))
        self.assertIsNone(hub_from_config({}))
        self.assertEqual(McpHub({}).settings["max_result_chars"], 20000)

    def test_bad_entries_stop_the_start(self):
        for cfg in ({"mcp_servers": {"x": {}}}, {"mcp_servers": {"x": {"command": "a", "args": "b"}}},
                    {"mcp_servers": ["x"]}, {"mcpServers": {"x": {"url": "http://a", "type": "sse"}}},
                    {"mcp_servers": {"x": {"command": "a"}}, "mcp": {"timeout_s": 0}},
                    {"mcp_servers": {"x": {"command": "a"}}, "mcp": {"max_rounds": 1.5}},
                    {"mcp": {"builtin_strata": "off"}}):
            with self.subTest(cfg=cfg), self.assertRaises(SystemExit):
                hub_from_config(cfg)
        with self.assertRaises(SystemExit):
            hub_from_config({}, os.path.join(tempfile.gettempdir(), "strata-no-such-mcp.json"))

    def test_builtin_strata_default(self):
        """The engine's own chat gets tools/strata_mcp.py with nothing configured; the person's own "strata" key
        (even a disabled one) or mcp.builtin_strata: false suppresses it; no file beside serve/ means no entry."""
        default_in_tree = builtin_strata_server()
        self.assertIsNotNone(default_in_tree,
                             "parameterless: derived from the serve process's own layout (this checkout is a Strata folder)")
        self.assertEqual(Path(default_in_tree["args"][0]).parts[-2:], ("tools", "strata_mcp.py"))
        self.assertEqual(default_in_tree["args"][2], str(Path(__file__).resolve().parent.parent))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tools").mkdir()
            (Path(d) / "tools" / "strata_mcp.py").write_text("# the real server\n", encoding="utf-8")
            default = builtin_strata_server(d)
            self.assertIsNotNone(default)
            self.assertEqual(default["args"], [str(Path(d) / "tools" / "strata_mcp.py"), "--root", d])
            self.assertEqual(default["command"], sys.executable)
            self.assertNotIn("env", default)                 # nothing about a serving process was given
            with tempfile.TemporaryDirectory() as data:      # the serving process names itself: its config, port and key
                config = Path(data) / "strata-q2_0.json"
                config.write_text("{}", encoding="utf-8")
                hosted = builtin_strata_server(d, config=str(config), port=8095, api_key="sk-x")
                self.assertEqual(hosted["args"], [str(Path(d) / "tools" / "strata_mcp.py"), "--root", str(Path(data).resolve()),
                                                  "--src", d], "the tools work in the folder the config is in")
                self.assertEqual(hosted["env"], {"STRATA_MCP_HOST_CONFIG": str(config.resolve()), "STRATA_MCP_HOST_PORT": "8095",
                                                 "STRATA_MCP_HOST_KEY": "sk-x"})
                self.assertEqual(builtin_strata_server(d, port=8095)["env"], {"STRATA_MCP_HOST_PORT": "8095"})
            hub = hub_from_config({}, defaults={"strata": default})
            self.assertEqual(sorted(hub.servers), ["strata"])
            self.assertEqual(hub.servers["strata"].cfg["cwd"], d)
            own = hub_from_config({"mcp_servers": {"strata": stdio()}}, defaults={"strata": default})
            self.assertEqual(own.servers["strata"].cfg["args"][0], FAKE)     # the person's entry wins
            self.assertEqual(sorted(hub_from_config({"mcp_servers": {"other": stdio()}},
                                                    defaults={"strata": default}).servers), ["other", "strata"])
            self.assertIsNone(hub_from_config({"mcp_servers": {"strata": {"command": "x", "disabled": True}}},
                                              defaults={"strata": default}))
            self.assertIsNone(hub_from_config({"mcp": {"builtin_strata": False}}, defaults={"strata": default}))
            self.assertIsNone(hub_from_config({}, defaults={"strata": None}))
            (Path(d) / "tools" / "strata_mcp.py").unlink()
            self.assertIsNone(builtin_strata_server(d))
            self.assertIsNone(hub_from_config({}, defaults={"strata": builtin_strata_server(d)}),
                              "no tools/strata_mcp.py beside serve/: no default (the trimmed runtime's honest path)")


# ------------------------------------------------------------------------------------------------ the tool loop
class ToolLoop(unittest.TestCase):
    """The web app's chat (`"strata_mcp": true`): the model calls an MCP tool, the server runs it and the model
    answers with its result; plain API requests never see the MCP tools."""

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.hub = McpHub({"fake": stdio(), "broken": stdio("--crash-at-start")},
                          {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
        self.hub.start(wait=True)
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(self.log.name)

    def start(self, *scripts, delay_s=0.0):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts), delay_s=delay_s)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.mcp = self.hub
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, body, headers=None, stream=True):
        body = {"model": "m", "messages": [{"role": "user", "content": "check it"}], "stream": stream, **body}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                text = r.read().decode()
                return r.status, text
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    @staticmethod
    def chunks(text):
        return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]

    def test_tool_call_then_answer(self):
        self.start(call_script("fake__echo", text="hello from the tool"), "</think>\n\nThe tool said hello.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp], ["start", "call", "result"])
        self.assertEqual(mcp[1]["arguments"], {"text": "hello from the tool"})
        self.assertEqual((mcp[1]["server"], mcp[1]["tool"]), ("fake", "echo"))
        self.assertEqual((mcp[2]["ok"], mcp[2]["text"]), (True, "hello from the tool"))
        self.assertEqual(len({m["id"] for m in mcp}), 1)
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in cs)
        self.assertEqual(content, "Let me check.The tool said hello.")
        self.assertFalse([c for c in cs if c["choices"][0]["delta"].get("tool_calls")])   # nothing for the client to run
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(self.engine.prompts), 2)
        first, second = self.engine.prompt_text(0), self.engine.prompt_text(1)
        self.assertIn('"name": "fake__echo"', first)                 # the MCP tools are in the prompt
        self.assertNotIn("broken__", first)                          # the server that failed is left out
        self.assertIn("<function=fake__echo>\n<parameter=text>\nhello from the tool\n</parameter>", second)
        self.assertIn("<tool_response>\nhello from the tool\n</tool_response>", second)
        self.assertEqual(cs[-1]["usage"]["prompt_tokens"], len(self.engine.prompts[1]))

    def test_a_call_the_output_ends_inside_is_not_run(self):
        """#211: the model's turn ends inside an MCP call: nothing runs (it used to run with no arguments)."""
        script = call_script("fake__echo", text="hello from the tool")
        self.start(script[:script.index("from the tool")], "</think>\n\nnever")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp], ["start"])        # the web app shows it as "Not run" at the end
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn('"call"', Path(self.log.name).read_text())    # nothing ran
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")

    def test_non_stream(self):
        self.start(call_script("fake__add", a=2, b=3), "</think>\n\n5.")
        code, text = self.post({"strata_mcp": True}, stream=False)
        self.assertEqual(code, 200, text)
        msg = json.loads(text)["choices"][0]["message"]
        self.assertEqual(msg["content"], "Let me check.5.")
        self.assertEqual(msg["strata_mcp"][-1]["text"], "5")

    def test_plain_requests_get_no_mcp_tools(self):
        self.start(call_script("fake__echo", text="x"), "</think>\n\nnever")
        code, text = self.post({})
        self.assertEqual(code, 200, text)
        self.assertNotIn("fake__echo", self.engine.prompt_text(0))
        cs = self.chunks(text)
        self.assertFalse([c for c in cs if "strata_mcp" in c])
        # #3075: a request that declared no tools gets no tool call back; the call is the text it was written as
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")
        self.assertFalse([tc for c in cs for tc in c["choices"][0]["delta"].get("tool_calls") or []])
        self.assertIn("<function=fake__echo>", "".join(c["choices"][0]["delta"].get("content") or "" for c in cs))
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertNotIn('"call"', Path(self.log.name).read_text())    # nothing ran
        for req in ({"strata_mcp": "yes"}, {"strata_mcp": 1}):         # only a real true opts in
            self.post(req)
            self.assertNotIn("fake__echo", self.engine.prompt_text(-1))

    def test_toggling_tools_off_disconnects_for_the_next_turn(self):
        """Kingdon's M2 report (task 000712): after a chat toggles tools off, the model must not see
        tools any more. The host's own shape after an auto-run turn: the empty-content tool-call turn
        and the tool result never enter the client's history, so the toggle-off request is plain.
        (Recorded, not asserted here: a client that keeps the whole OpenAI history — past exchange
        included — DOES see the tools re-armed by the template for a request that offers none; the
        host never sends that shape.)"""
        self.start(call_script("fake__add", a=1234, b=5678), "</think>\n\nThe result of 1234 + 5678 is 6912.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        self.assertIn("fake__add", self.engine.prompt_text(0))         # the first turn offered the tools
        user1 = {"role": "user", "content": "What is 1234 + 5678? Use your add tool."}
        answer = {"role": "assistant", "content": "The result of 1234 + 5678 is 6912."}
        code, text = self.post({"model": "m", "messages": [user1, answer, {"role": "user", "content": "What tools do you have now?"}], "stream": False})
        self.assertEqual(code, 200, text)
        prompt = self.engine.prompt_text(-1)
        self.assertNotIn("fake__add", prompt, "the toggle-off turn must offer no tools")
        self.assertNotIn("# Tools", prompt)
        self.assertNotIn("<function=", prompt)

    def test_tool_choice_none_runs_no_mcp_tool(self):
        """#8649 / #7546: strata_mcp True with tool_choice "none": the MCP tools are neither offered nor run -
        the model's well-formed call stays the answer's text."""
        self.start(call_script("fake__echo", text="hi"))
        code, text = self.post({"strata_mcp": True, "tool_choice": "none"})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        self.assertFalse([c for c in cs if "strata_mcp" in c])                   # nothing ran
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")
        self.assertFalse([tc for c in cs for tc in c["choices"][0]["delta"].get("tool_calls") or []])
        content = "".join(c["choices"][0]["delta"].get("content") or "" for c in cs)
        self.assertIn("<function=fake__echo>", content)                          # the call is the text it was written as
        self.assertNotIn("fake__echo", self.engine.prompt_text(0))               # not even offered: use_mcp is off
        self.assertNotIn('"call"', Path(self.log.name).read_text())              # the MCP server saw no tools/call

    def test_own_tools_still_go_to_the_client(self):
        own = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {
            "q": {"type": "string"}}}}}]
        self.start(call_script("lookup", q="x"), "</think>\n\nnever")
        code, text = self.post({"strata_mcp": True, "tools": own})
        cs = self.chunks(text)
        calls = [tc for c in cs for tc in c["choices"][0]["delta"].get("tool_calls") or []]
        self.assertEqual(calls[0]["function"]["name"], "lookup")
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertIn('"name": "lookup"', self.engine.prompt_text(0))
        self.assertIn('"name": "fake__echo"', self.engine.prompt_text(0))
        self.assertEqual(len(self.engine.prompts), 1)

    def test_tool_error_is_a_result(self):
        self.start(call_script("fake__fail"), "</think>\n\nIt failed.")
        code, text = self.post({"strata_mcp": True})
        mcp = [c["strata_mcp"] for c in self.chunks(text) if "strata_mcp" in c]
        self.assertEqual((mcp[-1]["ok"], mcp[-1]["text"]), (False, "error: it failed on purpose"))
        self.assertIn("<tool_response>\nerror: it failed on purpose\n</tool_response>", self.engine.prompt_text(1))
        self.assertEqual(self.chunks(text)[-1]["choices"][0]["finish_reason"], "stop")

    def test_truncated_for_the_model(self):
        self.start(call_script("fake__big", n=3000), "</think>\n\nLong.")
        self.post({"strata_mcp": True})
        second = self.engine.prompt_text(1)
        self.assertIn("y" * 500 + "\n\n[... truncated: the tool returned 3,000 characters", second)
        self.assertNotIn("y" * 501, second)

    def test_max_rounds(self):
        self.start(call_script("fake__echo", text="first result"),
                   call_script("fake__echo", text="second result"), "</think>\n\nSummary of both results.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        mcp = [chunk["strata_mcp"] for chunk in chunks if "strata_mcp" in chunk]
        self.assertEqual(len(self.engine.prompts), 3)
        self.assertEqual(sum(m["event"] == "call" for m in mcp), 2)
        self.assertIn({"event": "limit", "max_rounds": 2}, mcp)
        self.assertFalse(any(m.get("skipped") for m in mcp))
        self.assertIn("Summary of both results.", "".join(chunk["choices"][0]["delta"].get("content", "")
                                                        for chunk in chunks))
        final_prompt = self.engine.prompt_text(2)
        prev_prompt = self.engine.prompt_text(1)
        self.assertIn("<tool_response>\nfirst result\n</tool_response>", final_prompt)
        self.assertIn("<tool_response>\nsecond result\n</tool_response>", final_prompt)
        self.assertIn("No tools are available for this final reply", final_prompt)
        # ALL-59 (#9426): keep <tools> in prompt and place limit note AFTER last tool result so KV prefix stays intact
        self.assertIn("<tools>", final_prompt)
        self.assertTrue(final_prompt.startswith(prev_prompt[:prev_prompt.rfind("assistant\n")]))
        self.assertGreater(final_prompt.index("No tools are available for this final reply"),
                           final_prompt.index("<tool_response>\nsecond result\n</tool_response>"))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens"], len(self.engine.prompts[2]))

    def test_max_rounds_non_stream_with_existing_system(self):
        self.hub.settings["max_rounds"] = 1
        self.start(call_script("fake__add", a=2, b=3), "</think>\n\nThe result is 5.")
        code, text = self.post({"strata_mcp": True, "messages": [
            {"role": "system", "content": "Keep answers concise."},
            {"role": "developer", "content": "Use the provided evidence."},
            {"role": "user", "content": "Add 2 and 3."}]}, stream=False)
        self.assertEqual(code, 200, text)
        response = json.loads(text)
        self.assertIn("The result is 5.", response["choices"][0]["message"]["content"])
        final_prompt = self.engine.prompt_text(1)
        prev_prompt = self.engine.prompt_text(0)
        self.assertIn("Keep answers concise.", final_prompt)
        self.assertIn("Use the provided evidence.", final_prompt)
        self.assertIn("<tool_response>\n5\n</tool_response>", final_prompt)
        self.assertIn("<tools>", final_prompt)
        self.assertTrue(final_prompt.startswith(prev_prompt[:prev_prompt.rfind("assistant\n")]))
        self.assertGreater(final_prompt.index("No tools are available for this final reply"),
                           final_prompt.index("<tool_response>\n5\n</tool_response>"))

    def test_max_rounds_counts_rounds_with_multiple_calls(self):
        self.hub.settings["max_rounds"] = 1
        self.start(call_script("fake__echo", text="source A") + "\n" +
                   call_script("fake__echo", text="source B"), "</think>\n\nBoth sources agree.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        mcp = [chunk["strata_mcp"] for chunk in chunks if "strata_mcp" in chunk]
        calls = [event for event in mcp if event["event"] == "call"]
        self.assertEqual([event["round"] for event in calls], [1, 1])
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertIn("<tool_response>\nsource A\n</tool_response>", self.engine.prompt_text(1))
        self.assertIn("<tool_response>\nsource B\n</tool_response>", self.engine.prompt_text(1))
        self.assertIn("Both sources agree.", "".join(chunk["choices"][0]["delta"].get("content", "")
                                                  for chunk in chunks))

    def test_sixteen_rounds_then_final_answer(self):
        self.hub.settings["max_rounds"] = 16
        scripts = [call_script("fake__echo", text=f"source {index}") for index in range(16)]
        self.start(*scripts, "</think>\n\nSummary after sixteen rounds.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        mcp = [chunk["strata_mcp"] for chunk in chunks if "strata_mcp" in chunk]
        self.assertEqual(sum(event["event"] == "call" for event in mcp), 16)
        self.assertIn({"event": "limit", "max_rounds": 16}, mcp)
        self.assertEqual(len(self.engine.prompts), 17)
        final_prompt = self.engine.prompt_text(16)
        self.assertIn("<tool_response>\nsource 0\n</tool_response>", final_prompt)
        self.assertIn("<tool_response>\nsource 15\n</tool_response>", final_prompt)
        self.assertIn("<tools>", final_prompt)
        self.assertGreater(final_prompt.index("No tools are available for this final reply"),
                           final_prompt.index("<tool_response>\nsource 15\n</tool_response>"))
        self.assertIn("Summary after sixteen rounds.", "".join(chunk["choices"][0]["delta"].get("content", "")
                                                              for chunk in chunks))

    def test_max_rounds_preserves_errors_and_disables_client_tools(self):
        self.hub.settings["max_rounds"] = 1
        own = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        self.start(call_script("fake__fail"), "</think>\n\nThe source failed; here is what is known.")
        code, text = self.post({"strata_mcp": True, "tools": own})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        self.assertFalse(any(chunk["choices"][0]["delta"].get("tool_calls") for chunk in chunks))
        self.assertIn("error: it failed on purpose", self.engine.prompt_text(1))
        self.assertIn("<tools>", self.engine.prompt_text(1))
        self.assertIn("here is what is known", "".join(chunk["choices"][0]["delta"].get("content", "")
                                                     for chunk in chunks))

    def test_max_rounds_does_not_execute_more_calls(self):
        self.hub.settings["max_rounds"] = 1
        self.start(call_script("fake__echo", text="known"), call_script("fake__echo", text="must not run"))
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        self.assertEqual(len(self.engine.prompts), 2)
        mcp = [chunk["strata_mcp"] for chunk in self.chunks(text) if "strata_mcp" in chunk]
        self.assertEqual(sum(event["event"] == "call" for event in mcp), 1)
        self.assertNotIn("must not run", Path(self.log.name).read_text())

    def test_nine_scripted_calls_with_max_rounds_eight_preserve_prefix_and_return_plain_text(self):
        """ALL-59 (#9426): 9 scripted tool calls with max_rounds=8 execute 8 rounds, then the 9th pass keeps <tools>
        and the exact KV prefix of round 8 (limit note placed AFTER the 8th tool result, never at the start), disables
        tool parsing (parse_tools=False + opener logit_bias ban when supported), and yields plain text with finish=stop."""
        self.hub.settings["max_rounds"] = 8
        scripts = [call_script("fake__echo", text=f"step {i}") for i in range(1, 10)]
        self.start(*scripts)
        self.svc.tok.special_tokens = {"<tool_call>": 900}
        self.svc.tok.tokens = list(range(1000))
        self.engine.info = {"logit_bias": 1}
        samplings = []
        orig_gen = self.engine.generate

        def record_gen(ids, max_new, sampling, cancel, embeddings=None):
            samplings.append(dict(sampling or {}))
            yield from orig_gen(ids, max_new, sampling, cancel, embeddings)
        self.engine.generate = record_gen

        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        chunks = self.chunks(text)
        mcp = [c["strata_mcp"] for c in chunks if "strata_mcp" in c]
        self.assertEqual(sum(m["event"] == "call" for m in mcp), 8)
        self.assertIn({"event": "limit", "max_rounds": 8}, mcp)
        self.assertFalse(any(m.get("skipped") for m in mcp))
        self.assertEqual(len(self.engine.prompts), 9)

        # Prefix cache intact: prompt 9 starts with prompt 8's exact token prefix (tools kept, note after tool result 8)
        p8, p9 = self.engine.prompts[7], self.engine.prompts[8]
        self.assertEqual(p9[:len(p8)], p8)
        p9_text = self.engine.prompt_text(8)
        self.assertIn("<tools>", p9_text)
        self.assertGreater(p9_text.index("No tools are available for this final reply"),
                           p9_text.index("<tool_response>\nstep 8\n</tool_response>"))

        # Round 1..8 did not inject opener ban; finalizing round 9 banned <tool_call> (id 900)
        self.assertTrue(all("logit_bias" not in s for s in samplings[:8]))
        self.assertEqual(samplings[8].get("logit_bias"), {900: -100.0})

        # 9th scripted call was NOT executed and came back as plain text with finish_reason="stop" and zero tool_calls
        self.assertNotIn("step 9", Path(self.log.name).read_text())
        self.assertFalse([tc for c in chunks for tc in c["choices"][0]["delta"].get("tool_calls") or []])
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
        self.assertIn("step 9", content)

    def test_stop_during_a_tool(self):
        """Closing the connection while a slow tool runs stops the tool (notifications/cancelled) and the loop."""
        self.start(call_script("fake__sleep", seconds=8), "</think>\n\nnever")
        body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": True, "strata_mcp": True}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=30)
        for raw in r:
            if b'"event": "call"' in raw:
                break
        r.close()                                                    # the web app's Stop aborts the fetch
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6 and "cancelled" not in Path(self.log.name).read_text():
            time.sleep(0.1)
        self.assertIn("cancelled", Path(self.log.name).read_text())
        self.assertLess(time.monotonic() - t0, 6)
        time.sleep(0.5)
        self.assertEqual(len(self.engine.prompts), 1)                # no second round
        self.assertFalse(self.svc.status["busy"])

    def test_only_from_the_app_s_own_page(self):
        self.start("</think>\n\nhi")
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(
            {"model": "m", "messages": [{"role": "user", "content": "x"}], "strata_mcp": True}).encode(),
            headers={"Content-Type": "text/plain"})                  # a cross-site "simple" request
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(ctx.exception.code, 415)
        code, _ = self.post({"strata_mcp": True}, {"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(self.engine.prompts, [])
        host = self.base.split("://", 1)[1]
        code, _ = self.post({"strata_mcp": True}, {"Origin": "http://" + host})
        self.assertEqual(code, 200)

    def test_get_mcp(self):
        self.start("</think>\n\nhi")
        with urllib.request.urlopen(self.base + "/mcp", timeout=10) as r:
            st = json.loads(r.read())
        servers = {s["name"]: s for s in st["servers"]}
        self.assertEqual(servers["fake"]["status"], "ready")
        self.assertEqual(servers["fake"]["transport"], "stdio")
        self.assertIn("fake__echo", [t["name"] for t in servers["fake"]["tools"]])
        self.assertEqual(servers["broken"]["status"], "failed")
        self.assertIn("missing configuration", servers["broken"]["error"])
        self.assertEqual(st["tools"], len(fake.TOOLS))
        self.assertEqual(st["settings"]["max_rounds"], 2)
        self.svc.api_key = "k"
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.base + "/mcp", timeout=10)
        self.svc.api_key = ""


class NoServers(unittest.TestCase):
    def test_opt_in_without_servers_is_a_plain_chat(self):
        tok = ByteTokenizer()
        svc = Service(ScriptedEngine(tok, ["</think>\n\nhi"]), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            with urllib.request.urlopen(base + "/mcp", timeout=10) as r:
                self.assertEqual(json.loads(r.read()), {"servers": [], "tools": 0})
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(
                {"model": "m", "messages": [{"role": "user", "content": "x"}], "strata_mcp": True}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], "hi")
        finally:
            httpd.shutdown()
            httpd.server_close()


# ------------------------------------------------------------------------------------------------ the endpoints
class Endpoints(unittest.TestCase):
    """GET /v1/mcp/tools and POST /v1/mcp/call: the host chat's ask mode - the schemas it offers the model and the
    executor for a call its user approved.  The same hub the web app's loop runs, guarded like /settings."""

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.hub = McpHub({"fake": stdio()}, {"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
        self.hub.start(wait=True)
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, ["\n\nhi"], max_context=CTX), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.mcp = self.hub
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(self.log.name)

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read().decode())

    def post(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read().decode())

    def test_tools_schemas(self):
        code, tools = self.get("/v1/mcp/tools")
        self.assertEqual(code, 200)
        echo = next(t for t in tools if t["function"]["name"] == "fake__echo")
        self.assertEqual(echo["type"], "function")
        self.assertEqual(echo["function"]["parameters"]["properties"]["text"]["type"], "string")

    def test_call_runs_the_tool(self):
        code, r = self.post("/v1/mcp/call", {"name": "fake__echo", "arguments": {"text": "approved"}})
        self.assertEqual(code, 200, r)
        self.assertEqual((r["ok"], r["text"], r["server"], r["tool"]), (True, "approved", "fake", "echo"))
        code, r = self.post("/v1/mcp/call", {"name": "fake__add", "arguments": {"a": 20, "b": 22}})
        self.assertEqual((code, r["text"]), (200, "42"))

    def test_call_reports_a_failing_tool_as_a_result(self):
        code, r = self.post("/v1/mcp/call", {"name": "fake__fail", "arguments": {}})
        self.assertEqual((code, r["ok"], r["text"]), (200, False, "error: it failed on purpose"))

    def test_call_answers_an_unknown_name_as_an_error_result(self):
        code, r = self.post("/v1/mcp/call", {"name": "nope__nothing", "arguments": {}})
        self.assertEqual(code, 200)
        self.assertFalse(r["ok"])
        self.assertTrue(r["text"].startswith("error: there is no tool"))

    def test_call_wants_a_name(self):
        code, r = self.post("/v1/mcp/call", {"arguments": {}})
        self.assertEqual(code, 400)
        self.assertIn("name", r["error"]["message"])

    def test_call_refuses_a_foreign_page(self):
        code, r = self.post("/v1/mcp/call", {"name": "fake__echo", "arguments": {"text": "x"}},
                            headers={"Origin": "https://else.example"})
        self.assertEqual(code, 403)

    def test_no_servers_no_tools(self):
        self.svc.mcp = None
        self.assertEqual(self.get("/v1/mcp/tools"), (200, []))
        code, r = self.post("/v1/mcp/call", {"name": "fake__echo", "arguments": {}})
        self.assertEqual(code, 404)


# ----------------------------------------------------------------------------- the built-in "strata" row
class BuiltinRow(unittest.TestCase):
    """The engine's own chat gets the Strata folder's MCP server (tools/strata_mcp.py) with nothing configured:
    offered only under the "strata_mcp": true opt-in like every server's tools, and a request without the opt-in is
    byte-identical to a chat with no hub at all. A fake server plays tools/strata_mcp.py (no downloads, no engine)."""

    FAKE_STRATA = r'''import json, sys
TOOLS = [{"name": "status", "description": "fake engine status",
          "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}}}]
for raw in sys.stdin.buffer:                       # binary lines: the pipe-safe loop (as the real server reads)
    line = raw.strip()
    if not line:
        continue
    m = json.loads(line)
    if not isinstance(m, dict) or "id" not in m:
        continue
    if m.get("method") == "initialize":
        out = {"protocolVersion": (m.get("params") or {}).get("protocolVersion"), "capabilities": {"tools": {}},
               "serverInfo": {"name": "strata", "title": "Strata", "version": "0.0.0-fake"}}
    elif m.get("method") == "ping":
        out = {}
    elif m.get("method") == "tools/list":
        out = {"tools": TOOLS}
    elif m.get("method") == "tools/call":
        out = {"content": [{"type": "text", "text": "engine idle (fake strata)"}]}
    else:
        continue
    sys.stdout.buffer.write((json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": out}) + "\n").encode())
    sys.stdout.buffer.flush()
'''

    def setUp(self):
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
        self.log.close()
        os.environ["FAKE_MCP_LOG"] = self.log.name
        self.root = tempfile.TemporaryDirectory()
        tools = Path(self.root.name) / "tools"
        tools.mkdir()
        (tools / "strata_mcp.py").write_text(self.FAKE_STRATA, encoding="utf-8")
        self.hub = hub_from_config({}, defaults={"strata": builtin_strata_server(self.root.name)})
        self.hub.settings.update({"timeout_s": 10, "max_result_chars": 500, "max_rounds": 2})
        self.hub.start(wait=True)
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.hub.close()
        del os.environ["FAKE_MCP_LOG"]
        os.unlink(self.log.name)
        self.root.cleanup()

    def start(self, *scripts):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts))
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.mcp = self.hub
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     data=json.dumps({"model": "m", "stream": True, **body}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    @staticmethod
    def chunks(text):
        return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]

    def test_offered_under_the_opt_in(self):
        self.start(call_script("strata__status"), "\n\nChecked.")
        code, text = self.post({"messages": [{"role": "user", "content": "check it"}], "strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp], ["start", "call", "result"])
        self.assertEqual((mcp[1]["server"], mcp[1]["tool"]), ("strata", "status"))
        self.assertEqual(mcp[2]["text"], "engine idle (fake strata)")
        self.assertIn('"name": "strata__status"', self.engine.prompt_text(0))

    def test_without_the_opt_in_the_wire_is_the_same_as_with_no_hub(self):
        """The same plain request on two fresh services - one carrying the built-in row, one with no hub at all:
        identical once the volatile id/created fields are set aside."""
        scripts = [call_script("strata__status"), "\n\nChecked."]
        plain = {"messages": [{"role": "user", "content": "check it"}]}

        def run(svc):
            httpd = serve(svc, port=0)
            try:
                req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % httpd.server_address[1],
                                             data=json.dumps({"model": "m", "stream": True, **plain}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read().decode()
            finally:
                httpd.shutdown()
                httpd.server_close()

        def fresh(with_hub):
            tok = ByteTokenizer()
            svc = Service(ScriptedEngine(tok, list(scripts)), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            if with_hub:
                svc.mcp = self.hub
            return run(svc)

        def stable(text):
            out = []
            for line in text.splitlines():
                if line.startswith("data: {"):
                    j = json.loads(line[6:])
                    j.pop("id", None)
                    j.pop("created", None)
                    out.append("data: " + json.dumps(j, sort_keys=True))
                else:
                    out.append(line)
            return "\n".join(out)

        self.assertEqual(stable(fresh(True)), stable(fresh(False)), "no opt-in, no difference on the wire")
        plain_body = fresh(True)
        self.assertNotIn('"strata_mcp"', plain_body, "no opt-in: no tool events and no tool schemas")
        self.assertIn("<function=strata__status>", plain_body,
                      "with no tools offered the call text arrives as content and nothing runs")

    def test_the_configured_opt_outs(self):
        with tempfile.TemporaryDirectory() as d:
            tools = Path(d) / "tools"
            tools.mkdir()
            (tools / "strata_mcp.py").write_text(self.FAKE_STRATA, encoding="utf-8")
            default = builtin_strata_server(d)
            self.assertIsNone(hub_from_config({"mcp_servers": {"strata": {"command": "x", "disabled": True}}},
                                              defaults={"strata": default}), "an explicit strata key is an opt-out")
            self.assertIsNone(hub_from_config({"mcp": {"builtin_strata": False}}, defaults={"strata": default}))


if __name__ == "__main__":
    unittest.main()
