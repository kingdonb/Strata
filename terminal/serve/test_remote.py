"""serve/test_remote.py - the `--engine remote` front-end against an in-process Strata server (mock
engine): streaming and non-streaming parity on all three APIs, client-disconnect cancellation
reaching the upstream's engine, the local MCP tool loop, what is not delegated (raw completions, the
OpenCC filter), and the honest unreachable-upstream behavior.  What a mock engine cannot do (die in the middle of an
answer, report cached tokens) comes from a scripted host.  No GPU, no pack, no network beyond loopback.

    python -m pytest serve/test_remote.py -v
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import CALL_END, CALL_START, Event, THINK_END, ChatTemplate, ToolCall  # noqa: E402
from serve.mcp import McpCancelled, McpHub  # noqa: E402
from serve.responses import Assembler, request_tools  # noqa: E402
from serve.remote import RemoteEngine, _call_name, accounted, redact, remote_openai  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "serve" / "server.py"
FAKE_MCP = ROOT / "serve" / "mcp_fake_server.py"
CTX = 8192
GREETING = f"Thinking about it.{THINK_END}\n\nHello from the mock engine."
LONG_ANSWER = "The answer goes on and on. " * 200


def tool_call_script(name, **params):
    """The model's text for one tool call, as the template's tool-call spelling writes it."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"{THINK_END}\n\nLet me check.\n\n{CALL_START}\n<function={name}>\n{body}</function>\n{CALL_END}"


class RecordingMock(MockEngine):
    """A mock engine that remembers the cancel Event and the prompt of every generate() call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_cancel = None
        self.prompts: list[str] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_cancel = cancel
        self.prompts.append("".join(chr(b) for b in ids if 0 <= b < 256))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


def make_server(engine, tok, *, api_key=None, hub=None):
    svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=True)
    if api_key:
        svc.api_key = api_key
    if hub is not None:
        svc.mcp = hub
    httpd = serve(svc, port=0)
    return svc, httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def post(base, path, body, timeout=30):
    """POST JSON; returns (status, parsed body).  HTTPError answers (code, its JSON body)."""
    request = urllib.request.Request(base + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def post_stream(base, path, body, lines=None, timeout=30):
    """Open an SSE stream and return its `data:` payloads (the last chunk closed the connection when
    `lines` is None, else exactly `lines` payloads are read and the connection is closed)."""
    request = urllib.request.Request(base + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(request, timeout=timeout)
    out = []
    try:
        while lines is None or len(out) < lines:
            raw = resp.readline()
            if not raw:
                break
            text = raw.decode("utf-8", "replace").strip("\r\n")
            if text.startswith("data:"):
                out.append(text[len("data:"):].strip())
    finally:
        if lines is not None:
            resp.close()
    return out


def sse_items(payloads):
    """The parsed (event name or None, JSON object or raw text) of an SSE stream's data payloads."""
    items = []
    for text in payloads:
        if text == "[DONE]":
            items.append((None, "[DONE]"))
            continue
        try:
            data = json.loads(text)
        except ValueError:
            items.append((None, text))
            continue
        items.append((data.get("type"), data) if isinstance(data.get("type"), str) else (None, data))
    return items


def dead_port():
    """A loopback port nothing is listening on (bound once, then closed)."""
    with __import__("socket").socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class RemoteBase(unittest.TestCase):
    """One mock-engine Strata server as the upstream, one front-end in front of it."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.upstream_engine = MockEngine(cls.tok, [GREETING], max_context=CTX)
        cls.up_svc, cls.upstream_httpd, cls.upstream_base = make_server(cls.upstream_engine, cls.tok)
        cls.front_engine = RemoteEngine(cls.upstream_base)
        cls.front_svc, cls.front_httpd, cls.base = make_server(cls.front_engine, cls.tok)

    @classmethod
    def tearDownClass(cls):
        cls.front_httpd.shutdown()
        cls.front_httpd.server_close()
        cls.upstream_httpd.shutdown()
        cls.upstream_httpd.server_close()


class ChatParity(RemoteBase):
    def test_non_streaming_chat(self):
        status, body = post(self.base, "/v1/chat/completions",
                            {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        message = body["choices"][0]["message"]
        self.assertEqual(message["content"], "Hello from the mock engine.")
        self.assertEqual(message["reasoning_content"], "Thinking about it.")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"]["completion_tokens"], body["usage"]["total_tokens"]
                         - body["usage"]["prompt_tokens"])

    def test_streaming_chat(self):
        payloads = post_stream(self.base, "/v1/chat/completions",
                               {"messages": [{"role": "user", "content": "hi"}], "stream": True,
                                "stream_options": {"include_usage": True}})
        items = sse_items(payloads)
        self.assertEqual(items[-1], (None, "[DONE]"))
        deltas = [data["choices"][0]["delta"] for name, data in items
                  if name is None and data != "[DONE]" and data.get("choices")]
        self.assertIn({"role": "assistant", "content": ""}, deltas[:2])
        contents = "".join(d.get("content") or "" for d in deltas)
        reasonings = "".join(d.get("reasoning_content") or "" for d in deltas)
        self.assertEqual(contents, "Hello from the mock engine.")
        self.assertEqual(reasonings, "Thinking about it.")
        finish = [data["choices"][0]["finish_reason"] for name, data in items if name is None
                  and data != "[DONE]" and data.get("choices") and data["choices"][0]["finish_reason"]]
        self.assertEqual(finish, ["stop"])
        usage = [data.get("usage") for name, data in items
                 if name is None and isinstance(data, dict) and data.get("usage")]
        self.assertEqual(len(usage), 1)
        self.assertGreater(usage[0]["prompt_tokens"], 0)      # the engine's own count, not a guess

    def test_streaming_without_usage_option_keeps_the_chunk_unchanged(self):
        payloads = post_stream(self.base, "/v1/chat/completions",
                               {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        chunks = [json.loads(p) for p in payloads[:-1] if p != "[DONE]"]
        # the finish chunk carries the usage; without include_usage it is never a separate choices:[] chunk
        self.assertTrue(all(c.get("choices") for c in chunks))
        self.assertIsNotNone(chunks[-1].get("usage"))

    def test_health_reports_the_engine(self):
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            body = json.loads(r.read())
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["engine"]["mode"], "remote")
        self.assertTrue(body["engine"]["reachable"])
        self.assertEqual(body["engine"]["url"], self.upstream_base)
        self.assertEqual(body["model"], "qwen3.8-flash-next")
        self.assertFalse(body["images"])                      # the mock engine's model reads no pictures

    def test_mcp_opt_in_without_a_tool_call_answers_normally(self):
        status, body = post(self.base, "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}], "strata_mcp": True})
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hello from the mock engine.")


class AnthropicParity(RemoteBase):
    def test_non_streaming(self):
        ask = {"model": "x", "max_tokens": 200, "messages": [{"role": "user", "content": "hi"}]}
        status, body = post(self.base, "/v1/messages", ask)
        self.assertEqual(status, 200)
        _, up = post(self.upstream_base, "/v1/messages", ask)     # parity: the engine host's own answer
        self.assertEqual(body["stop_reason"], up["stop_reason"])
        self.assertGreater(body["usage"]["input_tokens"], 0)
        text = lambda b: "".join(blk.get("text") or "" for blk in b["content"])
        self.assertEqual(text(body), text(up))
        self.assertIn("Hello from the mock engine.", text(body))

    def test_streaming(self):
        payloads = post_stream(self.base, "/v1/messages",
                               {"max_tokens": 200, "messages": [{"role": "user", "content": "hi"}], "stream": True})
        items = sse_items(payloads)
        starts = [data for name, data in items if name == "message_start"]
        self.assertEqual(len(starts), 1)
        self.assertGreater(starts[0]["message"]["usage"]["input_tokens"], 0)
        stops = [data for name, data in items if name == "message_stop"]
        self.assertEqual(len(stops), 1)
        deltas = [data["delta"] for name, data in items if name == "content_block_delta"]
        self.assertIn("Hello from the mock engine.", "".join(d.get("text") or "" for d in deltas))
        reasons = [data["delta"]["stop_reason"] for name, data in items if name == "message_delta"]
        self.assertEqual(reasons, ["end_turn"])

    def test_a_stop_sequence_is_named(self):
        ask = {"max_tokens": 200, "messages": [{"role": "user", "content": "hi"}], "stop_sequences": ["mock"]}
        _, body = post(self.base, "/v1/messages", ask)
        _, up = post(self.upstream_base, "/v1/messages", ask)
        for answer in (body, up):
            self.assertEqual((answer["stop_reason"], answer["stop_sequence"]), ("stop_sequence", "mock"))

    def test_count_tokens_is_delegated(self):
        status, body = post(self.base, "/v1/messages/count_tokens",
                            {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertGreater(body["input_tokens"], 0)


class ResponsesParity(RemoteBase):
    def test_non_streaming(self):
        status, body = post(self.base, "/v1/responses", {"model": "x", "input": "hi"})
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "completed")
        self.assertGreater(body["usage"]["input_tokens"], 0)
        kinds = [item["type"] for item in body["output"]]
        self.assertEqual(kinds, ["reasoning", "message"])
        self.assertEqual(body["output"][1]["content"][0]["text"], "Hello from the mock engine.")

    def test_streaming(self):
        payloads = post_stream(self.base, "/v1/responses", {"model": "x", "input": "hi", "stream": True})
        items = sse_items(payloads)
        types = [name for name, _ in items]
        self.assertEqual(types[0], "response.created")
        self.assertEqual(types[-1], "response.completed")
        text = "".join(data["delta"] for name, data in items if name == "response.output_text.delta")
        self.assertEqual(text, "Hello from the mock engine.")
        thinking = "".join(data["delta"] for name, data in items if name == "response.reasoning_text.delta")
        self.assertEqual(thinking, "Thinking about it.")
        completed = [data for name, data in items if name == "response.completed"][0]
        self.assertGreater(completed["response"]["usage"]["input_tokens"], 0)


class RawCompletions(RemoteBase):
    """POST /v1/completions is not delegated: the front-end has no engine for a raw prompt, and the model's
    tokenizer is the engine host's.  It says so with a 400 that points at the engine host, keeps no trace of the
    call, and does not list the route."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.front_svc.api_monitor = True                  # the monitor keeps a record of every request it accepts

    def test_refused_with_a_400_that_points_at_the_engine_host(self):
        for stream in (False, True):
            status, body = post(self.base, "/v1/completions", {"prompt": "hi", "max_tokens": 4, "stream": stream})
            self.assertEqual(status, 400, body)               # not a 503: a client tries those again
            self.assertEqual(body["error"]["type"], "invalid_request_error")
            message = body["error"]["message"]
            for delegated in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                self.assertIn(delegated, message)
            self.assertIn(self.upstream_base, message)        # where the engine is
            self.assertIn("/v1/completions request to the engine host", message)
            self.assertNotIn("restarts", message)             # the old answer: "the next request restarts it"

    def test_the_engine_host_itself_answers_it(self):
        status, body = post(self.upstream_base, "/v1/completions", {"prompt": "hi", "max_tokens": 4})
        self.assertEqual(status, 200)                         # so the refusal's advice holds
        self.assertEqual(body["object"], "text_completion")

    def test_logprobs_get_the_same_status(self):
        # docs/DETAILS.md names the two together ("answer 400 with the reason"): the other thing not delegated
        status, body = post(self.base, "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}], "logprobs": True})
        self.assertEqual(status, 400, body)
        self.assertIn("engine host", body["error"]["message"])

    def test_a_refused_call_leaves_no_record_and_no_metric(self):
        front, engine_host = self.front_svc, self.up_svc
        with front.status_lock:
            before = (front.totals["requests"], len(front.history))
        kept = len(front.request_records())
        asked = engine_host.totals["requests"]
        status, _ = post(self.base, "/v1/completions", {"prompt": "hi", "max_tokens": 4})
        self.assertEqual(status, 400)
        with front.status_lock:
            self.assertEqual((front.totals["requests"], len(front.history)), before)   # /metrics: no finished request
            self.assertFalse(front.status.get("busy"))
        self.assertEqual(len(front.request_records()), kept)                           # /api/requests: no record
        self.assertEqual(engine_host.totals["requests"], asked)                        # and nothing was sent on
        # the same monitor does keep a delegated call, so the two lines above are not empty checks
        status, _ = post(self.base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        paths = [record["path"] for record in front.request_records()]
        self.assertEqual(len(paths), kept + 1)
        self.assertIn("/v1/chat/completions", paths)
        self.assertNotIn("/v1/completions", paths)

    def test_status_lists_the_delegated_routes_only(self):
        with urllib.request.urlopen(self.base + "/v1/status", timeout=10) as r:
            front = json.loads(r.read())
        self.assertEqual(front["dialects"], ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
        with urllib.request.urlopen(self.upstream_base + "/v1/status", timeout=10) as r:
            engine_host = json.loads(r.read())
        self.assertIn("/v1/completions", engine_host["dialects"])     # the engine host's own list is unchanged


class Cancellation(RemoteBase):
    """A client that hangs up mid-stream ends the upstream's generation too."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.upstream_engine = RecordingMock(cls.tok, LONG_ANSWER, max_context=CTX, delay_s=0.02)
        cls.up_svc, cls.upstream_httpd, cls.upstream_base = make_server(cls.upstream_engine, cls.tok)
        cls.front_engine = RemoteEngine(cls.upstream_base)
        cls.front_svc, cls.front_httpd, cls.base = make_server(cls.front_engine, cls.tok)

    def test_client_disconnect_cancels_the_upstream_engine(self):
        payload_lines = post_stream(self.base, "/v1/chat/completions",
                                    {"messages": [{"role": "user", "content": "hi"}], "stream": True},
                                    lines=3)
        self.assertTrue(payload_lines)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (self.upstream_engine.last_cancel
                                                   and self.upstream_engine.last_cancel.is_set()):
            time.sleep(0.1)
        self.assertIsNotNone(self.upstream_engine.last_cancel)
        self.assertTrue(self.upstream_engine.last_cancel.is_set())
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            body = json.loads(r.read())
        self.assertEqual(body["status"], "ok")                    # the front-end itself is fine


class McpToolLoop(unittest.TestCase):
    """strata_mcp: true on the front-end: the front-end's own hub discovers and runs the tool, the
    engine host never sees the flag and never needs the MCP server."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.upstream_engine = RecordingMock(cls.tok, [tool_call_script("fake__echo", text="hello from the tool"),
                                                      f"Round two.{THINK_END}\n\nThe final answer."],
                                            max_context=CTX)
        cls.up_svc, cls.upstream_httpd, cls.upstream_base = make_server(cls.upstream_engine, cls.tok)
        cls.front_engine = RemoteEngine(cls.upstream_base)
        hub = McpHub({"fake": {"command": sys.executable, "args": [str(FAKE_MCP)]}})
        cls.hub = hub
        hub.start()
        cls.front_svc, cls.front_httpd, cls.base = make_server(cls.front_engine, cls.tok, hub=hub)

    @classmethod
    def tearDownClass(cls):
        cls.front_httpd.shutdown()
        cls.front_httpd.server_close()
        cls.upstream_httpd.shutdown()
        cls.upstream_httpd.server_close()
        cls.hub.close()

    def test_tool_loop_runs_on_the_front_end(self):
        payloads = post_stream(self.base, "/v1/chat/completions",
                               {"messages": [{"role": "user", "content": "hi"}], "stream": True,
                                "strata_mcp": True})
        items = sse_items(payloads)
        events = [data["strata_mcp"] for _, data in items
                  if isinstance(data, dict) and isinstance(data.get("strata_mcp"), dict)]
        kinds = [e["event"] for e in events]
        self.assertIn("start", kinds)
        self.assertIn("call", kinds)
        self.assertIn("result", kinds)
        result = next(e for e in events if e["event"] == "result")
        self.assertTrue(result["ok"])
        self.assertIn("hello from the tool", result["text"])
        contents = "".join(data["choices"][0]["delta"].get("content") or ""
                           for _, data in items if data != "[DONE]" and isinstance(data, dict)
                           and data.get("choices") and data["choices"][0].get("delta"))
        # the round-1 text beside the call streams through, as run_with_mcp does locally; the final answer ends it
        self.assertIn("Let me check.", contents)
        self.assertTrue(contents.endswith("The final answer."))
        # the engine host saw the tool result in the conversation of the second round, and never the flag
        self.assertEqual(len(self.upstream_engine.prompts), 2)
        self.assertIn("hello from the tool", self.upstream_engine.prompts[1])
        self.assertNotIn("strata_mcp", self.upstream_engine.prompts[0])
        self.assertNotIn("strata_mcp", self.upstream_engine.prompts[1])


class UnreachableUpstream(unittest.TestCase):
    """Nothing is answered locally when the engine cannot be reached: the status surfaces say so."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.front_engine = RemoteEngine(f"http://127.0.0.1:{dead_port()}")
        cls.front_svc, cls.front_httpd, cls.base = make_server(cls.front_engine, cls.tok)

    @classmethod
    def tearDownClass(cls):
        cls.front_httpd.shutdown()
        cls.front_httpd.server_close()

    def test_health_is_degraded_and_names_the_reason(self):
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            body = json.loads(r.read())
        self.assertEqual(body["status"], "degraded")
        self.assertFalse(body["engine"]["reachable"])
        self.assertIn("did not answer", body["engine"]["error"])

    def test_generation_fails_on_both_paths(self):
        status, body = post(self.base, "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)
        self.assertIn("unreachable", body["error"]["message"])
        payloads = post_stream(self.base, "/v1/chat/completions",
                               {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        items = sse_items(payloads)
        errors = [data for _, data in items if isinstance(data, dict) and data.get("error")]
        self.assertTrue(errors)
        self.assertIn("unreachable", errors[0]["error"]["message"])
        self.assertEqual(items[-1], (None, "[DONE]"))             # the stream still ends properly

    def test_delegated_status_routes_say_503(self):
        for path, body in (("/props", None), ("/v1/models", None), ("/slots", None)):
            request = urllib.request.Request(self.base + path)
            try:
                with urllib.request.urlopen(request, timeout=10) as r:
                    code, data = r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                code, data = e.code, json.loads(e.read())
            self.assertEqual(code, 503, path)
            self.assertIn("did not answer", data["error"]["message"])
        status, body = post(self.base, "/v1/messages/count_tokens",
                            {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)

    def test_control_routes_are_refused(self):
        for path, body in (("/unload", None), ("/load", None), ("/v1/unload", {}), ("/v1/load", {}),
                           ("/v1/vram", {"reserve_mib": 0}), ("/v1/images/generations", {"prompt": "x"})):
            request = urllib.request.Request(self.base + path, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=10) as r:
                    code, data = r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                code, data = e.code, json.loads(e.read())
            self.assertEqual(code, 503, path)
            self.assertIn("engine host", data["error"]["message"])

    def test_metrics_still_render_with_engine_up_zero(self):
        with urllib.request.urlopen(self.base + "/metrics?format=prometheus", timeout=10) as r:
            text = r.read().decode()
        self.assertIsNotNone(re.search(r"strata:engine_up\{[^}]*\} 0", text), text[-400:])
        self.assertIn("vllm:num_requests_running", text)
        with urllib.request.urlopen(self.base + "/metrics/prometheus", timeout=10) as r:
            text = r.read().decode()
        self.assertIsNotNone(re.search(r"strata:engine_up 0", text), text[-400:])


class UpstreamAuth(unittest.TestCase):
    """The upstream's bearer key is used on every delegated call and never echoed."""

    KEY = "upstream-test-key"

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.upstream_engine = MockEngine(cls.tok, [GREETING], max_context=CTX)
        cls.up_svc, cls.upstream_httpd, cls.upstream_base = make_server(cls.upstream_engine, cls.tok,
                                                                        api_key=cls.KEY)
        cls.ok_engine = RemoteEngine(cls.upstream_base, api_key=cls.KEY)
        cls.ok_svc, cls.ok_httpd, cls.ok_base = make_server(cls.ok_engine, cls.tok)
        cls.bad_engine = RemoteEngine(cls.upstream_base, api_key="not-the-key")
        cls.bad_svc, cls.bad_httpd, cls.bad_base = make_server(cls.bad_engine, cls.tok)
        cls.none_svc, cls.none_httpd, cls.none_base = make_server(RemoteEngine(cls.upstream_base), cls.tok,
                                                                  api_key="the-persons-key")

    @classmethod
    def tearDownClass(cls):
        for httpd in (cls.ok_httpd, cls.bad_httpd, cls.none_httpd, cls.upstream_httpd):
            httpd.shutdown()
            httpd.server_close()

    def test_the_right_key_is_delegated(self):
        status, body = post(self.ok_base, "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hello from the mock engine.")

    def test_a_refused_engine_key_is_not_the_persons_fault(self):
        """The page reads a 401 as "the key you typed is wrong".  A key the ENGINE refuses is the front-end's own, so
        the answer is another status, on every delegated route, and it says whose key it is and where it goes."""
        chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}
        asks = {"chat": ("/v1/chat/completions", chat), "messages": ("/v1/messages", chat),
                "responses": ("/v1/responses", {"input": "hi"}), "count": ("/v1/messages/count_tokens", chat),
                "messages, streamed": ("/v1/messages", {**chat, "stream": True}),       # the count is asked first
                "models": ("/v1/models", None), "props": ("/props", None), "slots": ("/slots", None)}
        for base, key, why in ((self.bad_base, None, "the one it was started with is wrong"),
                               (self.none_base, "the-persons-key", "none is set")):
            for what, (path, body) in asks.items():
                with self.subTest(what=what, why=why):
                    request = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                                     headers={"Content-Type": "application/json",
                                                              **({"Authorization": f"Bearer {key}"} if key else {})})
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        urllib.request.urlopen(request, timeout=30)
                    with caught.exception as e:
                        said = json.loads(e.read().decode())["error"]["message"]
                        self.assertEqual(e.code, 502, said)
                    self.assertIn(why, said)
                    self.assertIn("Your own key is not the problem", said)
                    self.assertIn("STRATA_ENGINE_API_KEY", said)
                    self.assertNotIn("not-the-key", said)
            for path, body in (("/v1/chat/completions", chat), ("/v1/responses", {"input": "hi"})):   # what the page asks
                with self.subTest(what=f"{path}, streamed", why=why):                                 # for: in the stream
                    request = urllib.request.Request(base + path, data=json.dumps({**body, "stream": True}).encode(),
                                                     headers={"Content-Type": "application/json",
                                                              **({"Authorization": f"Bearer {key}"} if key else {})})
                    with urllib.request.urlopen(request, timeout=30) as r:
                        said = r.read().decode()
                    self.assertIn(why, said)
                    self.assertIn("STRATA_ENGINE_API_KEY", said)
                    self.assertNotIn("missing or wrong API key", said)

    def test_the_persons_own_wrong_key_is_still_a_401(self):
        request = urllib.request.Request(self.none_base + "/v1/models", headers={"Authorization": "Bearer something-else"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=30)
        with caught.exception as e:
            self.assertEqual(e.code, 401)

    def test_the_log_says_it_once(self):
        """Also when the engine came up after the front-end: at the first request, and not again at the next."""
        import contextlib
        import io
        engine = RemoteEngine(self.upstream_base, api_key="not-the-key")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for _ in range(3):
                engine.check_key()
        self.assertEqual(out.getvalue().count("WARNING: the engine at"), 1, out.getvalue())

    def test_the_start_says_it(self):
        """One loud line when the front-end starts, not only at a person's first question - and none, and no failed
        start, when the engine takes the key, wants none, or fails in another way."""
        open_svc, open_httpd, open_base = make_server(MockEngine(self.tok, [GREETING], max_context=CTX), self.tok)
        self.addCleanup(open_httpd.server_close)
        self.addCleanup(open_httpd.shutdown)

        class Odd(BaseHTTPRequestHandler):               # a good /health, and /<n>/v1/models answers n (0: cut off)
            def log_message(self, *args):
                pass

            def do_GET(self):
                code = int(self.path.split("/")[1])
                health = self.path.endswith("/health")
                self.send_response(200 if health or not code else code)
                self.send_header("Content-Length", "50" if not health and not code else "15")
                self.end_headers()
                self.wfile.write(b'{"loaded":true}')

        odd = ThreadingHTTPServer(("127.0.0.1", 0), Odd)
        self.addCleanup(odd.server_close)
        self.addCleanup(odd.shutdown)
        threading.Thread(target=odd.serve_forever, daemon=True).start()
        there = f"http://127.0.0.1:{odd.server_address[1]}"
        for key, url, expected in ((None, self.upstream_base, True), ("not-the-key", self.upstream_base, True),
                                   (self.KEY, self.upstream_base, False), (self.KEY + "\n", self.upstream_base, False),
                                   (None, open_base, False), (None, f"{there}/403", False), (None, f"{there}/404", False),
                                   (None, f"{there}/0", False), (None, f"http://127.0.0.1:{dead_port()}", False),
                                   (None, "http://user:secret@127.0.0.1", False)):
            with self.subTest(key=key, url=url), tempfile.TemporaryDirectory() as temp:
                cfg = Path(temp) / "remote-model.json"        # the bad "think_eos_ban" ends the start after that step
                cfg.write_text(json.dumps({"tokenizer": "pack/full/tokenizer", "remote_url": url,
                                           "think_eos_ban": "stop here"}), encoding="utf-8")
                env = {k: v for k, v in os.environ.items() if k not in ("STRATA_ENGINE_API_KEY", "STRATA_API_KEY")}
                if key:
                    env["STRATA_ENGINE_API_KEY"] = key
                done = subprocess.run([sys.executable, str(SERVER), "--engine", "remote", "--config", str(cfg),
                                       "--host", "127.0.0.1", "--port", str(dead_port())],
                                      capture_output=True, text=True, timeout=60, cwd=str(ROOT), env=env)
                said = done.stdout + done.stderr
                self.assertIn("think_eos_ban", done.stderr)   # the start got past the check
                self.assertNotIn("Traceback", said)
                self.assertEqual(said.count("WARNING: the engine at"), int(expected), said)
                self.assertNotIn("secret", said)
                self.assertNotIn((key or "not-the-key").strip(), said)

    def test_the_key_never_appears_in_a_response(self):
        for base in (self.ok_base, self.bad_base):
            with urllib.request.urlopen(base + "/health", timeout=10) as r:
                text = r.read().decode()
            self.assertNotIn(self.KEY, text)
            with urllib.request.urlopen(base + "/metrics?format=prometheus", timeout=10) as r:
                self.assertNotIn(self.KEY, r.read().decode())


class StalledUpstream(unittest.TestCase):
    """engine_silence_s bounds the upstream's silence, as it bounds a local engine's."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.upstream_engine = RecordingMock(cls.tok, LONG_ANSWER, max_context=CTX, delay_s=3.0)
        cls.up_svc, cls.upstream_httpd, cls.upstream_base = make_server(cls.upstream_engine, cls.tok)
        cls.front_engine = RemoteEngine(cls.upstream_base, silence_s=1.0)
        cls.front_svc, cls.front_httpd, cls.base = make_server(cls.front_engine, cls.tok)

    @classmethod
    def tearDownClass(cls):
        cls.front_httpd.shutdown()
        cls.front_httpd.server_close()
        cls.upstream_httpd.shutdown()
        cls.upstream_httpd.server_close()

    def test_a_silent_upstream_ends_the_request(self):
        started = time.monotonic()
        status, body = post(self.base, "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}]}, timeout=30)
        self.assertEqual(status, 503)
        self.assertIn("stopped answering", body["error"]["message"])
        self.assertLess(time.monotonic() - started, 20)     # it did not wait out the whole answer


class McpSkipRule(unittest.TestCase):
    """A turn that also calls one of the client's own tools runs no MCP call (run_with_mcp's rule)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        both_calls = tool_call_script("fake__echo", text="must not run") + "\n" + \
            tool_call_script("own_tool", q="answer me")
        cls.upstream_engine = RecordingMock(cls.tok, [both_calls, GREETING], max_context=CTX)
        cls.up_svc, cls.upstream_httpd, cls.upstream_base = make_server(cls.upstream_engine, cls.tok)
        cls.front_engine = RemoteEngine(cls.upstream_base)
        cls.hub = McpHub({"fake": {"command": sys.executable, "args": [str(FAKE_MCP)]}})
        cls.hub.start()
        cls.front_svc, cls.front_httpd, cls.base = make_server(cls.front_engine, cls.tok, hub=cls.hub)

    @classmethod
    def tearDownClass(cls):
        cls.front_httpd.shutdown()
        cls.front_httpd.server_close()
        cls.upstream_httpd.shutdown()
        cls.upstream_httpd.server_close()
        cls.hub.close()

    def test_the_mcp_call_is_skipped_and_the_own_call_passes_through(self):
        payloads = post_stream(self.base, "/v1/chat/completions",
                               {"messages": [{"role": "user", "content": "hi"}], "stream": True,
                                "strata_mcp": True,
                                "tools": [{"type": "function",
                                           "function": {"name": "own_tool", "parameters": {"type": "object",
                                                                                           "properties": {}}}}]})
        items = sse_items(payloads)
        mcp_events = [data["strata_mcp"] for _, data in items
                      if isinstance(data, dict) and isinstance(data.get("strata_mcp"), dict)]
        results = [e for e in mcp_events if e.get("event") == "result"]
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].get("skipped"))            # announced, never run: an own call shares the turn
        calls = [c for _, data in items if isinstance(data, dict)
                 for c in ((data["choices"][0]["delta"].get("tool_calls") or [])
                           if data.get("choices") and data["choices"][0].get("delta") else [])]
        names = [c["function"]["name"] for c in calls if c.get("function", {}).get("name")]
        self.assertIn("own_tool", names)                      # the client's tool passes through to be answered
        self.assertNotIn("fake__echo", names)                 # the MCP call is not handed to the client
        finishes = [data["choices"][0]["finish_reason"] for _, data in items if isinstance(data, dict)
                    and data.get("choices") and data["choices"][0]["finish_reason"]]
        self.assertEqual(finishes, ["tool_calls"])


class ScriptedHost:
    """A stand-in engine host.  It answers every generation request with the next round's SSE payloads (the last round
    repeats) and closes the connection.  There is no length (HTTP/1.0, as the real server), so a round without its end
    marker is what the front-end gets from a host whose process was killed."""

    def __init__(self, **health):
        self.rounds, self.asked = [], 0
        host = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                pass

            def answer(self, content_type, data):
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.answer("application/json", json.dumps({"status": "ok", "loaded": True, "model": "scripted",
                                                            "max_context": CTX, **health}).encode())

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                if self.path.endswith("/count_tokens"):
                    return self.answer("application/json", b'{"input_tokens": 100}')
                payloads = host.rounds[min(host.asked, len(host.rounds) - 1)]
                host.asked += 1
                self.answer("text/event-stream", b"".join(
                    b"data: " + (p if isinstance(p, str) else json.dumps(p)).encode() + b"\n\n" for p in payloads))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def script(self, *rounds):
        self.rounds, self.asked = rounds, 0


CHAT, MESSAGES, RESPONSES = "/v1/chat/completions", "/v1/messages", "/v1/responses"
ASK = {CHAT: {"messages": [{"role": "user", "content": "hi"}]},
       MESSAGES: {"max_tokens": 200, "messages": [{"role": "user", "content": "hi"}]},
       RESPONSES: {"input": "hi"}}


def chat_chunk(delta, finish=None, **more):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **more}


def chat_call(arguments, name="own_tool", index=0):
    return chat_chunk({"tool_calls": [{"index": index, "id": f"call_{index}", "type": "function",
                                       "function": {"name": name, "arguments": arguments}}]})


def message_events(*blocks, stop_reason=None, usage=None, **more):
    """A /v1/messages stream: a str is a text block, a dict's "call" is a tool_use block's argument text.  Every block
    is closed, as the real server closes one the output ended inside; without a stop_reason the stream is cut there."""
    out = [{"type": "message_start", "message": {"usage": {"input_tokens": 100}}}]
    for i, b in enumerate(blocks):
        text = isinstance(b, str)
        out += [{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""} if text else
                 {"type": "tool_use", "id": f"call_{i}", "name": "own_tool", "input": {}}},
                {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b} if text else
                 {"type": "input_json_delta", "partial_json": b["call"]}},
                {"type": "content_block_stop", "index": i}]
    if stop_reason is None:
        return out
    return out + [{"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                   "usage": {"output_tokens": 5, **(usage or {})}, **more}, {"type": "message_stop"}]


class ScriptedBase(unittest.TestCase):
    """One front-end in front of a ScriptedHost."""

    HEALTH: dict = {}
    hub = None

    @classmethod
    def setUpClass(cls):
        cls.host = ScriptedHost(**cls.HEALTH)
        cls.front_svc, cls.front_httpd, cls.base = make_server(RemoteEngine(cls.host.base), ByteTokenizer(),
                                                               hub=cls.hub)

    @classmethod
    def tearDownClass(cls):
        for httpd in (cls.front_httpd, cls.host.httpd):
            httpd.shutdown()
            httpd.server_close()


class CutStream(ScriptedBase):
    """The host's process dies in the middle of an answer: the connection closes and nothing else says so.  The client
    gets an error, as it does when a local engine dies, and never half an answer with a normal end (#3961)."""

    def both(self, path, *payloads):
        """The cut answer asked for whole and as a stream: the first one's error message, the second one's items."""
        self.host.script(payloads)
        status, body = post(self.base, path, ASK[path])
        self.assertEqual(status, 503, body)
        self.assertIn("without a finish reason", body["error"]["message"])
        self.assertNotIn("choices", body)
        return sse_items(post_stream(self.base, path, {**ASK[path], "stream": True}))

    def test_chat(self):
        items = self.both(CHAT, chat_chunk({"content": "Half an ans"}), '{"choices": [{"index": 0, "del')
        chunks = [data for _, data in items if isinstance(data, dict)]
        self.assertEqual(chunks[1]["choices"][0]["delta"]["content"], "Half an ans")      # what came is passed on
        self.assertIn("without a finish reason", chunks[-1]["error"]["message"])
        self.assertEqual([c for c in chunks if c.get("choices") and c["choices"][0]["finish_reason"]], [])
        self.assertEqual(items[-1], (None, "[DONE]"))

    def test_messages(self):
        names = [name for name, _ in self.both(MESSAGES, *message_events("Half an ans"))]
        self.assertEqual(names[-1], "error")
        self.assertNotIn("message_delta", names)
        self.assertNotIn("message_stop", names)

    def test_responses(self):
        items = self.both(RESPONSES, {"type": "response.output_text.delta", "delta": "Half an ans"})
        names = [name for name, _ in items]
        self.assertEqual(names[-1], "response.failed")
        self.assertNotIn("response.completed", names)
        self.assertIn("without a finish reason", items[-1][1]["response"]["error"]["message"])


class UnfinishedCall(ScriptedBase):
    """A call to the client's own tool that the model did not finish.  The host says so in the turn's end (chat,
    messages) or in the item's status (responses); a call whose arguments do not parse is not whole either."""

    def test_chat(self):
        def answer(finish, arguments):
            self.host.script([chat_call(arguments), chat_chunk({}, finish), "[DONE]"])
            choice = post(self.base, CHAT, ASK[CHAT])[1]["choices"][0]
            return choice["finish_reason"], [c["function"] for c in choice["message"].get("tool_calls") or []]
        for whole in ('{"q": 1}', ""):                        # "": a tool without parameters
            self.assertEqual(answer("tool_calls", whole),
                             ("tool_calls", [{"name": "own_tool", "arguments": whole}]))
        self.assertEqual(answer("stop", '{"q": "ha'), ("stop", []))
        # the host closes the JSON of a call it refused ("no readable parameter", #6032): only the finish says so
        self.assertEqual(answer("stop", "{}"), ("stop", [{"name": "own_tool", "arguments": "{}"}]))
        self.assertEqual(answer("length", '{"q": "ha'), ("length", []))
        self.assertEqual(answer("tool_calls", '{"q": "ha'), ("stop", []))

    def test_messages(self):
        def answer(stop_reason, arguments):
            self.host.script(message_events({"call": arguments}, stop_reason=stop_reason))
            return post(self.base, MESSAGES, ASK[MESSAGES])[1]["stop_reason"]
        self.assertEqual(answer("tool_use", '{"q": 1}'), "tool_use")
        self.assertEqual(answer("end_turn", '{"q": "ha'), "end_turn")
        self.assertEqual(answer("end_turn", "{}"), "end_turn")            # a call the host refused: its JSON is closed
        self.assertEqual(answer("max_tokens", '{"q": "ha'), "max_tokens")
        self.assertEqual(answer("tool_use", '{"q": "ha'), "end_turn")

    def test_responses(self):
        def answer(status, arguments):
            item = {"type": "function_call", "call_id": "call_0", "name": "own_tool"}
            self.host.script([{"type": "response.output_item.added", "output_index": 0, "item": item},
                              {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": arguments},
                              {"type": "response.output_item.done", "output_index": 0,
                               "item": {**item, "arguments": arguments, "status": status}},
                              {"type": "response.completed", "response": {}}])
            return [(i["type"], i["status"]) for i in post(self.base, RESPONSES, ASK[RESPONSES])[1]["output"]]
        self.assertEqual(answer("completed", '{"q": 1}'), [("function_call", "completed")])
        self.assertEqual(answer("incomplete", '{"q": "ha'), [("function_call", "incomplete")])
        self.assertEqual(answer("incomplete", "{}"), [("function_call", "incomplete")])
        self.assertEqual(answer("completed", '{"q": "ha'), [("function_call", "incomplete")])


class DelegatedCallItems(ScriptedBase):
    """A custom tool call, a client tool search and a namespaced function reach the front-end's client as a
    direct client gets them.  The host scripts what the real Assembler writes for the same Service events, so
    the test cannot drift from the real format; the front's items are compared against that Assembler's own
    output (the per-Assembler item id excluded: order, call ids and text must match)."""

    def round(self, req, *events):
        _, names, _ = request_tools(req)
        asm = Assembler(req, "scripted", 0, names, False)
        out = asm.start()
        for ev in events:
            out += asm.feed(ev)
        out += asm.finish({"finish": "stop", "completion_tokens": 5, "prompt_tokens": 100})
        self.host.script(out)
        body = post(self.base, RESPONSES, {**ASK[RESPONSES], **req})[1]
        return body, [{k: v for k, v in it.items() if k != "id"} for it in asm.response["output"]]

    def test_a_custom_tool_call(self):
        req = {"tools": [{"type": "custom", "name": "apply_patch", "description": "Edit files."}]}
        for text in ("*** Begin Patch\n*** Update File: a.txt\n@@\n-old\n+new\n*** End Patch",
                     '{"input": "x"}', "[1, 2]"):          # a patch that is valid JSON stays text
            whole = json.dumps({"input": text}, ensure_ascii=False)
            call = lambda args, id: ToolCall(name="apply_patch", arguments=args, id=id)
            events = [Event("tool_start", call=call({}, "call_1")),
                      Event("tool_args", text=whole[:10], call=call({}, "call_1")),
                      Event("tool_args", text=whole[10:], call=call({}, "call_1")),   # held: input goes whole, at the end
                      Event("tool_call", call=call({"input": text}, "call_1"))]
            body, want = self.round(req, *events)
            self.assertEqual([{k: v for k, v in it.items() if k != "id"} for it in body["output"]], want)
            item = body["output"][0]
            self.assertEqual((item["type"], item["name"], item["status"]),
                             ("custom_tool_call", "apply_patch", "completed"))
            self.assertEqual(item["input"], text)          # the text, not an unpacked value

    def test_a_tool_search_call(self):
        req = {"tools": [{"type": "tool_search", "execution": "client"}]}
        call = lambda args, id: ToolCall(name="tool_search", arguments=args, id=id)
        events = [Event("tool_start", call=call({}, "call_2")),
                  Event("tool_args", text='{"query": ', call=call({}, "call_2")),
                  Event("tool_args", text='"read a file"}', call=call({}, "call_2")),   # held
                  Event("tool_call", call=call({"query": "read a file"}, "call_2"))]
        body, want = self.round(req, *events)
        self.assertEqual([{k: v for k, v in it.items() if k != "id"} for it in body["output"]], want)
        item = body["output"][0]
        self.assertEqual((item["type"], item["execution"], item["status"]),
                         ("tool_search_call", "client", "completed"))
        self.assertEqual(item["arguments"], {"query": "read a file"})   # an object, not a JSON string

    def test_a_namespaced_function_call(self):
        req = {"tools": [{"type": "namespace", "name": "mcp__fs", "description": "Files.",
                          "tools": [{"type": "function", "name": "read", "description": "Read a file.",
                                     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]}]}
        call = lambda args, id: ToolCall(name="mcp__fs.read", arguments=args, id=id)
        events = [Event("tool_start", call=call({}, "call_3")),
                  Event("tool_args", text='{"path": ', call=call({}, "call_3")),
                  Event("tool_args", text='"a.txt"}', call=call({}, "call_3")),
                  Event("tool_call", call=call({"path": "a.txt"}, "call_3"))]
        body, want = self.round(req, *events)
        self.assertEqual([{k: v for k, v in it.items() if k != "id"} for it in body["output"]], want)
        item = body["output"][0]
        self.assertEqual((item["type"], item["name"], item["namespace"], item["status"]),
                         ("function_call", "read", "mcp__fs", "completed"))
        self.assertEqual(item["arguments"], '{"path": "a.txt"}')

    def test_a_turn_of_text_then_a_custom_call_then_a_function_call(self):
        req = {"tools": [{"type": "custom", "name": "apply_patch"},
                         {"type": "function", "name": "own_tool",
                          "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]}
        call = lambda name, args, id: ToolCall(name=name, arguments=args, id=id)
        events = [Event("content", "Some words."),
                  Event("tool_start", call=call("apply_patch", {}, "call_1")),
                  Event("tool_args", text='{"input": ', call=call("apply_patch", {}, "call_1")),
                  Event("tool_args", text='"x"}', call=call("apply_patch", {}, "call_1")),   # held
                  Event("tool_call", call=call("apply_patch", {"input": "x"}, "call_1")),
                  Event("tool_start", call=call("own_tool", {}, "call_2")),
                  Event("tool_args", text='{"q": ', call=call("own_tool", {}, "call_2")),
                  Event("tool_args", text='"ha"}', call=call("own_tool", {}, "call_2")),
                  Event("tool_call", call=call("own_tool", {"q": "ha"}, "call_2"))]
        body, want = self.round(req, *events)
        self.assertEqual([{k: v for k, v in it.items() if k != "id"} for it in body["output"]], want)
        self.assertEqual([(it["type"], it.get("call_id")) for it in body["output"]],
                         [("message", None), ("custom_tool_call", "call_1"), ("function_call", "call_2")])
        self.assertEqual(body["output"][0]["content"][0]["text"], "Some words.")

    def test_an_incomplete_custom_call_is_not_passed_on(self):
        req = {"tools": [{"type": "custom", "name": "apply_patch"}]}
        _, names, _ = request_tools(req)
        asm = Assembler(req, "scripted", 0, names, False)
        start = ToolCall(name="apply_patch", arguments={}, id="call_1")
        out = asm.start() + asm.feed(Event("tool_start", call=start)) \
            + asm.finish({"finish": "length", "completion_tokens": 5, "prompt_tokens": 100})
        self.host.script(out)
        body = post(self.base, RESPONSES, {**ASK[RESPONSES], **req})[1]
        self.assertEqual([(i["type"], i["status"]) for i in body["output"]], [("custom_tool_call", "incomplete")])
        self.assertEqual(body["output"][0]["input"], "")

    def test_a_custom_call_streams_as_a_direct_client_sees_it(self):
        req = {"tools": [{"type": "custom", "name": "apply_patch"}]}
        patch = "*** Begin Patch\n*** Update File: a.txt\n@@\n-old\n+new\n*** End Patch"
        _, names, _ = request_tools(req)
        asm = Assembler(req, "scripted", 0, names, False)
        out = asm.start()
        out += asm.feed(Event("tool_start", call=ToolCall(name="apply_patch", arguments={}, id="call_1")))
        out += asm.feed(Event("tool_call", call=ToolCall(name="apply_patch", arguments={"input": patch}, id="call_1")))
        out += asm.finish({"finish": "stop", "completion_tokens": 5, "prompt_tokens": 100})
        self.host.script(out)
        front = sse_items(post_stream(self.base, RESPONSES, {**ASK[RESPONSES], "stream": True, **req}))
        self.assertEqual([name for name, _ in front], [e["type"] for e in out])
        deltas = [e for name, e in front if name == "response.custom_tool_call_input.delta"]
        self.assertEqual([d["delta"] for d in deltas], [patch])   # the input once, whole, at its end

    def test_a_foreign_function_call_keeps_its_name(self):
        self.assertEqual(_call_name({"type": "function_call", "name": "own_tool"}), "own_tool")
        self.assertEqual(_call_name({"type": "function_call", "name": "own_tool", "namespace": None}), "own_tool")
        self.assertEqual(_call_name({"type": "function_call", "name": "read", "namespace": "mcp__fs"}),
                         "mcp__fs.read")
        self.assertEqual(_call_name({"type": "tool_search_call"}), "tool_search")


class UnfinishedMcpCall(ScriptedBase):
    """An MCP call the model did not finish is never run, above all not with no arguments: the tool runs with the
    user's rights."""

    @classmethod
    def setUpClass(cls):
        cls.hub = McpHub({"fake": {"command": sys.executable, "args": [str(FAKE_MCP)]}})
        cls.hub.start()
        cls.ran = []
        run = cls.hub.call

        def call(name, arguments, cancel=None):
            cls.ran.append((name, arguments))
            return run(name, arguments, cancel)
        cls.hub.call = call
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls.hub.close()

    def ask(self, base):
        """One MCP request: the tool events, the finish reasons and the errors the client got."""
        self.ran.clear()
        payloads = post_stream(base, CHAT, {**ASK[CHAT], "stream": True, "strata_mcp": True})
        chunks = [data for _, data in sse_items(payloads) if isinstance(data, dict)]
        finishes = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices")]
        return ([c["strata_mcp"] for c in chunks if c.get("strata_mcp")], [f for f in finishes if f],
                [c["error"]["message"] for c in chunks if c.get("error")])

    def answer(self, *payloads):
        self.host.script(payloads, [chat_chunk({"content": "The answer."}, "stop"), "[DONE]"])
        return self.ask(self.base)

    def test_a_whole_call_runs(self):                         # so the empty lists below are not empty checks
        events, finishes, _ = self.answer(chat_call('{"text": "hi"}', "fake__echo"), chat_chunk({}, "tool_calls"),
                                          "[DONE]")
        self.assertEqual(self.ran, [("fake__echo", {"text": "hi"})])
        self.assertEqual([e["event"] for e in events], ["start", "call", "result"])
        self.assertEqual((finishes, self.host.asked), (["stop"], 2))

    def test_a_turn_that_ends_inside_the_call(self):
        # "" and "{}": cut before the first argument, and a call the host refused; both parse, and neither may run
        for finish, arguments in (("stop", '{"text": "mu'), ("length", '{"text": "mu'), ("stop", ""), ("stop", "{}")):
            events, finishes, _ = self.answer(chat_call(arguments, "fake__echo"), chat_chunk({}, finish), "[DONE]")
            self.assertEqual(self.ran, [], (finish, arguments))
            self.assertEqual([(e["event"], e.get("skipped")) for e in events], [("start", None), ("result", True)])
            self.assertEqual((finishes, self.host.asked), ([finish], 1))

    def test_arguments_that_do_not_parse(self):
        broken = chat_call('{"text": "mu', "fake__echo")
        events, finishes, _ = self.answer(broken, chat_chunk({}, "tool_calls"), "[DONE]")
        self.assertEqual(self.ran, [])
        self.assertTrue(events[-1]["skipped"])
        self.assertEqual((finishes, self.host.asked), (["stop"], 1))
        # beside a whole call, only the whole one runs
        events, _, _ = self.answer(broken, chat_call('{"text": "hi"}', "fake__echo", index=1),
                                   chat_chunk({}, "tool_calls"), "[DONE]")
        self.assertEqual(self.ran, [("fake__echo", {"text": "hi"})])
        self.assertEqual([e["id"] for e in events if e.get("skipped")], ["call_0"])

    def test_a_stream_cut_inside_the_call(self):
        _, finishes, errors = self.answer(chat_call('{"text": "mu', "fake__echo"))
        self.assertEqual((self.ran, finishes, self.host.asked), ([], [], 1))      # and the dead host is not asked again
        self.assertEqual(len(errors), 1)

    def test_a_real_host_whose_model_stops_inside_the_call(self):
        tok, whole = ByteTokenizer(), tool_call_script("fake__echo", text="must not run")
        _, host, host_base = make_server(RecordingMock(tok, whole[:whole.index(" run")], max_context=CTX), tok)
        _, front, base = make_server(RemoteEngine(host_base), tok, hub=self.hub)
        try:
            _, finishes, errors = self.ask(base)
        finally:
            for httpd in (front, host):
                httpd.shutdown()
                httpd.server_close()
        self.assertEqual((self.ran, finishes, errors), ([], ["stop"], []))


class PassedOn(ScriptedBase):
    """What the host reports beside the text reaches the front-end's client under the same names."""

    HEALTH = {"images": True, "family": "qwen4"}
    FLAGS = {"strata_rejected_tool_calls": [{"name": "nope", "reason": "undeclared"}],
             "strata_unread_tool_markup": {"reason": "cut_off", "chars": 0}}

    def answers(self):
        """One answer per route: 100 prompt tokens, 80 of them cached, and both tool-call markers."""
        return {CHAT: [chat_chunk({"content": "Hi."}), chat_chunk({}, "stop", **self.FLAGS),
                       {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 5,
                                                 "prompt_tokens_details": {"cached_tokens": 80}}}, "[DONE]"],
                MESSAGES: message_events("Hi.", stop_reason="end_turn", usage={
                    "input_tokens": 1, "cache_creation_input_tokens": 19, "cache_read_input_tokens": 80}, **self.FLAGS),
                RESPONSES: [{"type": "response.output_text.delta", "delta": "Hi."},
                            {"type": "response.completed", "response": {**self.FLAGS, "usage": {
                                "input_tokens": 100, "input_tokens_details": {"cached_tokens": 80},
                                "output_tokens": 5}}}]}

    def test_cached_tokens_and_markers(self):
        for path, payloads in self.answers().items():
            with self.subTest(path=path):
                self.host.script(payloads)
                events = [data for _, data in sse_items(post_stream(self.base, path, {**ASK[path], "stream": True}))
                          if isinstance(data, dict)]
                if path == CHAT:
                    last = events[-1]
                    cached = last["usage"]["prompt_tokens_details"]["cached_tokens"]
                elif path == MESSAGES:
                    last = events[-2]
                    cached = last["usage"]["cache_read_input_tokens"]
                    self.assertEqual(last["usage"]["cache_creation_input_tokens"], 19)     # not the whole prompt
                else:
                    last = events[-1]["response"]
                    cached = last["usage"]["input_tokens_details"]["cached_tokens"]
                self.assertEqual(cached, 80)
                self.assertEqual({k: last.get(k) for k in self.FLAGS}, self.FLAGS)

    def test_the_monitor_knows_the_cached_tokens(self):
        for path, payloads in self.answers().items():
            with self.subTest(path=path):
                self.host.script(payloads)
                post_stream(self.base, path, {**ASK[path], "stream": True})
                self.assertEqual(last_record(self.front_svc)["reused"], 80)

    def test_health_and_status_say_the_host_reads_pictures(self):
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            health = json.loads(r.read())
        self.assertEqual((health["images"], health["family"]), (True, "qwen4"))
        with urllib.request.urlopen(self.base + "/v1/status", timeout=10) as r:
            self.assertTrue(json.loads(r.read())["vision"]["enabled"])


def timed(prompt_n, prompt_ms, predicted_n, predicted_ms, **more):
    """The host's `timings` of one round, in llama.cpp's names."""
    return {"prompt_n": prompt_n, "prompt_ms": prompt_ms, "predicted_n": predicted_n, "predicted_ms": predicted_ms, **more}


def last_record(svc):
    """The newest finished request, as the Monitor gets it."""
    with svc.status_lock:
        return dict(svc.history[-1])


class TheMonitorsNumbers(ScriptedBase):
    """The front-end's Monitor shows how fast the host read and wrote, by the host's own clock."""

    CALL = {"choices": [{"index": 0, "finish_reason": None, "delta": {"tool_calls": [
        {"index": 0, "id": "call_0", "type": "function",
         "function": {"name": "fake__echo", "arguments": '{"text": "hi"}'}}]}}]}

    @staticmethod
    def one_round(*chunks, prompt=100, cached=80, made=5, timings=None):
        return [*chunks, {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": made,
                                                   "prompt_tokens_details": {"cached_tokens": cached}},
                          **({"timings": timings} if timings is not None else {})}, "[DONE]"]

    def answer(self, **numbers):
        return self.one_round(chat_chunk({"content": "Hi."}), chat_chunk({}, "stop"), **numbers)

    def call(self, **numbers):
        return self.one_round(self.CALL, chat_chunk({}, "tool_calls"), **numbers)

    def ask(self, *rounds, path=CHAT, **more):
        """The record of one request and what it added to the totals."""
        self.host.script(*rounds)
        with self.front_svc.status_lock:
            before = dict(self.front_svc.totals)
        post_stream(self.base, path, {**ASK[path], "stream": True, **more})
        with self.front_svc.status_lock:
            after = dict(self.front_svc.totals)
        return last_record(self.front_svc), {k: after[k] - before[k] for k in (
            "requests", "prompt_tokens", "reused", "output_tokens", "prompt_ms", "decode_ms")}

    def speeds(self, record):
        return record["prompt_ms"], record["decode_ms"], record["decode_tok_s"]

    def test_one_answer(self):
        record, added = self.ask(self.answer(timings=timed(20, 100.0, 5, 50.0)))
        self.assertEqual((record["prompt_tokens"], record["reused"], record["output_tokens"]), (100, 80, 5))
        self.assertEqual(self.speeds(record), (100.0, 50.0, 100.0))
        # no times in the totals: another API's answer adds tokens without a time, and the run's average would be wrong
        self.assertEqual(added, {"requests": 1, "prompt_tokens": 100, "reused": 80, "output_tokens": 5, "prompt_ms": 0,
                                 "decode_ms": 0})

    def test_a_host_that_does_not_say(self):
        for bad in (None, "fast", {"prompt_n": "20", "prompt_ms": None}, timed(True, -1, None, "x"),
                    timed(20, float("inf"), 5, float("nan"))):
            with self.subTest(timings=bad):
                record, _ = self.ask(self.answer(timings=bad))
                self.assertEqual((record["reused"], *self.speeds(record)), (80, None, None, None))

    def test_a_responses_answer(self):
        for kind in ("response.completed", "response.incomplete"):
            with self.subTest(kind=kind):
                record, _ = self.ask([{"type": "response.output_text.delta", "delta": "Hi."},
                                      {"type": kind, "timings": timed(20, 100.0, 5, 50.0), "response": {"usage": {
                                          "input_tokens": 100, "input_tokens_details": {"cached_tokens": 80},
                                          "output_tokens": 5}}}], path=RESPONSES)
                self.assertEqual((record["reused"], *self.speeds(record)), (80, 100.0, 50.0, 100.0))

    def with_tools(self, *rounds):
        hub = McpHub({"fake": {"command": sys.executable, "args": [str(FAKE_MCP)]}})
        hub.start()
        try:
            with mock.patch.object(self.front_svc, "mcp", hub):
                record, _ = self.ask(*rounds, strata_mcp=True)
        finally:
            hub.close()
        self.assertEqual(self.host.asked, len(rounds))
        return record

    def test_tool_rounds(self):
        """The prompt, its cached tokens and its time are the last round's, so they fit together also when the host read
        the whole chat again; the writing is all rounds'."""
        record = self.with_tools(self.call(prompt=1000, cached=0, made=30, timings=timed(1000, 500.0, 30, 500.0)),
                                 self.answer(prompt=900, cached=0, made=20, timings=timed(900, 450.0, 20, 500.0)))
        self.assertEqual((record["prompt_tokens"], record["reused"], record["output_tokens"]), (900, 0, 50))
        self.assertEqual(self.speeds(record), (450.0, 1000.0, 50.0))

    def test_a_round_without_times(self):
        first, last = timed(1000, 500.0, 30, 500.0), timed(100, 50.0, 20, 500.0)
        record = self.with_tools(self.call(timings=None), self.answer(timings=last))
        self.assertEqual(self.speeds(record), (50.0, None, None))
        record = self.with_tools(self.call(timings=first), self.answer(timings=None))
        self.assertEqual(self.speeds(record), (None, None, None))

    def test_stopped_while_a_tool_runs(self):
        cancel = threading.Event()

        def stopped(*_):
            cancel.set()
            raise McpCancelled()

        hub = mock.Mock(settings={"max_rounds": 5}, call=stopped, **{"routes.return_value": {}})
        self.host.script(self.call(timings=timed(20, 100.0, 5, 50.0)))
        with mock.patch.object(self.front_svc, "mcp", hub):
            run = remote_openai(self.front_svc, dict(ASK[CHAT]), [], {"fake__echo"}, cancel)
            events = list(accounted(self.front_svc, run, cancel))
        self.assertEqual((events[-1][0], events[-1][1]["finish"]), ("done", "cancel"))
        self.assertNotIn("round_timings", events[-1][1])              # for the Monitor alone
        record = last_record(self.front_svc)
        self.assertEqual((record["reused"], *self.speeds(record)), (80, 100.0, 50.0, 100.0))


class CliPlan(unittest.TestCase):
    """strata serve --engine remote --plan: the URL rides in the plan, the key never does."""

    def test_plan_carries_the_url_and_not_the_key(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            cfg = Path(temp) / "remote-model.json"
            cfg.write_text(json.dumps({"exe": "echo", "args": [], "model_name": "remote-model",
                                       "tokenizer": "pack/full/tokenizer",
                                       "remote_url": "http://chudmax-engine:8080"}), encoding="utf-8")
            done = subprocess.run([sys.executable, str(ROOT / "strata.py"), "serve", "--profile", str(cfg),
                                   "--engine", "remote", "--engine-url", "http://chudmax-engine:8080",
                                   "--engine-api-key", "secret-plan-key", "--plan", "--output", "json"],
                                  capture_output=True, text=True, timeout=60, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        plan = json.loads(done.stdout)["plan"]
        argv = plan["server_argv"]
        self.assertIn("--engine", argv)
        self.assertIn("remote", argv)
        self.assertIn("--engine-url", argv)
        self.assertIn("http://chudmax-engine:8080", argv)
        self.assertNotIn("secret-plan-key", done.stdout)      # the bearer token rides in the environment

    def test_plan_redacts_userinfo_in_the_url(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            cfg = Path(temp) / "remote-model.json"
            cfg.write_text(json.dumps({"exe": "echo", "args": [], "model_name": "remote-model",
                                       "tokenizer": "pack/full/tokenizer",
                                       "remote_url": "http://chudmax-engine:8080"}), encoding="utf-8")
            done = subprocess.run([sys.executable, str(ROOT / "strata.py"), "serve", "--profile", str(cfg),
                                   "--engine", "remote",
                                   "--engine-url", "http://key-user:secret-plan-key@chudmax-engine:8080",
                                   "--plan", "--output", "json"],
                                  capture_output=True, text=True, timeout=60, cwd=str(ROOT))
        self.assertEqual(done.returncode, 0, done.stderr)
        plan = json.loads(done.stdout)["plan"]
        self.assertIn("http://chudmax-engine:8080", plan["server_argv"])   # the address, without the userinfo
        self.assertNotIn("secret-plan-key", done.stdout)      # a key in the address is never printed


class LaunchFlags(unittest.TestCase):
    """--engine remote validates its URL and refuses the engine host's knobs."""

    def run_server(self, *flags):
        return subprocess.run([sys.executable, str(SERVER), "--engine", "remote", "--host", "127.0.0.1",
                               "--port", str(dead_port()), *flags],
                              capture_output=True, text=True, timeout=60, cwd=str(ROOT))

    def test_missing_url_is_refused(self):
        done = self.run_server()
        self.assertEqual(done.returncode, 2)
        self.assertIn("--engine-url", done.stderr)

    def test_a_non_http_url_is_refused(self):
        done = self.run_server("--engine-url", "ftp://example-host:8080")
        self.assertEqual(done.returncode, 2)
        self.assertIn("http://", done.stderr)

    def test_the_engine_hosts_flags_are_refused(self):
        done = self.run_server("--engine-url", "http://127.0.0.1:8080", "--parallel", "2")
        self.assertEqual(done.returncode, 2)
        self.assertIn("--parallel", done.stderr)

    def test_the_output_filter_flag_is_refused(self):
        # --opencc: the delegated routes never pass through this server's filter, so the flag is the engine host's
        done = self.run_server("--engine-url", "http://127.0.0.1:8080", "--opencc", "s2t")
        self.assertEqual(done.returncode, 2)
        self.assertIn("--opencc belongs to the engine host", done.stderr)   # (the usage text alone names every flag)

    def test_a_filter_from_the_config_or_the_environment_is_said_to_be_off(self):
        # "opencc" in a config or $STRATA_OPENCC, set for a local start, does not stop the front-end (no config key
        # does): the start goes on, prints no "OpenCC output filter · <spec>" banner and says the filter is not
        # applied.  The config's bad "think_eos_ban" ends the start a few lines after that step (exit 1), so the
        # test leaves nothing serving.
        import tempfile
        for where in ("config", "environment"):
            with self.subTest(where=where), tempfile.TemporaryDirectory() as temp:
                cfg = Path(temp) / "remote-model.json"
                cfg.write_text(json.dumps({"tokenizer": "pack/full/tokenizer",
                                           "remote_url": f"http://127.0.0.1:{dead_port()}",
                                           **({"opencc": "s2t"} if where == "config" else {}),
                                           "think_eos_ban": "stop here"}), encoding="utf-8")
                env = {k: v for k, v in os.environ.items() if k != "STRATA_OPENCC"}
                if where == "environment":
                    env["STRATA_OPENCC"] = "s2t"
                done = subprocess.run([sys.executable, str(SERVER), "--engine", "remote", "--config", str(cfg),
                                       "--host", "127.0.0.1", "--port", str(dead_port())],
                                      capture_output=True, text=True, timeout=60, cwd=str(ROOT), env=env)
                self.assertEqual(done.returncode, 1, done.stderr)
                self.assertIn("think_eos_ban", done.stderr)           # the start got past the filter step
                self.assertIn("OpenCC output filter (s2t) is not applied", done.stdout)
                self.assertNotIn("OpenCC output filter ·", done.stdout)

    def test_the_config_remote_url_is_accepted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            cfg = Path(temp) / "remote-model.json"
            cfg.write_text(json.dumps({"tokenizer": "pack/full/tokenizer",
                                       "remote_url": "http://chudmax-engine:8080"}), encoding="utf-8")
            done = subprocess.run([sys.executable, str(SERVER), "--engine", "remote", "--config", str(cfg),
                                   "--host", "127.0.0.1", "--port", str(dead_port()), "--parallel", "2"],
                                  capture_output=True, text=True, timeout=60, cwd=str(ROOT))
        # --parallel is refused AFTER the URL resolved from the config: the config fallback works
        self.assertEqual(done.returncode, 2)
        self.assertIn("--parallel", done.stderr)

    def test_redact_strips_userinfo(self):
        self.assertEqual(redact("http://chudmax-engine:8080"), "http://chudmax-engine:8080")
        self.assertEqual(redact("http://user:secret@chudmax-engine:8080/v1"), "http://chudmax-engine:8080/v1")
        self.assertEqual(redact("http://user:se@cret@chudmax-engine:8080/v1"), "http://chudmax-engine:8080/v1")

    def test_no_rfc1918_addresses_in_the_new_sources(self):
        pattern = re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+\b")
        for path in (ROOT / "serve" / "remote.py", Path(__file__)):
            self.assertIsNone(pattern.search(path.read_text(encoding="utf-8")), f"RFC1918 literal in {path.name}")


class BuiltInToolsHearOfTheEngine(unittest.TestCase):
    """The server's own start hands the engine's address and key to the built-in Strata tools (serve/mcp.py builtin_strata_server)."""

    def started_with(self, *argv, config=None):
        from serve import server as S
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ):
            os.environ.pop("STRATA_API_KEY", None)
            if config is not None:
                path = Path(d) / "strata-test.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                argv = ("--config", str(path), *argv)
            with mock.patch.object(S, "builtin_strata_server", side_effect=SystemExit) as start, self.assertRaises(SystemExit):
                S._main([*argv, "--port", "0"])
        return start.call_args.kwargs

    def test_a_front_end_names_its_engine_without_what_stands_before_the_at_sign(self):
        kw = self.started_with("--engine", "remote", "--engine-url", "http://user:secret@engine.example:8080", "--engine-api-key", "sk-e")
        self.assertEqual((kw["engine_url"], kw["engine_key"]), ("http://engine.example:8080", "sk-e"))

    def test_any_other_start_names_none(self):
        self.assertIsNone(self.started_with("--engine", "mock")["engine_url"])

    def test_the_tools_get_one_key_that_the_server_accepts(self):
        """A server can have several keys, a request carries one: with all of them in one header the tools got 401 from their own server."""
        def key(*argv, **config):
            return self.started_with("--engine", "mock", *argv, config=config)["api_key"]
        self.assertEqual(key("--api-key", "sk-1"), "sk-1")
        self.assertEqual(key("--api-key", "sk-1, sk-2"), "sk-1")
        self.assertEqual(key(api_key=["sk,1", "sk-2"]), "sk,1")
        limits = {" sk-3": {"max_concurrent": 1}, "sk-4": None}      # keys with limits of their own ("api_keys") are accepted too
        self.assertEqual(key(api_keys=limits), "sk-3")
        self.assertEqual(key(api_key="sk-1", api_keys=limits), "sk-1")
        for none in ({}, {"api_key": "none"}, {"api_keys": {}}, {"api_keys": 5}, {"api_keys": "sk-3"}):    # the last two stop the start later
            self.assertFalse(key(**none), none)


if __name__ == "__main__":
    unittest.main()
