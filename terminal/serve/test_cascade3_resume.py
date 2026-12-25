"""Cascade-3's prefix-cache hits reach the API: the RESUME line and the DONE's appended fields.

The fake engine is a bare StrataEngine with its serve lines canned into `lines` (the shape
test_server.py's LiveRate tests use to drive the real generate() loop): RESUME 100, a PP line,
one T line, then the DONE. On a hit the DONE carries the family's appended fields
(`... stop 0 0 100`); on a miss it is the old short line, with no RESUME. Through the real
Service and HTTP path (the same `_run` -> `request_stats` -> `request_timings` chain the API
answers come from), the hit reports `prompt_tokens_details.cached_tokens = 100` and
`timings.prompt_n = prompt_tokens - 100`; the miss keeps `cached_tokens = 0`.
"""
from __future__ import annotations

import io
import json
import queue
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import ChatTemplate                                # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve   # noqa: E402

ROOT = Path(__file__).resolve().parent


def _engine(lines: list[str]):
    engine = StrataEngine.__new__(StrataEngine)
    engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)   # alive() asks it (#208)
    engine.lines = queue.Queue()
    engine.can_stop = False
    engine.max_context = 262144
    for line in lines:
        engine.lines.put(line)
    return engine


def _chat(engine) -> dict:
    svc = Service(engine, ByteTokenizer(), ChatTemplate(ROOT / "chat_template.jinja"))
    httpd = serve(svc, port=0)
    base = "http://127.0.0.1:%d" % httpd.server_address[1]
    body = json.dumps({"model": "cascade-3",
                       "messages": [{"role": "user", "content": "word " * 300}],
                       "max_tokens": 4}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    finally:
        httpd.shutdown()        # first: a closed socket under a running serve_forever() spins, and slows every test after this one
        httpd.server_close()


def test_hit_reports_cached_tokens():
    answer = _chat(_engine(["RESUME 100", "PP 200 200 10.0 10.0", "T 111",
                            "DONE 4 200 40.0 30.0 stop 0 0 100"]))
    usage, timings = answer["usage"], answer["timings"]
    assert usage["prompt_tokens"] > 100
    assert usage["prompt_tokens_details"]["cached_tokens"] == 100
    assert timings["cache_n"] == 100
    assert timings["prompt_n"] == usage["prompt_tokens"] - 100


def test_miss_keeps_zero():
    answer = _chat(_engine(["PP 200 200 10.0 10.0", "T 111", "DONE 4 200 40.0 30.0 stop"]))
    usage, timings = answer["usage"], answer["timings"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0
    assert timings["cache_n"] == 0
    assert timings["prompt_n"] == usage["prompt_tokens"]
