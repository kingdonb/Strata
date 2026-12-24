"""serve/test_muse_history_as_written.py - Muse Glimmer's next prompt starts with the chat the engine already holds.

The engine keeps one chat and goes on from the first token that differs.  Its window gives about 250 tokens of slack: when
the first difference lies further back than that, it reads the whole chat again (on an RTX 5060 Ti 16 GB 10 s at 15,000 tokens,
4 minutes at 200,000).  Two things made a difference that nobody meant:

- Glimmer sometimes ends its thinking with a blank line.  The server kept the thinking trimmed, and the template writes it as it is.
- When the thinking budget is spent, the server closes the thinking itself.  It left out the `<|start|>assistant` that the model
  and the template write before the next channel.

Mock engine, no GPU, no model.

    python -m pytest serve/test_muse_history_as_written.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import frontend  # noqa: E402
from serve import test_mcp_result_names as loop  # noqa: E402  (its engine, its stand-in for Glimmer's template, the fake MCP server)
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpHub  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402

THOUGHTS = {"a blank line at the end": "Let me see.\n\n", "a blank line at the start": "\n\nLet me see.", "no blank line": "Let me see.",
            "nothing but a blank line": "\n\n"}
TOOLS = [{"type": "function", "function": {"name": "fake__echo", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}}]
ASK, MORE = {"role": "user", "content": "check it"}, {"role": "user", "content": "are you sure?"}


class Engine(loop.Engine):
    muse_engine = True


class MuseHistoryAsWritten(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hub = McpHub({"fake": {"command": sys.executable, "args": [str(ROOT / "serve" / "mcp_fake_server.py")]}}, {"timeout_s": 10, "max_rounds": 8})
        cls.addClassCleanup(cls.hub.close)
        cls.hub.start(wait=True)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.template = Path(tmp.name) / "chat_template.jinja"
        cls.template.write_text(loop.GLIMMER_LIKE, encoding="utf-8")

    def server(self, *replies):
        """A server whose model writes these replies, one per request to the engine: (a function that asks, the engine)."""
        tok = ByteTokenizer()
        engine = Engine(tok, list(replies), max_context=16384)
        svc = Service(engine, tok, ChatTemplate(self.template))
        svc.mcp = self.hub
        svc.set_family("muse")
        httpd = serve(svc, port=0)
        self.addCleanup(frontend.use_family, None)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def ask(*messages, **more):
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps({"model": "m", "messages": messages, "stream": True, **more}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                chunks = [json.loads(line[6:]) for line in r.read().decode().splitlines() if line.startswith("data: {")]
            self.assertEqual([c["error"] for c in chunks if "error" in c], [])
            return chunks
        return ask, engine

    def goes_on(self, engine, held):
        """The newest prompt starts with everything in `held`."""
        self.assertEqual(engine.prompts[-1][:len(held)], held)

    def test_the_question_after_an_answer(self):
        for name, thought in THOUGHTS.items():
            with self.subTest(thinking=name):
                reply = loop.muse_reply(thought, answer="It is fine.")
                ask, engine = self.server(reply, loop.muse_reply("again", answer="Yes."))
                ask(ASK)
                held = engine.prompts[-1] + reply
                ask(ASK, {"role": "assistant", "content": "It is fine."}, MORE)      # a client that does not send the thinking
                self.goes_on(engine, held)

    def test_the_result_of_a_clients_own_tool(self):
        for name, thought in THOUGHTS.items():
            with self.subTest(thinking=name):
                reply = loop.muse_reply(thought, [loop.ONE], says="I look.")
                ask, engine = self.server(reply, loop.muse_reply("again", answer="Yes."))
                ask(ASK, tools=TOOLS)
                held = engine.prompts[-1] + reply
                call = {"id": "c1", "type": "function", "function": {"name": "fake__echo", "arguments": '{"text":"one"}'}}
                ask(ASK, {"role": "assistant", "content": "I look.", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "one"}, tools=TOOLS)
                self.goes_on(engine, held)

    def test_the_web_pages_tool_loop_and_the_question_after_it(self):
        for name, thought in THOUGHTS.items():
            with self.subTest(thinking=name):
                first, second, third = (thought.replace("me", who) for who in ("me", "us", "them"))       # each round its own thinking
                replies = [loop.muse_reply(first, [loop.SUM]), loop.muse_reply(second, [loop.ONE]), loop.muse_reply(third, answer="It is fine.")]
                ask, engine = self.server(*replies, loop.muse_reply("again", answer="Yes."))
                chunks = ask(ASK, strata_mcp=True)
                self.assertEqual(len(engine.prompts), 3)
                for n in (1, 2):
                    self.assertTrue(engine.prompts[n].startswith(engine.prompts[n - 1] + replies[n - 1]), f"round {n}")
                if loop.NODE:                                    # the page's own code builds the history
                    held = engine.prompts[-1] + replies[-1]
                    ask(ASK, *loop.ToolResultNames.page_history(chunks), MORE, strata_mcp=True)
                    self.goes_on(engine, held)

    def test_the_question_after_a_spent_thinking_budget(self):
        ask, engine = self.server(" to=self<|message|>" + "I think. " * 40, "It is fine.<|eot|>", loop.muse_reply("again", answer="Yes."))
        chunks = ask(ASK, reasoning_budget_tokens=50, max_tokens=2000)
        text = {k: "".join(c["choices"][0]["delta"].get(k) or "" for c in chunks if c.get("choices")) for k in ("content", "reasoning_content")}
        self.assertEqual(text["content"], "It is fine.")
        self.assertTrue(text["reasoning_content"].startswith("I think. "))
        self.assertEqual(len(engine.prompts), 2)                 # the server closed the thinking and let the model answer
        self.assertTrue(engine.prompts[1].endswith("<|eom|><|start|>assistant to=user<|message|>"))
        held = engine.prompts[1] + "It is fine.<|eot|>"
        ask(ASK, {"role": "assistant", "content": "It is fine."}, MORE)
        self.goes_on(engine, held)


if __name__ == "__main__":
    unittest.main()
