"""serve/test_nemochonk_tool_limit.py - NemoChonk keeps the chat's own system prompt when the web app's tool rounds run out.

At the limit server.run_with_mcp adds a system message ("No tools are available for this final reply ...") behind the
chat's own.  NemoChonk's template writes one system prompt, the last it finds, so the last answer was written without the
person's instructions.

Mock engine and fake MCP server: no GPU, no model.

    python -m pytest terminal/serve/test_nemochonk_tool_limit.py
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import frontend  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpHub  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

TEMPLATE = ROOT / "tests" / "data" / "nemochonk" / "chat_template.jinja"
CALL = '[THINK]I look.[/THINK][TOOL_CALLS]fake__echo[ARGS]{"text": "one"}'
NOTE = "No tools are available for this final reply"


class Engine(MockEngine):
    """The mock engine, with every prompt it was given."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompts = []

    def generate(self, ids, *args, **kwargs):
        self.prompts.append(bytes(t for t in ids if t < 256).decode("utf-8", "replace"))
        yield from super().generate(ids, *args, **kwargs)


class ToolLimit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hub = McpHub({"fake": {"command": sys.executable, "args": [str(ROOT / "serve" / "mcp_fake_server.py")]}},
                         {"timeout_s": 10, "max_rounds": 1})
        cls.addClassCleanup(cls.hub.close)
        cls.hub.start(wait=True)

    def prompts(self, *system):
        """The two prompts of a question whose first answer calls a tool, with one tool round allowed."""
        self.addCleanup(frontend.use_family, frontend._FAMILY)
        tok = ByteTokenizer()
        engine = Engine(tok, [CALL, "[THINK]Done.[/THINK]The tool said one."], max_context=16384)
        svc = Service(engine, tok, ChatTemplate(TEMPLATE))
        svc.mcp = self.hub
        svc.set_family("nemochonk")
        svc.nemochonk = True
        httpd = serve(svc, port=0)
        try:
            messages = [*system, {"role": "user", "content": "check it"}]
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps({"model": "m", "messages": messages, "strata_mcp": True}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertIn("The tool said one.", json.loads(r.read())["choices"][0]["message"]["content"])
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(len(engine.prompts), 2)
        self.assertNotIn(NOTE, engine.prompts[0])
        return engine.prompts

    def system_prompt(self, prompt):
        self.assertEqual(prompt.count("[SYSTEM_PROMPT]"), 1)
        return prompt.split("[SYSTEM_PROMPT]")[1].split("[/SYSTEM_PROMPT]")[0]

    def test_the_last_answer_keeps_the_system_prompt(self):
        for content in ("Answer in Greek.", [{"type": "text", "text": "Answer "}, {"type": "text", "text": "in Greek."}]):
            with self.subTest(content=content):
                first, last = map(self.system_prompt, self.prompts({"role": "system", "content": content}))
                self.assertEqual(first, "Answer in Greek.")
                self.assertTrue(last.startswith("Answer in Greek.\n\n"), last)
                self.assertIn(NOTE, last)

    def test_without_a_system_prompt_the_note_stands_alone(self):
        first, last = self.prompts()
        self.assertNotIn("[SYSTEM_PROMPT]", first)
        self.assertTrue(self.system_prompt(last).startswith("The tool-use limit of 1 rounds"))


if __name__ == "__main__":
    unittest.main()
