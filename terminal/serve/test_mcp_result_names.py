"""serve/test_mcp_result_names.py - the web app's tool loop (server.run_with_mcp) tells the model which tool each result is from.

The server runs the tool itself and adds the result to the conversation.  It added it without the tool's name:
Muse Glimmer's template refuses such a result, so the first tool call in the web page ended in "tool message has no name
and no matching tool_call_id"; Inkling's template wrote an empty header and said nothing.  (A client that runs its own tools
takes another road, which has named the results since #7051: serve/test_tool_result_names.py.)

Mock engine and fake MCP server: no GPU, no model.

    python -m pytest serve/test_mcp_result_names.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import frontend  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpHub  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

NODE = shutil.which("node")
INKLING = ROOT / "tests" / "data" / "inkling" / "chat_template.jinja"

# What a tool round needs of Glimmer's template, written for this test: a call is a message to the tool, and a result that has
# neither a name nor the id of a call is refused, in the words of the real template (which takes an unknown id as the name; the
# server removes the ids before the template runs, so that never happens here).
GLIMMER_LIKE = r"""{%- if tools %}{{ '<|start|>system<|message|>' ~ (tools | tojson) ~ ' to=NAME<|message|><atem:function_calls><|eot|>' }}{% endif -%}
{%- for m in messages -%}
{%- if m.role == 'tool' -%}
{%- set who = namespace(name=m.get('name')) -%}
{%- if not who.name -%}{%- for a in messages -%}{%- for c in a.get('tool_calls') or [] -%}
{%- if c.id is defined and c.id == m.get('tool_call_id') -%}{%- set who.name = c.function.name -%}{%- endif -%}
{%- endfor -%}{%- endfor -%}{%- endif -%}
{%- if not who.name -%}{{- raise_exception('tool message has no name and no matching tool_call_id') -}}{%- endif -%}
{{- '<|start|>tool ' ~ who.name ~ '<|message|>' ~ m.content ~ '<|eot|>' -}}
{%- elif m.role == 'assistant' -%}
{%- if m.get('reasoning_content') -%}{{- '<|start|>assistant to=self<|message|>' ~ m.reasoning_content ~ '<|eom|>' -}}{%- endif -%}
{%- if m.content and m.get('tool_calls') -%}{{- '<|start|>assistant to=commentary<|message|>' ~ m.content ~ '<|eom|>' -}}{%- endif -%}
{%- for c in m.get('tool_calls') or [] -%}
{{- '<|start|>assistant to=' ~ c.function.name ~ '<|message|><atem:function_calls><atem:invoke name="' ~ c.function.name ~ '">' -}}
{%- for k, v in c.function.arguments | items -%}{{- '<atem:parameter name="' ~ k ~ '">' ~ v ~ '</atem:parameter>' -}}{%- endfor -%}
{{- '</atem:invoke></atem:function_calls>' ~ ('<|eot|>' if loop.last else '<|eom|>') -}}
{%- endfor -%}
{%- if m.content and not m.get('tool_calls') -%}{{- '<|start|>assistant to=user<|message|>' ~ m.content ~ '<|eot|>' -}}{%- endif -%}
{%- else -%}{{- '<|start|>' ~ m.role ~ '<|message|>' ~ m.content ~ '<|eot|>' -}}{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}
"""


# a call of one of the fake server's tools: (name, arguments, the result it gives).  Two tools, so that swapped names show.
ONE, TWO = [("fake__echo", {"text": t}, t) for t in ("one", "two")]
SUM = ("fake__add", {"a": 2, "b": 3}, "5")
ROUNDS = {"one call": [[ONE]], "two calls in a round": [[ONE, SUM]], "two rounds": [[SUM], [ONE]],
          "two calls, then one": [[SUM, ONE], [TWO]]}


def muse_reply(thinking, calls=(), answer=None, says=None):
    """What Glimmer writes after `<|start|>assistant`: its thinking, what it `says` before its calls, and the calls, or the answer."""
    parts = [f" to=self<|message|>{thinking}<|eom|>"]
    if says:
        parts.append(f" to=commentary<|message|>{says}<|eom|>")
    for n, (name, args, _) in enumerate(calls, 1):
        parts.append(f' to={name}<|message|><atem:function_calls><atem:invoke name="{name}">'
                     + "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>' for k, v in args.items())
                     + "</atem:invoke></atem:function_calls>" + ("<|eot|>" if n == len(calls) else "<|eom|>"))
    if answer:
        parts.append(f" to=user<|message|>{answer}<|eot|>")
    return "<|start|>assistant".join(parts)


def inkling_reply(thinking, calls=(), answer=None, says=None):
    """The same reply in Inkling's spelling."""
    out = f"<|message_model|><|content_thinking|>{thinking}<|end_message|>"
    if says:
        out += f"<|message_model|><|content_text|>{says}<|end_message|>"
    for name, args, _ in calls:
        out += (f"<|message_model|>{name}<|content_invoke_tool_json|>"
                + json.dumps({"name": name, "args": args}, separators=(",", ":")) + "<|end_message|>")
    return out + (f"<|message_model|><|content_text|>{answer}<|end_message|>" if answer else "")


# family -> how the model writes a reply, and how its template writes a result: what opens it, then the name and the text
FAMILIES = {"muse": (muse_reply, "<|start|>tool ", "{}<|message|>{}<|eot|>"),
            "inkling2": (inkling_reply, "<|message_tool|>", "{}<|content_text|>{}<|end_message|>")}


class Engine(MockEngine):
    """The mock engine, with every prompt it was given."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompts = []

    def generate(self, ids, *args, **kwargs):
        self.prompts.append(bytes(t for t in ids if t < 256).decode("utf-8", "replace"))
        yield from super().generate(ids, *args, **kwargs)


def function_source(text: str, name: str) -> str:
    start = text.index(f"function {name}(")
    return text[start:text.index("\n}\n", start) + 3]


class ToolResultNames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hub = McpHub({"fake": {"command": sys.executable, "args": [str(ROOT / "serve" / "mcp_fake_server.py")]}},
                         {"timeout_s": 10, "max_rounds": 8})
        cls.addClassCleanup(cls.hub.close)
        cls.hub.start(wait=True)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        glimmer = Path(tmp.name) / "chat_template.jinja"
        glimmer.write_text(GLIMMER_LIKE, encoding="utf-8")
        cls.templates = {"muse": glimmer, "inkling2": INKLING}

    def post(self, httpd, messages):
        """The stream's chunks of one question from the web page."""
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                     data=json.dumps({"model": "m", "messages": messages, "stream": True, "strata_mcp": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            chunks = [json.loads(line[6:]) for line in r.read().decode().splitlines() if line.startswith("data: {")]
        self.assertEqual([c["error"] for c in chunks if "error" in c], [])
        return chunks

    def chat(self, family, rounds, max_rounds=8, then=None, says=None, limit=False):
        """One question.  The model makes the calls of each round (and `says` something before them) and then answers.  Every result has to have its own tool's
        name, in the order of the calls, in every prompt after it.  `then` gets the chunks, the engine and a function that
        asks the next question."""
        reply, opening, result = FAMILIES[family]
        self.hub.settings["max_rounds"] = max_rounds
        tok = ByteTokenizer()
        engine = Engine(tok, [reply(f"thought {i}", calls, says=says) for i, calls in enumerate(rounds)]
                        + [reply("last thought", answer="The tool said hello."), reply("again", answer="Yes.")], max_context=16384)
        svc = Service(engine, tok, ChatTemplate(self.templates[family]))
        svc.mcp = self.hub
        svc.set_family(family)
        httpd = serve(svc, port=0)
        try:
            question = [{"role": "user", "content": "check it"}]
            chunks = self.post(httpd, question)
            self.assertEqual("".join(c["choices"][0]["delta"].get("content") or "" for c in chunks),
                             (says or "") * len(rounds) + "The tool said hello.")
            self.assertEqual(len(engine.prompts), len(rounds) + 1)
            for n in range(1, len(rounds) + 1):
                wanted = [result.format(name, text) for calls in rounds[:n] for name, _, text in calls]
                if limit and n == len(rounds):
                    # upstream 0.2.45 writes its note at the round limit as one more result; it carries the last tool's name (the fork's addition:
                    # Glimmer's template refuses a result without a name, and Inkling's writes an empty header)
                    wanted.append(result.format(rounds[-1][-1][0], "\0").split("\0")[0] + "The tool-use limit of")
                written = engine.prompts[n].split(opening)[1:]
                self.assertEqual(len(written), len(wanted), f"prompt {n}")
                self.assertEqual([part[:len(w)] for part, w in zip(written, wanted)], wanted, f"prompt {n}")
            if then:
                then(chunks, engine, lambda history: self.post(httpd, question + history + [{"role": "user", "content": "are you sure?"}]))
            return chunks, engine.prompts[len(rounds)]
        finally:
            httpd.shutdown()
            httpd.server_close()
            frontend.use_family(None)

    def test_one_call_two_calls_in_a_round_and_two_rounds(self):
        for family in FAMILIES:
            for case, rounds in ROUNDS.items():
                with self.subTest(family=family, case=case):
                    self.chat(family, rounds)

    def test_the_last_reply_after_the_round_limit(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                chunks, prompt = self.chat(family, [[ONE], [SUM]], max_rounds=2, limit=True)
                self.assertIn({"event": "limit", "max_rounds": 2}, [c["strata_mcp"] for c in chunks if "strata_mcp" in c])
                self.assertIn("No tools are available for this final reply", prompt)

    @unittest.skipUnless(NODE, "node is needed to run the page's own code")
    def test_the_next_question_goes_on_from_what_the_loop_wrote(self):
        """With the next question the page sends the calls and the results back itself, with ids (app.js), and they reach the
        template by the other road.  The text has to be the same, or the engine reads the chat again from the first difference."""
        for family in FAMILIES:
            for case, says in (("one call", None), ("two calls, then one", None), ("two calls, then one", "Let me check.")):
                def then(chunks, engine, ask, family=family):
                    held = engine.prompts[-1] + FAMILIES[family][0]("last thought", answer="The tool said hello.")
                    ask(self.page_history(chunks))
                    self.assertEqual(engine.prompts[-1][:len(held)], held)
                    self.assertIn("are you sure?", engine.prompts[-1][len(held):])
                with self.subTest(family=family, case=case, says=says):
                    self.chat(family, ROUNDS[case], then=then, says=says)

    @staticmethod
    def page_history(chunks):
        """The answer as the page sends it back, by the page's own code."""
        app = (ROOT / "serve" / "web" / "app.js").read_text(encoding="utf-8")
        script = (function_source(app, "onTool") + function_source(app, "assistantMessages") + f"const chunks = {json.dumps(chunks)};\n"
                  + """const m = {text: "", reasoning: "", tools: null};
                  for (const j of chunks) {
                    if (j.strata_mcp) onTool(m, j.strata_mcp);
                    const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
                    m.reasoning += d.reasoning_content || "";
                    m.text += d.content || "";
                  }
                  process.stdout.write(JSON.stringify(assistantMessages(m)));""")
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        return json.loads(out.stdout)


if __name__ == "__main__":
    unittest.main()
