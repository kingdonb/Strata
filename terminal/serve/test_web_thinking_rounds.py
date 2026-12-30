"""serve/test_web_thinking_rounds.py - the web chat draws thinking after a tool call below that call (this fork).

The thinking of one answer comes in rounds. Before, all of it went into the one box at the top of the answer, so
thinking after a tool call streamed out of view, above the tool rows. Pins, with node, how the page splits m.reasoning
at the tools' `rat` marks, what the box at the top of the answer is given (the first round only), and the shell of a
later round's box (its title and whether it is open). These run the page's own lines. Skipped without node.

    python -m unittest serve.test_web_thinking_rounds -v
"""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent / "web" / "app.js"


def between(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a:src.index(end, a)]


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class ThinkingRounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = APP.read_text(encoding="utf-8")
        cls.fns = between(cls.src, "function splitThinking", "function roundThinkingHtml")

    def split(self, m):
        js = self.fns + f"""
const m = {json.dumps(m)};
console.log(JSON.stringify({{first: firstThinking(m), rounds: (m.tools || []).map((_, k) => roundThinking(m, k))}}));"""
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_no_tools_keeps_all_thinking_at_the_top(self):
        self.assertEqual(self.split({"reasoning": "abc", "tools": []}), {"first": "abc", "rounds": []})

    def test_each_round_goes_below_the_last_call_of_the_round_before_it(self):
        m = {"reasoning": "one\n\ntwo\n\nthree", "tools": [{"rat": 3}, {"rat": 3}, {"rat": 8}]}
        self.assertEqual(self.split(m), {"first": "one", "rounds": [None, "two", "three"]},
                         "two calls in one round: the thinking that follows them comes after the second")

    def test_a_round_with_no_thinking_draws_no_box(self):
        m = {"reasoning": "one", "tools": [{"rat": 3}]}
        self.assertEqual(self.split(m)["rounds"], [""])

    def test_a_chat_saved_without_marks_keeps_the_old_layout(self):
        m = {"reasoning": "one two", "tools": [{"at": 0}]}
        self.assertEqual(self.split(m), {"first": "one two", "rounds": [None]})

    def top_box(self, m, streaming=False, opened=False, show=True):
        """The page's own lines for the box at the top of an answer (updateAssistant, up to where the bubble starts), on
        a stand-in element. `opened`: the reader opened the box (the page then writes its text; closed, it waits)."""
        top = between(self.src, "function updateAssistant", '  const bubble = el.querySelector(".st-bubble");') + "}\n"
        touched = json.dumps({"touched": "1"} if opened else {})      # the reader's own toggle: the page then leaves `open` alone
        js = self.fns + top + f"""
const tr = (key, text, vars) => text.replace("{{s}}", vars ? vars.s : ""), fmt = (x) => String(x), settings = {{show: {json.dumps(show)}}};
const body = {{textContent: "", dataset: {{}}, scrollTop: 0, scrollHeight: 0, clientHeight: 0}}, title = {{textContent: ""}};
const det = {{hidden: true, open: {json.dumps(opened)}, dataset: {touched},
             querySelector: (s) => s === ".think-title" ? title : s === ".thinking" ? body : null}};
const el = {{querySelector: (s) => s === "details.think" ? det : s === ".thinking" ? body : null}};
const m = {json.dumps(m)};
const busy = {json.dumps(streaming)} ? {{msg: m, thinking: true}} : null;      // (upstream 0.2.45: "Thinking…" only for the message that is being written)
updateAssistant(el, m, {json.dumps(streaming)});
console.log(JSON.stringify({{hidden: det.hidden, open: det.open, title: title.textContent, text: body.textContent, pending: body.dataset.pending || null}}));"""
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    THREE_ROUNDS = {"reasoning": "zero\n\none\n\ntwo", "text": "Answer.", "tools": [{"rat": 4, "at": 0}, {"rat": 9, "at": 0}]}

    def test_the_top_box_is_given_the_first_round_only(self):
        # it was given all of m.reasoning after the merge of upstream's v0.2.41: rounds two and three stood on the page twice
        got = self.top_box(self.THREE_ROUNDS, opened=True)
        self.assertEqual(self.split(self.THREE_ROUNDS), {"first": "zero", "rounds": ["one", "two"]})
        self.assertEqual((got["hidden"], got["open"], got["text"], got["title"]), (False, True, "zero", "Thoughts"))
        # while a later round streams, a top box the reader holds open does not grow with it, and it is not "Thinking…"
        live = dict(self.THREE_ROUNDS, text="")
        got = self.top_box(live, streaming=True, opened=True)
        self.assertEqual((got["text"], got["title"]), ("zero", "Thoughts"))
        # closed, the box is shown and its text waits for the reader (upstream's own way); the page's toggle listener
        # then writes the same first round
        got = self.top_box(self.THREE_ROUNDS)
        self.assertEqual((got["hidden"], got["open"], got["text"], got["pending"]), (False, False, "", "1"))
        self.assertIn('body.textContent = firstThinking(messages[+d.closest(".st-msg").dataset.i]);', self.src)

    def test_no_thinking_before_the_first_call_leaves_the_top_box_hidden(self):
        # it was shown, titled Thoughts and empty, as soon as the thinking after the call arrived
        m = {"reasoning": "only after the call", "text": "", "tools": [{"rat": 0, "at": 0}]}
        self.assertEqual(self.split(m), {"first": "", "rounds": ["only after the call"]})
        for streaming in (True, False):
            got = self.top_box(m, streaming=streaming)
            self.assertEqual((got["hidden"], got["open"], got["text"], got["title"]), (True, False, "", ""))

    def test_an_answer_without_tools_keeps_upstreams_top_box(self):
        # nothing of this changes an answer that called no tool: the top box holds all the thinking, as upstream draws it
        got = self.top_box({"reasoning": "abc", "text": ""}, streaming=True)
        self.assertEqual((got["hidden"], got["open"], got["text"], got["title"]), (False, True, "abc", "Thinking\u2026"))
        got = self.top_box({"reasoning": "abc", "text": ""}, streaming=True, show=False)
        self.assertEqual((got["hidden"], got["open"], got["text"], got["pending"]), (False, False, "", "1"))
        got = self.top_box({"reasoning": "abc", "text": "Answer.", "thinkSecs": 2}, opened=True)
        self.assertEqual((got["hidden"], got["text"], got["title"]), (False, "abc", "Thought for 2 s"))
        got = self.top_box({"reasoning": "", "text": "Answer."})
        self.assertTrue(got["hidden"])
        # a chat saved without rat marks keeps all its thinking in the top box
        got = self.top_box({"reasoning": "one two", "text": "Answer.", "tools": [{"at": 0}]}, opened=True)
        self.assertEqual((got["hidden"], got["text"]), (False, "one two"))

    def shell(self, m, k, streaming, show=True):
        """The page's own roundThinkingHtml for the box under call k: None when it draws no box."""
        fn = between(self.src, "function roundThinkingHtml", "function answerHtml")
        js = self.fns + fn + f"""
const icon = () => "", esc = (s) => s, tr = (key, text) => text, settings = {{show: {json.dumps(show)}}};
const html = roundThinkingHtml({json.dumps(m)}, {k}, {json.dumps(streaming)});
console.log(JSON.stringify(html ? {{round: (html.match(/^<details class="st-collapse think think-round" data-round="(\\d+)"/) || [])[1],
                                   open: /^<details [^>]* open>/.test(html), title: (html.match(/<span class="think-title">([^<]*)</) || [])[1],
                                   body: (html.match(/<div class="st-collapse__body thinking">([^<]*)</) || [])[1]}} : null));"""
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_the_shell_of_a_round_box_says_whether_it_is_live_and_open(self):
        m = {"reasoning": "zero\n\none", "text": "", "tools": [{"rat": 4, "at": 0}]}
        live = {"round": "0", "open": True, "title": "Thinking\u2026", "body": ""}
        self.assertEqual(self.shell(m, 0, True), live, "the round that streams: open, and empty (the text is written after the paint)")
        self.assertEqual(self.shell(m, 0, True, show=False), dict(live, open=False), "Show thinking off: closed")
        self.assertEqual(self.shell(m, 0, False), dict(live, open=False, title="Thoughts"), "not streaming: closed, Thoughts")
        # what the reader chose by a click (thinkOpen) wins over both
        self.assertFalse(self.shell(dict(m, tools=[{"rat": 4, "at": 0, "thinkOpen": False}]), 0, True)["open"])
        self.assertTrue(self.shell(dict(m, tools=[{"rat": 4, "at": 0, "thinkOpen": True}]), 0, True, show=False)["open"])
        self.assertTrue(self.shell(dict(m, tools=[{"rat": 4, "at": 0, "thinkOpen": True}]), 0, False)["open"])
        # the round is over once the answer goes on after the call, or the next call is written
        self.assertEqual(self.shell(dict(m, text="Answer."), 0, True), dict(live, open=False, title="Thoughts"))
        two = dict(m, reasoning="zero\n\none\n\ntwo", tools=[{"rat": 4, "at": 0}, {"rat": 9, "at": 0}])
        self.assertEqual(self.shell(two, 0, True), dict(live, open=False, title="Thoughts"))
        self.assertEqual(self.shell(two, 1, True), dict(live, round="1"))
        self.assertIsNone(self.shell({"reasoning": "zero", "text": "", "tools": [{"rat": 4, "at": 0}]}, 0, True), "no thinking after the call: no box")

    def test_the_page_uses_it(self):
        self.assertIn("toolImages(t) + roundThinkingHtml(m, k, streaming)", self.src)
        self.assertIn("const first = firstThinking(m);", self.src)                  # the top box: the first round only
        self.assertIn("if (body.textContent !== first) body.textContent = first;", self.src)
        self.assertIn("fillRoundThinking(bubble, m);", self.src)                    # each later round's box, after the paint
        self.assertNotIn("body.textContent = m.reasoning", self.src)


if __name__ == "__main__":
    unittest.main()
