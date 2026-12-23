"""serve/test_web_tool_rows.py - a tool row in the web chat is not made anew on every token.

The streamed answer is repainted on every frame. Upstream's paintAnswer (v0.2.41 redesign) keeps a block whose HTML is
unchanged as the same element - a finished tool row keeps its fold and icons, a finished code block keeps its iframe -
grows a plain-text block in place, replaces a block that changed, and empties the bubble when the answer is empty.
Pinned here with node and a small stand-in for the DOM; skipped without node.

This file was the fork's pin of its own patchAnswer/setAnswer renderer and its sprite inlining. The fork's renderer and
the old images form are dropped in favour of upstream's paintAnswer and composer image mode (v0.2.41); the fork's
per-round thinking (roundThinkingHtml + fillRoundThinking) is carried onto upstream's paint layout and pinned here too.

    python -m unittest serve.test_web_tool_rows -v
"""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent / "web" / "app.js"

# A render is a list of parts: a plain-text block ["Let me check."] or a tool row ["tool", "<row 0 done>"].  The
# stand-in's `template.innerHTML` takes the JSON of such a list where the page parses HTML; paintAnswer itself is the
# page's own function, unchanged.
DOM = r"""
let made = 0;
function mkNode(part) {
  const isRow = Array.isArray(part);
  const html = isRow ? part[1] : part;
  const n = {html, id: ++made, tagName: isRow ? "DETAILS" : "P", nodeType: 1, attributes: isRow ? [{name: "class"}] : [],
             classList: {contains: (c) => isRow && c === "tool-call"},
             querySelector: () => null,
             isEqualNode(o) { return o.html === this.html; },
             childNodes: [], textContent: html, parent: null, nextSibling: null,
             replaceWith(o) { const p = this.parent; p.childNodes.splice(p.childNodes.indexOf(this), 1, o); p.link(); },
             remove() { const p = this.parent; p.childNodes.splice(p.childNodes.indexOf(this), 1); p.link(); }};
  if (!isRow) {
    const text = {nodeType: 3, data: html, textContent: html, appendData(x) { this.data += x; this.textContent = this.data; n.textContent = this.data; }};
    n.childNodes = [text];
    n.firstChild = text;
  }
  return n;
}
function parse(parts) { return parts.map(mkNode); }
const document = {createElement: (tag) => tag === "template" ? {innerHTML: "", get content() { return {childNodes: parse(JSON.parse(this.innerHTML))}; }} : {}};
function box() { return {childNodes: [],
  get firstChild() { return this.childNodes[0] || null; },
  set innerHTML(html) { this.childNodes = parse(JSON.parse(html)); this.link(); },
  append(n) { this.childNodes.push(n); this.link(); },
  link() { this.childNodes.forEach((k, i) => { k.parent = this; k.nextSibling = this.childNodes[i + 1] || null; }); }};
}
function template(html) { return {innerHTML: html, content: {childNodes: parse(JSON.parse(html))}}; }
const show = (b) => b.childNodes.map((k) => [k.textContent, k.id]);
"""


def between(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a:src.index(end, a)]


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class ToolRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = APP.read_text(encoding="utf-8")
        cls.fn = between(cls.src, "function paintAnswer", "\nfunction fillRoundThinking")

    def run_js(self, body: str):
        out = subprocess.run(["node", "-e", self.fn + DOM + body], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_the_streamed_answer_goes_through_upstreams_paint(self):
        self.assertIn("paintAnswer(bubble, answerHtml(m, streaming));", self.src)
        self.assertIn("function paintAnswer", self.src)
        self.assertNotIn("bubble.innerHTML = answerHtml(m)", self.src)

    def test_an_unchanged_row_stays_the_same_element_while_the_text_grows_in_place(self):
        a, b = self.run_js("""
            const b = box();
            const tpl1 = template(JSON.stringify(["Let me check.", ["tool", "<row 0 done>"], "The ser"]));
            b.innerHTML = tpl1.innerHTML;
            const first = show(b);
            paintAnswer(b, template(JSON.stringify(["Let me check.", ["tool", "<row 0 done>"], "The server is"])).innerHTML);
            console.log(JSON.stringify([first, show(b)]));""")
        self.assertEqual([t for t, _ in b], ["Let me check.", "<row 0 done>", "The server is"])
        self.assertEqual(a[1][1], b[1][1], "the tool row is the element it was")
        self.assertEqual(a[2][1], b[2][1], "the text block grows in place (upstream's appendData branch)")
        self.assertEqual(b[2][0], "The server is")

    def test_a_row_that_changed_is_replaced_and_the_unchanged_one_stays(self):
        a, b = self.run_js("""
            const b = box();
            b.innerHTML = template(JSON.stringify([["tool", "<row 0 done>"], ["tool", "<row 1 running>"]])).innerHTML;
            const first = show(b);
            paintAnswer(b, template(JSON.stringify([["tool", "<row 0 done>"], ["tool", "<row 1 done>"], ["tool", "<row 2 running>"], "And"])).innerHTML);
            console.log(JSON.stringify([first, show(b)]));""")
        self.assertEqual([t for t, _ in b], ["<row 0 done>", "<row 1 done>", "<row 2 running>", "And"])
        self.assertEqual(a[0][1], b[0][1])
        self.assertNotEqual(a[1][1], b[1][1])

    def test_nothing_is_left_over_and_an_empty_answer_empties_the_bubble(self):
        a, b = self.run_js("""
            const b = box();
            b.innerHTML = template(JSON.stringify(["a", ["tool", "<row 0>"], "b", ["tool", "<row 1>"], "c"])).innerHTML;
            paintAnswer(b, template(JSON.stringify([["tool", "<row 1>"]])).innerHTML);
            const one = show(b);
            paintAnswer(b, template("[]").innerHTML);
            console.log(JSON.stringify([one, show(b)]));""")
        self.assertEqual([t for t, _ in a], ["<row 1>"])
        self.assertEqual(b, [])

    def test_the_fork_replacement_is_dropped_and_the_round_thinking_fill_is_carried(self):
        # the owner's rule (2026-12-23): fork code goes where upstream now does the job
        self.assertNotIn("function patchAnswer", self.src)
        self.assertNotIn("function setAnswer", self.src)
        self.assertNotIn("function inlineSprite", self.src)
        self.assertNotIn("spriteHref", self.src)
        self.assertNotIn("followText", self.src)
        self.assertIn('const SPRITE = "web/sprite.svg";', self.src)   # upstream's icon path, as upstream wrote it
        self.assertNotIn('$("img-form")', self.src)                   # the old images form is upstream's composer image mode now
        self.assertIn("function fillRoundThinking", self.src)         # (d): per-round thinking, carried onto paintAnswer
        self.assertIn('details.think-round', self.src)
        self.assertIn("fillRoundThinking(bubble, m);", self.src)      # called after the paint, no paintAnswer change


if __name__ == "__main__":
    unittest.main()
