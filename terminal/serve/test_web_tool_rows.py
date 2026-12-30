"""serve/test_web_tool_rows.py - a tool row in the web chat is not made anew on every token.

The streamed answer is repainted on every frame. Upstream's paintAnswer (v0.2.41 redesign) keeps a block whose HTML is
unchanged as the same element - a finished tool row keeps its fold and icons, a finished code block keeps its iframe -
grows a plain-text block in place, replaces a block that changed, and empties the bubble when the answer is empty.
Pinned here with node and a small stand-in for the DOM; skipped without node.

This file was the fork's pin of its own patchAnswer/setAnswer renderer and its sprite inlining. The fork's renderer and
the old images form are dropped in favour of upstream's paintAnswer and composer image mode (v0.2.41); the fork's
per-round thinking (roundThinkingHtml + fillRoundThinking) is carried onto upstream's paint layout and pinned here too:
the one rule the fork has in paintAnswer (a round box is kept by its data-round, and the new shell's title and `open`
are set on it), the fill after the paint, and the click on a round box. These run the page's own lines on the stand-in.

    python -m unittest serve.test_web_tool_rows -v
"""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent / "web" / "app.js"

# A render is a list of parts: a plain-text block ["Let me check."], a tool row ["tool", "<row 0 done>"] or the shell of a
# per-round thinking box ["round", k, title, open].  The stand-in's `template.innerHTML` takes the JSON of such a list
# where the page parses HTML; paintAnswer and fillRoundThinking are the page's own functions, unchanged.
DOM = r"""
let made = 0;
function mkNode(part) {
  const isRow = Array.isArray(part);
  const isRound = isRow && part[0] === "round";                    // ["round", k, title, open]: a per-round thinking shell
  const html = isRow ? part[isRound ? 2 : 1] : part;
  const round = isRound ? String(part[1]) : null;
  const n = {html, id: ++made, tagName: isRow ? "DETAILS" : "P", nodeType: 1, attributes: isRow ? [{name: "class"}] : [],
             classList: {contains: (c) => isRow && c === (isRound ? "think-round" : "tool-call")},
             dataset: {round}, open: isRound && part[3] === true,
             querySelector: () => null,
             // like the DOM's: the same tag, the same `open` and the same content, which for a round box is its title AND its
             // body text.  (It compared the title alone before, so a filled box passed as equal to an empty shell and the
             // fork's rule in paintAnswer was never reached: the keep test passed with the rule deleted.)
             isEqualNode(o) { return o.tagName === this.tagName && o.textContent === this.textContent && o.open === this.open &&
                                     (o.body ? o.body.textContent : null) === (this.body ? this.body.textContent : null); },
             childNodes: [], textContent: html, parent: null, nextSibling: null,
             replaceWith(o) { const p = this.parent; p.childNodes.splice(p.childNodes.indexOf(this), 1, o); p.link(); },
             remove() { const p = this.parent; p.childNodes.splice(p.childNodes.indexOf(this), 1); p.link(); }};
  if (!isRow) {
    const text = {nodeType: 3, data: html, textContent: html, appendData(x) { this.data += x; this.textContent = this.data; n.textContent = this.data; }};
    n.childNodes = [text];
    n.firstChild = text;
  } else if (isRound) {
    n.title = {textContent: html};
    // no layout here: a test sets scrollTop, scrollHeight and clientHeight by hand.  `writes` counts the times the text was set.
    n.body = {text: "", writes: 0, scrollTop: 0, scrollHeight: 0, clientHeight: 0,
              get textContent() { return this.text; }, set textContent(t) { this.text = t; this.writes++; }};
    n.querySelector = (s) => (s === ".think-title") ? n.title : (s === ".thinking") ? n.body : null;
    Object.defineProperty(n, "textContent", {get: () => n.title.textContent});     // the title as it stands now
  }
  return n;
}
function parse(parts) { return parts.map(mkNode); }
const document = {createElement: (tag) => tag === "template" ? {innerHTML: "", get content() { return {childNodes: parse(JSON.parse(this.innerHTML))}; }} : {}};
function box() { return {childNodes: [],
  get firstChild() { return this.childNodes[0] || null; },
  set innerHTML(html) { this.childNodes = parse(JSON.parse(html)); this.link(); },
  append(n) { this.childNodes.push(n); this.link(); },
  querySelectorAll(s) { return s === ":scope > details.think-round" ? this.childNodes.filter((k) => k.classList.contains("think-round")) : []; },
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
        cls.fill = ("\n" + between(cls.src, "function splitThinking", "function roundThinkingHtml") +
                    between(cls.src, "function fillRoundThinking", "function updateAssistant"))

    def run_js(self, body: str, fn: str | None = None):
        out = subprocess.run(["node", "-e", (fn or self.fn) + self.fill + DOM + body], capture_output=True, text=True,
                             encoding="utf-8", timeout=30)      # the titles hold a "\u2026": not the locale's encoding
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_the_streamed_answer_goes_through_upstreams_paint(self):
        self.assertIn("paintAnswer(bubble, answerHtml(m, streaming, +el.dataset.i));", self.src)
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

    KEEP = """
            const b = box();
            b.innerHTML = template(JSON.stringify([["tool", "<row 0 done>"], ["round", 0, "<think 0>"]])).innerHTML;
            paintAnswer(b, template(JSON.stringify([["tool", "<row 0 done>"], ["round", 0, "<think 0>"]])).innerHTML);
            const kept = show(b);
            b.childNodes[1].body.textContent = "ROUND THINKING";      // what fillRoundThinking writes after the paint
            paintAnswer(b, template(JSON.stringify([["tool", "<row 0 done>"], ["round", 0, "<think 0>"]])).innerHTML);
            console.log(JSON.stringify([kept, show(b), b.childNodes[1].body.textContent]));"""

    def test_a_think_round_box_is_kept_alone_while_its_shell_is_the_same(self):
        # (this fork, owner 2026-12-23): the body's text is written after the paint, so the box is not matched by its body
        kept, shown, body_text = self.run_js(self.KEEP)
        self.assertEqual([t for t, _ in shown], ["<row 0 done>", "<think 0>"])
        self.assertEqual(kept[1][1], shown[1][1], "the think-round box is the element it was, body text and scroll kept")
        self.assertEqual(body_text, "ROUND THINKING", "the filled body is not emptied by the repaint")

    def test_the_keep_test_fails_when_the_forks_rule_is_deleted(self):
        # the test above passed with the rule deleted while the stand-in's isEqualNode compared the title alone
        rule = between(self.fn, '    if (current.classList?.contains("think-round")', '    if (current.classList?.contains("tool-image")')
        self.assertIn("current.dataset.round === next.dataset.round", rule)
        kept, shown, body_text = self.run_js(self.KEEP, fn=self.fn.replace(rule, ""))
        self.assertNotEqual(kept[1][1], shown[1][1], "without the rule upstream's paint replaces the filled box")
        self.assertEqual(body_text, "", "by an empty shell")

    def test_a_think_round_box_keeps_its_element_and_its_text_when_its_title_changes(self):
        # the round ends: Thinking… becomes Thoughts.  The box was replaced by an empty shell here, and a box the reader
        # held open lost its place.  The element stays, and the new shell's title and `open` are set on it.
        held, auto = self.run_js("""
            const out = [];
            for (const open of [true, false]) {             // the reader holds it open (thinkOpen) / it closes by itself
              const b = box();
              b.innerHTML = JSON.stringify([["tool", "<row 0 done>"], ["round", 0, "Thinking\u2026", true]]);
              const d = b.childNodes[1], first = show(b);
              Object.assign(d.body, {text: "ROUND THINKING", scrollHeight: 400, clientHeight: 100, scrollTop: 120});   // filled; the reader scrolled up in it
              paintAnswer(b, JSON.stringify([["tool", "<row 0 done>"], ["round", 0, "Thoughts", open], "The answer"]));
              out.push({first, shown: show(b), same: b.childNodes[1] === d, open: d.open, text: d.body.textContent, scrollTop: d.body.scrollTop});
            }
            console.log(JSON.stringify(out));""")
        for res, open_ in ((held, True), (auto, False)):
            self.assertEqual([t for t, _ in res["first"]], ["<row 0 done>", "Thinking\u2026"])
            self.assertEqual([t for t, _ in res["shown"]], ["<row 0 done>", "Thoughts", "The answer"], "the new title is on the box")
            self.assertTrue(res["same"], "Thinking\u2026 \u2192 Thoughts keeps the element")
            self.assertEqual(res["first"][1][1], res["shown"][1][1], "the same id")
            self.assertEqual(res["text"], "ROUND THINKING", "its text is not emptied")
            self.assertEqual(res["scrollTop"], 120, "and the reader's place in it is kept")
            self.assertIs(res["open"], open_)

    def test_a_repaint_with_a_changed_open_keeps_the_element_and_the_element_follows(self):
        # a click on the box and the Show thinking switch change only `open` in the new shell: nothing else sets it
        res = self.run_js("""
            const b = box(), parts = (open) => JSON.stringify([["tool", "<row 0 done>"], ["round", 0, "Thoughts", open], "The answer"]);
            b.innerHTML = parts(false);
            const d = b.childNodes[1], out = [];
            d.body.textContent = "ROUND THINKING";
            for (const open of [true, true, false, true]) {
              paintAnswer(b, parts(open));
              out.push([b.childNodes[1] === d, d.open, d.body.textContent]);
            }
            console.log(JSON.stringify(out));""")
        self.assertEqual(res, [[True, open_, "ROUND THINKING"] for open_ in (True, True, False, True)])

    def test_the_fill_writes_each_round_into_its_own_box_and_a_kept_box_follows_its_end(self):
        # the page's own fillRoundThinking after the page's own paintAnswer, the way updateAssistant calls them
        steps = self.run_js("""
            const m = {reasoning: "plan\\n\\nafter one", text: "", tools: [{rat: 4}]};
            const shells = () => JSON.stringify(m.tools.flatMap((t, k) => {
              const live = k === m.tools.length - 1;
              return [["tool", "<row " + k + ">"], ["round", k, live ? "Thinking\u2026" : "Thoughts", live]]; }));
            const b = box(), out = [];
            const draw = () => { paintAnswer(b, shells()); fillRoundThinking(b, m);
                                 out.push(b.querySelectorAll(":scope > details.think-round").map((d) =>
                                   ({id: d.id, title: d.textContent, open: d.open, text: d.body.textContent, writes: d.body.writes, scrollTop: d.body.scrollTop}))); };
            draw();                                                                       // 0 the first paint
            const body = b.childNodes[1].body;
            Object.assign(body, {scrollHeight: 400, clientHeight: 100, scrollTop: 300});  // a full box standing at its end
            m.reasoning += ", more"; draw();                                              // 1 it grows: the box follows
            body.scrollTop = 120;                                                         // the reader scrolls up in it
            m.reasoning += ", and more"; draw();                                          // 2 it grows: the reader is left alone
            draw();                                                                       // 3 nothing new: nothing is written
            m.tools.push({rat: m.reasoning.length}); m.reasoning += "\\n\\nafter two"; draw();   // 4 the next call ends round one
            console.log(JSON.stringify(out));""")
        self.assertEqual([[r["text"] for r in s] for s in steps],
                         [["after one"], ["after one, more"], ["after one, more, and more"], ["after one, more, and more"],
                          ["after one, more, and more", "after two"]], "each box holds its own round, whole")
        first = [s[0] for s in steps]
        self.assertEqual([r["scrollTop"] for r in first], [0, 400, 120, 120, 120],
                         "at its end the box is moved to its new end; scrolled up, it is left where the reader put it")
        self.assertEqual([r["writes"] for r in first], [1, 2, 3, 3, 3], "a text that did not change is not written again")
        self.assertEqual(len({r["id"] for r in first}), 1, "one element from the first paint to the end of its round")
        self.assertEqual([(r["title"], r["open"]) for r in first][-2:], [("Thinking\u2026", True), ("Thoughts", False)])
        self.assertEqual((steps[4][1]["title"], steps[4][1]["open"], steps[4][1]["writes"]), ("Thinking\u2026", True, 1))

    def test_a_click_on_a_round_box_opens_it_and_a_second_click_closes_it(self):
        # the page's own click lines: they cancel the browser's toggle, flip thinkOpen in the message and repaint
        click = between(self.src, '  const tr0 = e.target.closest(".think-round > summary");', '  const sum = e.target.closest(".tool-call > summary");')
        self.assertIn("t.thinkOpen = !d.open;", click)
        res = self.run_js("function clickRound(e) {\n" + click + "}\n" + """
            const b = box(), busy = null, out = [];
            const m = {reasoning: "plan\\n\\nafter the call", text: "The answer.", tools: [{rat: 4, at: 0}]}, messages = [null, m];
            const shells = () => JSON.stringify([["tool", "<row 0 done>"], ["round", 0, "Thoughts", m.tools[0].thinkOpen === true], "The answer."]);
            function updateAssistant(el, msg) { paintAnswer(b, shells()); fillRoundThinking(b, msg); }      // what the page's does to the bubble
            updateAssistant(null, m);
            const d = b.childNodes[1], el = {dataset: {i: "1"}};
            const summary = {parentElement: d, closest: (s) => s === ".st-msg" ? el : null};
            for (let i = 0; i < 3; i++) {
              let prevented = false;
              clickRound({target: {closest: (s) => s === ".think-round > summary" ? summary : null}, preventDefault() { prevented = true; }});
              out.push([prevented, m.tools[0].thinkOpen, b.childNodes[1] === d, d.open, d.body.textContent]);
            }
            console.log(JSON.stringify(out));""")
        self.assertEqual(res, [[True, open_, True, open_, "after the call"] for open_ in (True, False, True)],
                         "the box on the page follows the message, and it is the element it was")

    def test_the_fork_replacement_is_dropped_and_the_round_thinking_fill_is_carried(self):
        # the owner's rule (2026-12-23): fork code goes where upstream now does the job
        self.assertNotIn("function patchAnswer(", self.src)      # (upstream's own patchAnswerChildren is another function)
        self.assertNotIn("function setAnswer", self.src)
        self.assertNotIn("function inlineSprite", self.src)
        self.assertNotIn("spriteHref", self.src)
        self.assertNotIn("followText", self.src)
        self.assertIn('const SPRITE = "web/sprite.svg";', self.src)   # upstream's icon path, as upstream wrote it
        self.assertNotIn('$("img-form")', self.src)                   # the old images form is upstream's composer image mode now
        self.assertIn("function fillRoundThinking", self.src)         # (d): per-round thinking, carried onto paintAnswer
        self.assertIn('details.think-round', self.src)
        self.assertIn("fillRoundThinking(bubble, m);", self.src)      # called after the paint; in paintAnswer the fork has one
        self.assertIn("current.dataset.round === next.dataset.round", self.fn)   # rule: a round box is kept by its data-round


if __name__ == "__main__":
    unittest.main()
