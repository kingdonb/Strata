"""The web app uses an edited API key immediately, even when site storage is blocked.

Runs the page's storage and server-access code with Node, without a GPU or server:
    python -m unittest serve.test_web_api_key -v
"""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

APP = Path(__file__).with_name("web") / "app.js"
# who answers a refused request: Strata names the kind of its refusal; a login proxy in front of the page (docs/LOGIN_PROXY.md) does not
STRATA = '{"error": {"type": "authentication_error", "message": "missing or wrong API key"}}'
PROXY, PROXY_PAGE = "{}", "<!DOCTYPE html><title>403 Forbidden</title>"
SIGN_IN = "Your sign-in ran out. Reload the page to sign in again."


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebApiKey(unittest.TestCase):
    def run_js(self, actions, *, stored=None, blocked=False, quota=False):
        src = APP.read_text(encoding="utf-8")
        store = src[src.index("const store ="):src.index("// ------------------------------------------------------------------ toasts")]
        access = src[src.index("// ------------------------------------------------------------------ server access"):src.index("const unknownModel =")]
        js = f"""
const data = new Map(Object.entries({json.dumps(stored or {})}));
const field = {{value: "", placeholder: "Not needed", attrs: {{}}, selected: 0, setAttribute(k, v) {{ this.attrs[k] = v; }}, focus() {{}}, select() {{ this.selected++; }}}};
const form = {{onsubmit: null, contains: (e) => e === field}};
const note = {{dataset: {{}}, textContent: ""}};
const document = {{activeElement: field, body: {{}}, hidden: false}};
const tr = (key, text) => text;
const keyFrom = () => "";
const monitorAge = {{classList: {{add() {{}}, remove() {{}}}}, textContent: "", hidden: true}};
const notices = [];
const $ = (id) => (id === "key-form" ? form : id === "monitor-age" ? monitorAge : id === "key-note" ? note : field);
const toast = (...args) => notices.push(args);
const clearProtectedReadings = () => {{}};
const refreshMetrics = () => {{}};
const loadConfig = () => {{}};
let authBlocked = false, tab = "about";
const localStorage = {{
  getItem(k) {{
    if ({json.dumps(blocked)}) throw new Error("Storage blocked");
    return data.has(k) ? data.get(k) : null;
  }},
  setItem(k, v) {{
    if ({json.dumps(blocked or quota)}) throw new Error("Storage unavailable");
    data.set(k, v);
  }},
}};
function edit(value, submit = true) {{
  field.value = value;
  if (submit && form.onsubmit) form.onsubmit({{preventDefault() {{}}}});
}}
{store}
{access}
{actions}
"""
        result = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_input_is_used_and_saved_on_submit(self):
        got = self.run_js('''
edit("  partial  ", false);
const before = {headers: headers(true), saved: data.get("strata.apikey") || null};
edit("  test-key  ", true);
console.log(JSON.stringify({before, headers: headers(true), saved: data.get("strata.apikey")}));
''')
        self.assertEqual(got, {"before": {"headers": {"Content-Type": "application/json"}, "saved": None},
                               "headers": {"Authorization": "Bearer test-key", "Content-Type": "application/json"},
                               "saved": '"test-key"'})

    def test_saved_key_is_restored_on_reload(self):
        got = self.run_js('console.log(JSON.stringify({value: field.value, headers: headers()}));',
                          stored={"strata.apikey": '"saved-key"'})
        self.assertEqual(got, {"value": "saved-key", "headers": {"Authorization": "Bearer saved-key"}})

    def test_blocked_storage_still_uses_key_in_memory(self):
        got = self.run_js('edit("test-key"); console.log(JSON.stringify(headers()));', blocked=True)
        self.assertEqual(got, {"Authorization": "Bearer test-key"})

    def test_failed_write_does_not_reuse_old_key(self):
        got = self.run_js('edit("new-key"); console.log(JSON.stringify(headers()));',
                          stored={"strata.apikey": '"old-key"'}, quota=True)
        self.assertEqual(got, {"Authorization": "Bearer new-key"})

    def test_clearing_key_removes_authorization(self):
        for quota in (False, True):
            with self.subTest(quota=quota):
                got = self.run_js('edit("  "); console.log(JSON.stringify(headers()));',
                                  stored={"strata.apikey": '"old-key"'}, quota=quota)
                self.assertEqual(got, {})

    def test_a_key_is_called_saved_when_the_server_has_taken_it(self):
        got = self.run_js('''
edit("test-key", false);
const before = notices.length;
edit("test-key", true);
const asked = {notices: notices.length, state: note.dataset.state, shown: !!note.textContent};
keyAnswer(true); keyAnswer(true);
console.log(JSON.stringify({before, asked, kinds: notices.map(n => n[0]), hidden: !note.textContent, invalid: field.attrs["aria-invalid"]}));
''')
        self.assertEqual(got, {"before": 0, "asked": {"notices": 0, "state": "wait", "shown": True},
                               "kinds": ["success"], "hidden": True, "invalid": "false"})

    def test_a_refused_key_is_said_beside_the_field_and_never_called_saved(self):
        got = self.run_js('''
edit("wrong-key");
const beside = keyAnswer(false);
const first = {state: note.dataset.state, text: note.textContent, invalid: field.attrs["aria-invalid"], selected: field.selected, problem: keyProblem()};
const again = keyAnswer(false);                         // the next poll: no second selection while someone reads
console.log(JSON.stringify({beside, first, again, selected: field.selected, notices: notices.length}));
''')
        text = got["first"].pop("text")
        self.assertIn("did not accept this key", text)
        self.assertIn("strata launch --show-key", text)
        self.assertEqual(got, {"beside": True, "again": False, "selected": 1, "notices": 0,
                               "first": {"state": "wrong", "invalid": "true", "selected": 1, "problem": "API key not accepted"}})

    def test_no_key_yet_is_not_called_a_wrong_key(self):
        got = self.run_js('''
keyAnswer(false);
console.log(JSON.stringify({state: note.dataset.state, invalid: field.attrs["aria-invalid"], placeholder: field.placeholder, problem: keyProblem()}));
''')
        self.assertEqual(got, {"state": "missing", "invalid": "false", "placeholder": "This server's key", "problem": "API key needed"})

    def test_a_poll_does_not_disturb_a_key_that_is_being_typed(self):
        got = self.run_js('''
edit("wrong-key"); keyAnswer(false);
edit("wrong-key and mo", false); field.oninput();
const typing = !note.textContent;
keyAnswer(false);
console.log(JSON.stringify({typing, value: field.value, hidden: !note.textContent, invalid: field.attrs["aria-invalid"], selected: field.selected}));
''')
        self.assertEqual(got, {"typing": True, "value": "wrong-key and mo", "hidden": True, "invalid": "false", "selected": 1})

    def polls(self, steps, stored=None, notes=False):
        """The page's own poll(), once per step: [what the person saves first or None, what the server answers, and the body of a refusal]."""
        src = APP.read_text(encoding="utf-8")
        poll = src[src.index("async function poll() {"):]
        poll = poll[:poll.index("\n}\n") + 3]
        return self.run_js(f"""
let pollInFlight = false, pollAgain = false, pollTimer = 0, metricsEpoch = 0, metricsFailures = 0, metricsHold = null, metricsUpdatedAt = 0;
let keyWarned = false, reqShowAll = false, expertReady = false, engineName = "", lastMetrics = null, mcpTick = 0, modelOp = "", pill = "";
const setTimeout = () => 0, clearTimeout = () => {{}}, setPill = (state, text) => {{ pill = text; }};
const modelButton = () => {{}}, render = () => {{ pill = "Idle"; }}, sampleHw = () => {{}}, pageBusy = () => false, timeStr = String;
const hydrateToolImages = () => {{}}, StrataExperts = {{reset() {{}}}}, loadHealth = async () => {{}}, loadMcp = () => {{}}, loadSkills = () => {{}};
const loadShared = () => {{}};
field.classList = monitorAge.classList;                 // every element without a stand-in of its own
let answer = 0, refusal = "";
const fetch = async () => {{
  if (!answer) throw new TypeError("no answer");
  const text = answer === 200 ? '{{"live": {{"state": "idle"}}, "engine": {{}}, "requests": [], "hardware": {{}}}}' : refusal;
  return {{status: answer, ok: answer === 200, json: async () => {{ if (text === "cut") throw new DOMException("aborted", "AbortError"); return JSON.parse(text); }}}};
}};
{poll}
(async () => {{
  const seen = [];
  for (const [key, code, body] of {json.dumps(steps)}) {{
    const before = notices.length;
    if (key !== null) edit(key);
    answer = code;
    refusal = body || {json.dumps(STRATA)};
    await poll();
    seen.push([pill, note.dataset.state, notices.slice(before).map(n => n[1]), monitorAge.hidden ? "" : monitorAge.textContent, notices.slice(before).map(n => n[2])].slice(0, {5 if notes else 3}));
  }}
  console.log(JSON.stringify(seen));
}})();
""", stored=stored)

    def test_the_page_says_what_each_answer_of_the_server_means(self):
        self.assertEqual(self.polls([[None, 401], ["wrong", 401], [None, 401], ["right", 200], [None, 200], [None, 401]]), [
            ["API key needed", "missing", ["API key needed"]],
            ["API key not accepted", "wrong", []],              # it stands beside the field: no second message
            ["API key not accepted", "wrong", []],
            ["Idle", "", ["API key saved"]],
            ["Idle", "", []],
            ["API key not accepted", "wrong", ["API key not accepted"]],    # the server was started again with another key
        ])

    def test_a_server_that_does_not_answer_leaves_the_key_unchecked(self):
        self.assertEqual(self.polls([["a-key", 0], [None, 500], [None, 200]]), [
            ["Server not reachable", "later", []], ["Server not reachable", "later", []], ["Idle", "", ["API key saved"]]])
        self.assertEqual(self.polls([["a-key", 0], [None, 401]])[1], ["API key not accepted", "wrong", []])

    def test_a_403_says_nothing_about_the_key(self):
        self.assertEqual(self.polls([["a-key", 403]])[0][1], "")

    def test_a_sign_in_that_ran_out_is_not_a_key_problem(self):
        # The login proxy brings the key, so an old key in this browser plays no part either.
        for stored in (None, {"strata.apikey": '"an-old-key"'}):
            for code, body in ((401, PROXY), (401, PROXY_PAGE), (401, "null"), (401, '{"error": "unauthorized"}'), (403, PROXY_PAGE)):
                with self.subTest(stored=stored, code=code, body=body):
                    self.assertEqual(self.polls([[None, 200], [None, code, body], [None, code, body], [None, 200]], stored, notes=True), [
                        ["Idle", "", [], "", []],
                        ["Signed out", "", ["Signed out"], SIGN_IN, [SIGN_IN]],
                        ["Signed out", "", [], SIGN_IN, []],                   # said once
                        ["Idle", "", [], "", []]])                             # the note is hidden again

    def test_a_key_problem_after_the_sign_in_is_a_key_problem_again(self):
        self.assertEqual(self.polls([[None, 401, PROXY], [None, 200], [None, 401]]), [
            ["Signed out", "", ["Signed out"]], ["Idle", "", []], ["API key needed", "missing", ["API key needed"]]])
        self.assertEqual(self.polls([[None, 401, PROXY], ["wrong", 401]])[1], ["API key not accepted", "wrong", []])

    def test_a_refusal_that_is_cut_off_says_nothing_about_the_sign_in(self):
        self.assertEqual(self.polls([[None, 401, "cut"]]), [["Server not reachable", None, []]])

    def refused(self, start, end, code, body, stored=None):
        """The page's own words for a request that was refused: the lines of app.js from "start" to "end", which set msg."""
        src = APP.read_text(encoding="utf-8")
        lines = src[src.index(start):]
        lines = lines[:lines.index(end)]
        return self.run_js(f"""
const r = {{status: {code}, json: async () => JSON.parse({json.dumps(body)})}}, loadSkills = async () => {{}}, opts = {{}}, messages = [];
(async () => {{
  {lines}
  console.log(JSON.stringify(msg));
}})();
""", stored=stored)

    def test_a_refused_question_and_a_refused_load_say_it_too(self):
        question = ("let msg = `HTTP ${r.status}`", "throw new Error(msg);\n    }\n    const reader")
        load = ("let body = {};\n    try { body = await r.json(); }", "const failTitle")
        for lines in (question, load):
            for stored in (None, {"strata.apikey": '"an-old-key"'}):
                with self.subTest(lines=lines[0], stored=stored):
                    self.assertEqual(self.refused(*lines, 401, PROXY, stored), SIGN_IN)
                    self.assertEqual(self.refused(*lines, 401, PROXY_PAGE, stored), SIGN_IN)
                    self.assertIn("key", self.refused(*lines, 401, STRATA, stored))
        self.assertEqual(self.refused(*question, 403, '{"error": {"message": "only from this page"}}'), "only from this page")

    def test_the_key_problem_has_one_wording_in_every_place(self):
        src = APP.read_text(encoding="utf-8")
        self.assertEqual(src.count('tr("pill.keyNeeded"'), 1)       # the pill, the model button and the message all ask keyProblem()
        self.assertEqual(src.count('tr("pill.keyWrong"'), 1)
        for place in ('apiKey ? keyWrong() : tr("toast.keyAbout"', 'apiKey ? keyWrong() : r.status === 401 ? tr("toast.keyAbout2"',
                      'apiKey ? keyWrong() : tr("toast.keyNeeded"'):
            self.assertIn(place, src)

    def test_failed_save_warns_instead_of_claiming_success(self):
        got = self.run_js('edit("test-key"); keyAnswer(true); console.log(JSON.stringify(notices.map(n => n[0])));',
                          blocked=True)
        self.assertEqual(got, ["warn"])

    def test_server_without_key_keeps_json_header_only(self):
        got = self.run_js('console.log(JSON.stringify(headers(true)));')
        self.assertEqual(got, {"Content-Type": "application/json"})

    def test_pasted_bearer_prefix_quotes_and_newlines_are_normalized(self):
        # #10703: copying "Bearer sk-strata-..." or a quoted/newline-wrapped key still authenticates.
        for raw in ("Bearer sk-strata-123\n", '  "sk-strata-123"\r\n', "bearer   'sk-strata-123'"):
            with self.subTest(raw=raw):
                got = self.run_js(f'edit({json.dumps(raw)}); console.log(JSON.stringify({{value: field.value, headers: headers()}}));')
                self.assertEqual(got, {"value": "sk-strata-123", "headers": {"Authorization": "Bearer sk-strata-123"}})


if __name__ == "__main__":
    unittest.main()
