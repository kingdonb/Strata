// The page half of skills (serve/web/app.js, the "Skills (GET /skills)" block, and serve/web/history.js), run in Node.
// history.js is required directly; the app.js pieces are cut out of the source and run with stand-ins, as
// serve/test_web_qwen4_cache_replay.js does. What must hold whatever the code looks like: with no skills on the server
// or every switch off the request has exactly the fields it had before; a chat that has started keeps its skills (on its
// first text question) in the stored order; a gone, too-large or grown skill never blocks a chat, one warning per chat;
// "not known yet" (skillsInfo null) and "there are none" (empty list) stay two different states.
//   node serve/test_web_skills.js      (serve/test_web_skills.py runs it too and skips when node is missing)
"use strict";
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const H = require(path.join(__dirname, "web", "history.js"));
const src = readFileSync(path.join(__dirname, "web", "app.js"), "utf8");
const html = readFileSync(path.join(__dirname, "web", "index.html"), "utf8");

const cutOf = (text, a, b) => { const i = text.indexOf(a); assert.ok(i >= 0, a); return text.slice(i, text.indexOf(b, i)); };
// the skills block: from the `//` that opens its heading comment (the cut would otherwise start mid-line) to the next block
const blockCut = () => { const i = src.indexOf("Skills (GET /skills)"); assert.ok(i >= 0, "Skills (GET /skills)");
  return src.slice(src.lastIndexOf("//", i), src.indexOf("Model settings (GET / POST /config", i)); };
const DEFAULTS_CUT = cutOf(src, "const DEFAULTS", "const rawSampling");
const CHAT_CUT = cutOf(src, "const qwen4CacheReplies =", "function busyHint()");
const SEND_CUT = cutOf(src, "async function send(payload)", "const canFinishFromThinking");
const DRAWER_CUT = cutOf(src, "function loadDrawer(", '// "Use for other apps too"');
const REPLY_CUT = cutOf(src, "async function generateReply(", '$("composer").onsubmit');
// the DEFAULTS object itself, out of the cut, to build every case's settings from
const dCtxt = {};
vm.createContext(dCtxt);
vm.runInContext(DEFAULTS_CUT + "\nglobalThis.__D = DEFAULTS;", dCtxt);
const DEFAULTS = dCtxt.__D;
// vm-realm values: compare through JSON so the two realms do not matter
const same = (actual, expected, msg) => assert.deepEqual(JSON.parse(JSON.stringify(actual === undefined ? null : actual)), expected, msg);
// stand-ins for the drawer's rows: querySelectorAll reads them back out of the innerHTML the block wrote
const focused = [];
const parseRows = (text) => (text.match(/<button[^>]*role="switch"[^>]*>/g) || []).map((tag) => {
  const row = {dataset: {skill: (/data-skill="([^"]*)"/.exec(tag) || [])[1] || ""}, attrs: {}, disabled: /\sdisabled(?=[\s>])/.test(tag),
               setAttribute(n, v) { this.attrs[n] = String(v); }, getAttribute(n) { return this.attrs[n]; },
               focus() { focused.push(this.dataset.skill); }};
  const c = (/aria-checked="([^"]*)"/.exec(tag) || [])[1];
  if (c != null) row.attrs["aria-checked"] = c;
  return row;
});
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));

function harness(opts = {}) {
  const SKILLS_BLOCK = blockCut();
  const sent = [], toasts = [], calls = [];
  let servedList = opts.served === undefined ? null : opts.served;
  const els = {};
  const makeEl = (id) => ({id, hidden: true, innerHTML: "", textContent: "", onclick: null, disabled: false, dataset: {}, children: [],
    attrs: {}, setAttribute(n, v) { this.attrs[n] = String(v); }, getAttribute(n) { return this.attrs[n]; },
    querySelectorAll() { return parseRows(this.innerHTML); },
    classList: {toggle() {}, add() {}, remove() {}}, appendChild() {}, focus() {}});
  // the skills list: its rows are stable objects, as live nodes are - a rebuild makes them anew, a patch changes them
  const makeListEl = () => { const el = makeEl("skills-list"); let rows = [];
    Object.defineProperty(el, "innerHTML", {get() { return el.html || ""; }, set(v) { el.html = String(v); rows = parseRows(el.html); }});
    el.querySelectorAll = () => rows; return el; };
  const $ = (id) => els[id] || (els[id] = id === "skills-list" ? makeListEl() : makeEl(id));
  const metadata = async (endpoint) => { calls.push(endpoint);
    if (endpoint !== "skills") return {ok: true, json: async () => ({})};
    const payload = servedList === null ? null : Array.isArray(servedList) ? {skills: servedList} : servedList;   // as it was asked for
    if (holdSkills) { holdSkills = false; await new Promise((r) => held.push(r)); }   // holds one answer back
    if (payload === null) return {ok: false, status: 404};             // an older server: GET /skills is a 404
    return {ok: true, json: async () => payload}; };
  const held = [];
  let holdSkills = false;
  const docEl = {};
  const ctxt = {messages: [], settings: {...DEFAULTS, ...(opts.settings || {})}, busy: null, pending: null, panel: null,
    health: {family: "qwen4", model: "test-model", images: false}, mcpInfo: {tools: 0}, StrataHistory: H, H,      // (upstream 0.2.45's app.js calls it H)
    chatsLoading: false, imageMode: false, attachments: [], readingFiles: () => false,
    park() {}, clearUndo() {}, renderAttachments() {}, autosize() {}, returnToComposer() {}, syncThinkingUI() {}, outputs() {},
    sharedOn: false,
    submitting: null, journalEnabled: false, listOn: false, chatId: "", warnStorage() {}, thinkingRadioValue() {}, reasoningScope() {}, storageWarning() {},
    saveChat: async () => true, saveDraft: async () => true,      // (upstream 0.2.45: a request starts once its chat is saved)
    esc, fileSize: (b) => b == null ? "" : b >= 1000 ? Math.round(b / 1000) + " KB" : b + " B",
    tr: (_k, s) => s, fmt: (n) => String(n), toast: (kind, title, text) => toasts.push([kind, title, text]),
    metadata, $, authBlocked: false, apiKey: "k", AbortController, TextEncoder, TextDecoder, performance,
    setTimeout: () => 1, clearTimeout() {}, requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    setBusy() {}, paintLive() {}, projectionLoaded: () => false, headers: () => ({}), scrollDown() {},
    settlePending() {}, updateAssistant() {}, refreshAfterReply() {}, renderChat() {}, thinkingForFamily: (v) => v,
    appendReply: () => ({lastElementChild: {}}), userText: (m) => m.text, unknownModel: {}, effortForFamily: (v) => v, loadThinking() {}, lockThinking() {},
    window: {addEventListener() {}, removeEventListener() {}},
    document: {addEventListener() {}, removeEventListener() {}, get activeElement() { return docEl.active || null; }},
    fetch: async (_u, o) => { sent.push(JSON.parse(o.body));
      const events = [{choices: [{delta: {content: "Answer"}}]}, {choices: [{delta: {}, finish_reason: "stop"}], usage: {completion_tokens: 5}}];
      const data = events.map((x) => "data: " + JSON.stringify(x) + "\n").join("") + "data: [DONE]\n";
      let read = false;
      return {ok: true, body: {getReader: () => ({read: async () => read ? {done: true} :
        (read = true, {value: new TextEncoder().encode(data), done: false}), cancel: async () => {}})}};
    }};
  vm.createContext(ctxt);
  vm.runInContext(DEFAULTS_CUT + "\n" + SKILLS_BLOCK + "\n" + CHAT_CUT + "\n" + SEND_CUT + "\n" + DRAWER_CUT + "\n" + REPLY_CUT + "\n" +
    "globalThis.__probe = {get skillsInfo() { return skillsInfo; }, set skillsInfo(v) { skillsInfo = v; },\n" +
    "  get drawerSkills() { return drawerSkills; }, set drawerSkills(v) { drawerSkills = v; },\n" +
    "  get skillsHeld() { return skillsHeld; }, set skillsHeld(v) { skillsHeld = v; }};\n", ctxt, {filename: "app-harness.js"});
  const inner = ctxt.__probe;                        // closes over the block's own let bindings
  const probe = {sent, toasts, calls, els, focused, doc: docEl,
    get skillsInfo() { return inner.skillsInfo; }, set skillsInfo(v) { inner.skillsInfo = v; },
    get drawerSkills() { return inner.drawerSkills; }, set drawerSkills(v) { inner.drawerSkills = v; },
    get skillsHeld() { return inner.skillsHeld; }, set skillsHeld(v) { inner.skillsHeld = v; },
    get served() { return servedList; }, set served(v) { servedList = v; },
    hold: () => { holdSkills = true; }, release: () => { holdSkills = false; for (const r of held.splice(0)) r(); }};
  return {ctxt, probe, sent, toasts, calls, els, loadSkills: () => ctxt.loadSkills(),
    // the composer's own submit, with the box's text as the payload: the page's own send()
    ask: async (text = "A question") => ctxt.send({text, images: [], files: []}),
  };
}

async function names_live_on_the_first_text_question() {
  const imageJob = {role: "user", imageTask: true, text: "a cat", time: 1};
  const q = {role: "user", text: "hello", time: 2};
  assert.equal(H.firstQuestion([imageJob]), null);
  assert.equal(H.firstQuestion([imageJob, q]), q);
  assert.equal(H.firstQuestion([{role: "assistant", text: "x"}]), null);
  same(H.chatSkills([{role: "user", text: "q", skills: ["a", 5, null, {}, ["b"], "b"]}], null).use, ["a", "b"]);
  same(H.chatSkills([{role: "user", text: "q", skills: "a"}], null), {use: [], gone: []});
  // app.js: an image job at the start does not stop the next text question from carrying the skills
  const h = harness({served: [{name: "a", description: "d", size: 10}], settings: {skills: ["a"]}});
  h.ctxt.messages.push(imageJob, {role: "assistant", text: "pic", time: 1});
  same(h.ctxt.newQuestionSkills(), ["a"]);
  await h.ask("now text");
  same(h.ctxt.messages[2].skills, ["a"]);
  same(h.sent[0].strata_skills, ["a"]);
}

function store_and_branch_keep_them() {
  const q = {role: "user", text: "q", skills: ["a", "b"], images: [{name: "p", url: "data:image/png;base64,x"}], time: 1};
  const a = {role: "assistant", text: "ok", time: 2};
  same(H.cleanMessages([q, a])[0].skills, ["a", "b"]);
  same(H.branch({id: "c1", title: "t", messages: [q, a]}, [q, a], 2, "Branch of t").messages[0].skills, ["a", "b"]);
  same(H.regenerate([q, a], 1).keep[0].skills, ["a", "b"]);
}

async function no_skills_no_new_field() {
  const h = harness({});                              // default settings, no skills anywhere, list not known
  same(h.ctxt.newQuestionSkills(), []);
  await h.ask();
  same(Object.keys(h.sent[0]).sort(), ["messages", "model", "reasoning_effort", "stream"]);
  // an empty list on the server is the same for the request, and it is a state of its own
  h.probe.served = [];
  await h.loadSkills();
  same(h.probe.skillsInfo, {skills: [], limit: 64000});
  same(h.ctxt.skillNames(), []);
  same(h.ctxt.newQuestionSkills(), []);
}

async function a_started_chat_keeps_its_skills() {
  const h = harness({served: [{name: "a", size: 10}, {name: "b", size: 10}], settings: {skills: ["a", "b"]}});
  await h.loadSkills();
  await h.ask("first");
  same(h.ctxt.messages[0].skills, ["a", "b"]);
  same(h.sent[0].strata_skills, ["a", "b"]);
  h.ctxt.settings.skills = ["b", "a"];                // the person changed the switches and pressed Apply
  await h.ask("second");
  same(h.sent[1].strata_skills, ["a", "b"], "the stored order, not the new switch state");
  same(h.ctxt.messages[0].skills, ["a", "b"]);
}

async function a_gone_skill_is_left_out_with_one_warning() {
  const h = harness({served: [{name: "b", size: 10}], settings: {skills: ["b"]}});
  await h.loadSkills();
  h.ctxt.messages.push({role: "user", text: "q", skills: ["a", "b"], time: 1});
  await h.ctxt.generateReply();
  same(h.sent[0].strata_skills, ["b"]);
  same(h.toasts, [["warn", "Skill not available", "a: this chat goes on without it."]]);
  same(h.ctxt.messages[0].skills, ["a", "b"], "the stored names stay");
  await h.ask("second");
  same(h.sent[1].strata_skills, ["b"]);
  assert.equal(h.toasts.length, 1, "one warning per chat");
  h.ctxt.messages = [{role: "user", text: "q2", skills: ["a", "b"], time: 2}];   // a second chat warns again
  await h.ctxt.generateReply();
  assert.equal(h.toasts.length, 2);
  same(h.sent[2].strata_skills, ["b"]);
  // two lost names are named together, in one toast
  h.ctxt.messages = [{role: "user", text: "q3", skills: ["a", "x", "b"], time: 3}];
  await h.ctxt.generateReply();
  same(h.toasts.at(-1), ["warn", "Skill not available", "a, x: this chat goes on without them."]);
}

async function an_older_late_answer_is_dropped() {
  const h = harness({served: [{name: "a", size: 10}]});
  h.probe.hold();
  const first = h.loadSkills();
  h.probe.served = [{name: "b", size: 10}];
  await h.loadSkills();
  same(h.probe.skillsInfo, {skills: [{name: "b", size: 10}], limit: 64000});
  h.probe.release();
  await first;
  same(h.probe.skillsInfo, {skills: [{name: "b", size: 10}], limit: 64000}, "the older answer is dropped by the version");
}

async function an_unknown_list_sends_all_names() {
  const h = harness({settings: {skills: ["a", "b"]}});   // skillsInfo stays null: GET /skills never answered
  assert.equal(h.probe.skillsInfo, null);
  assert.equal(h.ctxt.skillNames(), null);
  same(h.ctxt.newQuestionSkills(), ["a", "b"]);
  await h.ask();
  same(h.ctxt.messages[0].skills, ["a", "b"]);
  same(h.sent[0].strata_skills, ["a", "b"]);
  h.ctxt.messages = [{role: "user", text: "q", skills: ["a", "b"], time: 1}];    // an old chat: every stored name is sent
  await h.ctxt.generateReply();
  same(h.sent[1].strata_skills, ["a", "b"]);
}

async function a_late_answer_keeps_the_clicks() {
  const h = harness({served: [{name: "alpha", description: "d", size: 10}, {name: "beta", description: "e", size: 20}]});
  await h.loadSkills();
  assert.equal(h.els["skills-group"].hidden, false);
  const list = h.els["skills-list"];
  const alphaRow = list.querySelectorAll("button[role=switch]")[0];
  list.onclick({target: {closest: () => alphaRow}});   // one handler on the container
  same([...h.probe.drawerSkills], ["alpha"]);
  assert.equal(alphaRow.attrs["aria-checked"], "true");
  h.probe.served = [{name: "alpha", size: 10}, {name: "beta", size: 20}, {name: "gamma", size: 30}];
  await h.loadSkills();                                // a late answer: the rows are rebuilt from drawerSkills
  const rows = list.querySelectorAll("button[role=switch]");
  assert.equal(rows.length, 3);
  assert.equal(rows[0].attrs["aria-checked"], "true", "the click survived the rebuild");
  h.probe.served = [{name: "beta", size: 20}, {name: "gamma", size: 30}];        // a chosen name not on screen is kept
  await h.loadSkills();
  same([...h.probe.drawerSkills], ["alpha"]);
  h.probe.served = [{name: "alpha", size: 10}, {name: "beta", size: 20}];
  await h.loadSkills();
  assert.equal(list.querySelectorAll("button[role=switch]")[0].attrs["aria-checked"], "true");
  const before = list.innerHTML;                       // an unchanged list is not rebuilt
  h.probe.drawerSkills = new Set(["beta"]);
  await h.loadSkills();
  assert.equal(list.innerHTML, before, "the rows were not rebuilt");
  const patched = list.querySelectorAll("button[role=switch]");
  assert.equal(patched[0].attrs["aria-checked"], "false");
  assert.equal(patched[1].attrs["aria-checked"], "true");
}

async function too_many_bytes_never_block_a_chat() {
  const served = [{name: "a", size: 30000}, {name: "b", size: 30000}, {name: "c", size: 10000}];
  const h = harness({served, settings: {skills: ["a", "b", "c"]}});
  await h.loadSkills();
  await h.ask();                                       // a new chat stores only what fits, the request sends it
  same(h.ctxt.messages[0].skills, ["a", "b"]);
  same(h.sent[0].strata_skills, ["a", "b"]);
  const old = harness({served, settings: {skills: []}});   // a chat whose stored names no longer fit (the file grew)
  await old.loadSkills();
  old.ctxt.messages = [{role: "user", text: "q", skills: ["a", "b", "c"], time: 1}];
  await old.ctxt.generateReply();
  same(old.sent[0].strata_skills, ["a", "b"]);
  same(old.toasts, [["warn", "Skill not available", "c: this chat goes on without it."]]);
  same(old.ctxt.messages[0].skills, ["a", "b", "c"], "the stored names stay");
  await old.ctxt.generateReply();
  assert.equal(old.toasts.length, 1, "one warning per chat");
  same(old.sent[1].strata_skills, ["a", "b"]);
  // the server's own limit, when it sends one, replaces the page's 64,000; one that is not a number does not
  const small = harness({served: [], settings: {skills: ["a", "b", "c"]}});
  small.probe.served = {skills: [{name: "a", size: 30000}, {name: "b", size: 30000}, {name: "c", size: 10000}], limit: 45000};
  await small.loadSkills();
  await small.ask();
  same(small.ctxt.messages[0].skills, ["a", "c"], "the server's limit: b does not fit, c does");
  const str = harness({served: [], settings: {skills: ["a", "b", "c"]}});
  str.probe.served = {skills: [{name: "a", size: 30000}, {name: "b", size: 30000}, {name: "c", size: 10000}], limit: "45000"};
  await str.loadSkills();
  await str.ask();
  same(str.ctxt.messages[0].skills, ["a", "b"], "a limit that is not a number falls back to 64,000");
}

async function a_gone_skill_keeps_a_switch_to_turn_it_off() {
  const h = harness({served: [{name: "beta", size: 10}, {name: "big", problem: "too long for the server"}],
                     settings: {skills: ["alpha", "beta"]}});
  h.ctxt.loadDrawer(h.ctxt.settings);                  // the drawer opens: the chosen names are remembered
  await h.loadSkills();
  const list = h.els["skills-list"];
  const rows = () => list.querySelectorAll("button[role=switch]");
  const alpha = rows()[2];                             // a chosen name the server does not list any more
  assert.ok(list.innerHTML.includes("not on this server now"), "the ghost row's text");
  assert.equal(alpha.attrs["aria-checked"], "true");
  assert.ok(!alpha.disabled, "it can be switched off");
  assert.equal(rows()[1].disabled, true, "a skill with a problem, off at open: its switch is disabled");
  same(h.ctxt.skillNames(), ["beta"], "a skill with a problem is not usable");
}

async function a_new_chat_warns_for_the_names_it_loses() {
  const h = harness({served: [{name: "a", size: 60000}, {name: "b", size: 30000}, {name: "c", size: 10000}],
                     settings: {skills: ["a", "b", "c"]}});
  await h.loadSkills();
  await h.ask();                                       // a new chat: b and c do not fit next to a
  same(h.ctxt.messages[0].skills, ["a"]);
  same(h.toasts, [["warn", "Skill not available", "b, c: this chat goes on without them."]]);
  h.probe.served = [{name: "b", size: 10}];            // later the server loses "a": the chat is not warned again
  await h.loadSkills();
  await h.ask("second");
  assert.equal(h.toasts.length, 1, "one warning per chat");
  assert.ok(!("strata_skills" in h.sent[1]));
  // a name the server lost and one it marks with a problem are named too, in the stored order
  const lost = harness({served: [{name: "b", size: 10}, {name: "big", problem: "too long for the server"}],
                        settings: {skills: ["gone", "big", "b"]}});
  await lost.loadSkills();
  await lost.ask();
  same(lost.ctxt.messages[0].skills, ["b"]);
  same(lost.toasts, [["warn", "Skill not available", "gone, big: this chat goes on without them."]]);
}

async function a_click_never_rebuilds_and_never_disables() {
  const h = harness({served: [{name: "beta", size: 10}, {name: "big", problem: "too long for the server"}],
                     settings: {skills: ["alpha", "beta", "big"]}});
  h.ctxt.loadDrawer(h.ctxt.settings);                  // the drawer opens: the chosen names are remembered
  await h.loadSkills();
  const list = h.els["skills-list"];
  const rows = () => list.querySelectorAll("button[role=switch]");
  assert.equal(rows().length, 3);
  assert.ok(list.innerHTML.includes("not on this server now"), "the ghost row is there");
  const alpha = rows()[2], big = rows()[1];
  list.onclick({target: {closest: () => alpha}});      // switch the ghost row off
  assert.equal(alpha.attrs["aria-checked"], "false");
  assert.equal(rows().length, 3, "the click did not rebuild: the row stays");
  assert.ok(!alpha.disabled, "and stays usable");
  list.onclick({target: {closest: () => big}});        // switch the skill with a problem off
  assert.ok(!big.disabled, "a click never disables");
  h.ctxt.loadDrawer(h.ctxt.settings);                  // the drawer opens again: the choice is read from the settings anew
  assert.equal(rows()[2].attrs["aria-checked"], "true", "the row is on again");
  h.probe.focused.length = 0;
  h.probe.doc.active = {dataset: {skill: "beta"}};
  h.probe.served = [{name: "beta", size: 10}, {name: "big", problem: "too long for the server"}, {name: "gamma", size: 30}];
  await h.loadSkills();                                // a late answer rebuilds the list
  same(h.probe.focused, ["beta"], "the focus is back on the button with the same data-skill");
  // saved as off: when the drawer opens again with the very same list, a skill with a problem cannot be switched on again
  const p = harness({served: [{name: "big", problem: "too long for the server"}], settings: {skills: ["big"]}});
  p.ctxt.loadDrawer(p.ctxt.settings);
  await p.loadSkills();
  const its = () => p.els["skills-list"].querySelectorAll("button[role=switch]")[0];
  p.els["skills-list"].onclick({target: {closest: its}});
  assert.ok(!its().disabled && its().attrs["aria-checked"] === "false", "switched off, and still usable");
  p.ctxt.loadDrawer({...p.ctxt.settings, skills: []});
  assert.equal(its().disabled, true, "now it is off for good");
}

async function a_refused_list_is_reread_before_the_error() {
  const h = harness({served: [{name: "a", size: 10}], settings: {skills: ["a"]}});
  await h.loadSkills();
  h.ctxt.messages.push({role: "user", text: "q", skills: ["a"], time: 1});
  h.ctxt.fetch = async (_u, o) => { h.sent.push(JSON.parse(o.body));
    return {ok: false, status: 400, json: async () => ({error: {message: "strata_skills: unknown skill 'a'"}})}; };
  h.probe.served = [];                                 // what the reread will find
  await h.ctxt.generateReply();
  same(h.probe.skillsInfo, {skills: [], limit: 64000}, "the list was read again before the error was recorded");
  assert.match(h.ctxt.messages[1].error, /^strata_skills/);
  assert.equal(h.ctxt.messages.length, 2, "the question stays in the chat");
  await h.ask("second");                               // the next question goes by the new list
  assert.ok(!("strata_skills" in h.sent[1]), "the next question sends no skills");
  same(h.toasts.filter((t) => t[0] === "warn").length, 1, "one warning for the name the list lost");
}

async function a_refused_skill_list_is_not_a_bad_picture() {
  const h = harness({served: [{name: "a", size: 10}], settings: {skills: ["a"]}});
  await h.loadSkills();
  h.ctxt.messages.push({role: "user", text: "q", skills: ["a"], images: [{name: "p", url: "data:image/png;base64,x"}], time: 1});
  h.ctxt.fetch = async (_u, o) => { h.sent.push(JSON.parse(o.body));
    return {ok: false, status: 400, json: async () => ({error: {message: "strata_skills: unknown skill 'a'"}})}; };
  await h.ctxt.generateReply();
  await new Promise((r) => setImmediate(r));
  assert.match(h.ctxt.messages[1].error, /^strata_skills/);
  assert.equal(h.ctxt.messages.length, 2, "the question is not pulled back out of the chat");
  assert.ok(h.calls.includes("skills"), "the page reads the list again so the next question works");
}

async function the_page_pins() {
  const SKILLS_BLOCK = blockCut();
  // DEFAULTS gains skills before chatList; the drawer fills its choice from the settings, Apply reads it back
  assert.ok(src.includes('skills: [], chatList: false, chatEdit: false, whileBusy: "wait"'), "DEFAULTS: skills before chatList");
  assert.ok(/drawerSkills = new Set\(s\.skills \|\| \[\]\)/.test(cutOf(src, "function loadDrawer(", '// "Use for other apps too"')) &&
            /skillsHeld = new Set\(drawerSkills\)/.test(cutOf(src, "function loadDrawer(", '// "Use for other apps too"')),
            "loadDrawer fills drawerSkills and remembers the names that were on");
  assert.ok(cutOf(src, '$("s-apply").onclick', "// the engine was started").includes("skills: [...drawerSkills]"),
            "Apply reads the drawer's choice");
  assert.ok(cutOf(src, "async function send(payload)", "const canFinishFromThinking").includes("newQuestionSkills()") &&
            cutOf(src, "async function send(payload)", "const canFinishFromThinking").includes("skillsWarned.add(user)"),
            "send() puts the skills on the first question and warns for the names it loses");
  // the list is read where the tools are, and again once health answers while it is still unknown
  assert.equal((src.match(/loadHealth\(\)\.then\(\(\) => \{ loadMcp\(\); loadSkills\(\); \}\);/g) || []).length, 2,
               "poll and start both read the list after health");
  assert.ok(cutOf(src, "async function loadHealth", "// ------------------------------------------------------------------ Monitor")
            .includes("if (skillsInfo === null) loadSkills();"), "a server that was down: the list is read once health answers");
  assert.ok(cutOf(src, "function openDrawer", "function cycleFocus").includes("loadSkills()"), "the drawer reads the list when it opens");
  const reset = cutOf(src, "function resetModelInfo", "function thinkingForFamily");
  assert.ok(reset.includes("skillsInfo = null;") && reset.includes("skillsVersion++") && reset.includes("renderSkills()"),
            "a model change forgets the list, raises the version and redraws");
  // the meta line reads the stored names the way the requests do, so a broken field cannot stop the page
  const msgEl = cutOf(src, "function msgEl(", "// One MCP tool call");
  assert.ok(msgEl.includes("StrataHistory.chatSkills([m], null).use") && msgEl.includes('sk.length ? ` · Skills: ${sk.join(", ")}` : ""'),
            "msgEl reads the stored names with chatSkills and shows them");
  const css = readFileSync(path.join(__dirname, "web", "app.css"), "utf8");
  assert.ok(css.includes(".skill-row .st-toggle { flex: none; }") && /\.skill-row__text \{[^}]*min-width: 0/.test(css),
            "a long description does not squeeze the switch");
  assert.ok(!/\btr\(/.test(SKILLS_BLOCK), "the new texts are English only, the block never translates");
  // index.html: the group sits before the Chats group, starts hidden, its texts are pinned and not translated
  const group = cutOf(html, "skills-group", '<div class="drawer-group" role="group" aria-labelledby="g-chats">');
  assert.ok(group.includes("drawer-group") && group.includes("skills-note"), "one group with its note");
  assert.ok(group.includes(">Skills</h3>"), 'the title is "Skills"');
  assert.ok(group.includes("Instructions the model follows in every new chat. A chat that has started keeps its skills."),
            "the note's text");
  assert.ok(group.includes("hidden") && !group.includes("data-i18n"), "hidden, and no translations for the new texts");
  assert.ok(html.indexOf("skills-group") < html.indexOf('aria-labelledby="g-chats"'), "the group is before Chats");
  // every server text is escaped (name, description, problem, and every attribute), the direction is per text, a
  // problem's switch is disabled while it is off
  const h = harness({served: [{name: '"x" <img src=x>', description: '"d" <img src=x>', size: 5},
                              {name: "big", problem: '"p" <img src=x>'}]});
  await h.loadSkills();
  const rows = h.els["skills-list"].innerHTML;
  assert.ok(!rows.includes("<img"), "no tag survives from the server's texts");
  assert.ok(rows.includes('&quot;x&quot; &lt;img src=x&gt;') && rows.includes('aria-label="&quot;x&quot; &lt;img src=x&gt;"') &&
            rows.includes('data-skill="&quot;x&quot; &lt;img src=x&gt;"'), "the name, its label and its switch's key are escaped");
  assert.ok(rows.includes('&quot;d&quot; &lt;img src=x&gt;') && rows.includes('&quot;p&quot; &lt;img src=x&gt;'),
            "the description and the problem are escaped");
  assert.ok(rows.includes('<strong dir="auto">') && rows.includes('note muted small" dir="auto"') &&
            !rows.includes('<div class="skill-row" dir="auto"'), "the direction is on the texts, not on the row");
  assert.ok(rows.includes("5 B") && rows.includes(" disabled"), "the size, and a problem's switch disabled while it is off");
  same(h.ctxt.skillNames(), ['"x" <img src=x>'], "a skill with a problem is not usable");
}

const cases = [names_live_on_the_first_text_question, store_and_branch_keep_them, no_skills_no_new_field,
  a_started_chat_keeps_its_skills, a_gone_skill_is_left_out_with_one_warning, an_unknown_list_sends_all_names,
  a_late_answer_keeps_the_clicks, too_many_bytes_never_block_a_chat, a_new_chat_warns_for_the_names_it_loses,
  a_gone_skill_keeps_a_switch_to_turn_it_off, a_click_never_rebuilds_and_never_disables, an_older_late_answer_is_dropped,
  a_refused_list_is_reread_before_the_error, a_refused_skill_list_is_not_a_bad_picture, the_page_pins];
(async () => {
  for (const fn of cases) { await fn(); console.log("ok - " + fn.name); }
  console.log(cases.length + " skill cases passed");
})().catch((e) => { console.error(e); process.exitCode = 1; });
