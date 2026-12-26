# Design: Add skills to the web chat

One new server module, one new endpoint, one request field, and a drawer section on the page. Every check below was
verified against the code at `main` (commit `4a068ec3d`); line numbers are that checkout's.

## Answers the plan must give (with proof)

**1. Default folder and override.** The default skills folder is `<folder of the run config>/skills/` — the folder where
`strata-<model>.json` lives. Proof: every real launch passes `--config` (`terminal/strata_control/run_shortcuts.py:12`
matches `"--engine" "strata" "--config" "<path>" "--port" N`), so the config's folder always exists; it is the
person's own space that survives a model/preset change (different `strata-<model>.json` in the same folder) and an
update of Strata (the data folder is outside the code). The same idea is already used for the built-in MCP server
(`builtin_strata_server`, `terminal/serve/mcp.py:69-78`: "the Strata folder the tools work in is the folder that config
is in"). Override: one config key, `"skills": {"folder": "<path>"}`, read at start next to `hub_from_config`
(`server.py:12514`). No **lists, registers or snapshots need changing**: the key is a user key — setup never writes it,
so it is not in `SETUP_KEYS` (`terminal/setup.py:8299`), `carry_over` keeps it when setup runs again
(`setup.py:8322-8325`), the snapshot step compares only what the entry points write (`terminal/tests/snapshot/
test_entry_points_agree.py:28-31` reads golden `config_file` entries that setup produced), and the Settings view
(`GET /config`, `server.py:9988`, `runconfig.py`) is not touched — a machine-local path is not a web-editable setting.
A `skills` block of the wrong shape is a `SystemExit` before the model loads, like a bad `mcp_servers` entry
(`mcp.py:810-821`); a `folder` that does not exist is **not** an error — there are simply no skills.

**2. System message together with tools.** All ten families accept a system message together with tools. Proof:
`ChatTemplate._detect_caps` probes every loaded template for `supports_system_role` and `supports_tools`
(`terminal/serve/frontend.py:226-356`, one branch per family, rendering `[system, user]` and a tools prompt); family
tests pin both True — Hy4 (`test_hy4_dialect.py:129`), Ling-3.2 (`test_ling32_dialect.py:176`), NemoChonk
(`test_nemochonk_dialect.py:267`), DSV-4.1 (`test_dsv41_1214.py:29-36`); the MCP tool loop already renders a
system + developer + user conversation **with** MCP tools (`test_mcp.py:536-544`,
`test_max_rounds_non_stream_with_existing_system`). Qwen3.6 is served through the same `ChatTemplate` with its pack's
own `chat_template.jinja` (same caps probe; `test_q36_config.py`). Rule if a future template refuses it: the request
fails with the template's own 400 (`TemplateRequestError` → 400, `frontend.py:49-51`) and the chat works with the skill
switched off. No fallback machinery is built.

**3. Request already has a system message.** One system message, the skill text first. The server merges into the first
message when it is a system message: string content → `skill_text + "\n\n" + existing`; list content → the skill text is
prepended as a first `{"type": "text", ...}` part. Otherwise a new system message is prepended at index 0. Late system
messages still go through `_late_system_to_user` (`frontend.py:832-836`) as today. Note: `ENV_TO_USER` is off by default
(`frontend.py:798-803`) and its regex searches the first system message, so the merge does not change its behaviour.

**4. When is `SKILL.md` read?** At each request: `GET /skills` re-scans the folder, and a chat request reads only the
named skills' files. An edited file takes effect on the next turn; because the skill **list** of a chat is fixed
(page-side, see 6), the only way the head changes is an edit on disk — then the engine re-reads the whole chat
(prompt-cache miss). That is documented in `docs/DETAILS.md`, not hidden.

**5. Size limits.** `SKILL_MAX_BYTES = 16 KiB` per `SKILL.md`, `SKILLS_MAX_BYTES = 64 KiB` together for the switched-on
skills of one request. `GET /skills` always lists every skill with its size, so the person can see why; a request that
names an over-cap skill, or whose skills sum over the total, is a 400 with the numbers in the sentence
(`skills: SKILL.md of "x" is 40960 bytes, more than the 16384-byte limit`).

**6. Where the chat keeps its skills.** The chat record is `{id, title, time, messages, parent?}` (`H.newChat`,
`terminal/serve/web/history.js:14`; created in `startChat`/`addChat`, `chats-ui.js:306-320`; persisted with
`persist(H.cleanChat(c))`, which spreads the record). New optional field `chat.skills: ["name", …]`, written at the
chat's **first send** (in `generateReply`, before the body is built) from the saved switches, never changed afterwards.
`app.js` and `chats-ui.js` share top-level `let` bindings (classic scripts; `index.html:404` loads `chats-ui.js` before
`app.js`), so `generateReply` can set `chat.skills`. Export as Markdown (`app.js:2265`) and import
(`H.parseChatMarkdown`, `history.js:168`) build fresh records without the field — an exported chat starts without
skills. `share.js` snapshots are Monitor shares, not chats. Old chats without the field behave as "no skills".
A branch inherits the parent's `skills` (one line at the branch site, `chats-ui.js:653`).

**7. Languages.** Ten: en, de, fr, es, ja, ko, pt, ru, zh, he (`i18n.js` `LANGS`, catalogs in `web/locales/*.json`).
The test that fails when a string is missing: `test_web_i18n.py::Catalogs::test_catalogs_are_complete`
(`test_web_i18n.py:104`, calls `tools/web_i18n.check()`). Three new keys: `drawer.skills`, `drawer.skillsNote`,
`chat.skillsMissing` — added to all ten catalogs in the same PR.

**8. Byte-for-byte proof without a real model.** Copy the `MaxTokens` harness (`test_server.py:84-99`):
`RecordingEngine` + `ByteTokenizer` + `ChatTemplate(ROOT / "serve/chat_template.jinja")` + `serve(svc, port=0)`.
`RecordingEngine` records every rendered prompt, so the test asserts: (a) the prompt with `strata_skills` equals the
baseline prompt with the skill system message prepended; (b) without the field the prompt is byte-identical to a
baseline server run without a skills folder; (c) turn two's prompt `startswith` turn one's — the same check the desktop
pins in `app/host/tests/skill-head.test.mjs`. The remote-engine case reuses the `test_remote.py` fake-upstream harness
and asserts the forwarded body carries the merged system message.

## Architecture

```mermaid
flowchart LR
    A["web page (drawer switches)"] -->|"GET /skills"| B["skills.py: find_skills()"]
    A -->|"body.strata_skills"| C["_openai (server.py:10872)"]
    C -->|"insert system msg into req[messages]"| D["openai_to_messages"]
    C -->|"remote: forwards req"| E["remote_openai (remote.py:444)"]
    D --> F["local engine template"]
    D --> G["run_with_mcp (server.py:8947)"]
    B -->|"name/description/size only"| A
```

### New module `terminal/serve/skills.py` (standard library only)

Python rewrite of the desktop's parser (`app/host/server/skill-files.mjs:77-96`, `parseSkillFile`), not a copy:

- `parse_skill_header(text) -> {name, description, body}`: strip a BOM, CRLF → LF, optional `---` frontmatter block
  (`^---\n…\n---\n?`), case-insensitive `name`/`description` keys, continuation lines while indented or empty,
  `|`/`>` block scalars, quoted values via `json.loads` (single-quote fallback). No frontmatter → whole text is body.
- `find_skills(folder) -> list[Skill]`: direct subfolders of `folder` that contain `SKILL.md`; the folder name is the
  skill's identity; every candidate dir and its `SKILL.md` must resolve inside the folder root (symlinks out are
  refused, same rule as `subtree_file`, `test_web_i18n.py:48-63`); nothing else in the folder is read or served.
- `from_config(cfg, config_path) -> SkillRegistry | None` (None = no folder → no skills).
- `SkillRegistry.status() -> {"skills": [{"name", "description", "size"}]}` sorted by name; `resolve(names) ->
  list[Skill]` raises `ValueError` (→ 400, as `require_messages` already does) for: not a list of strings, unknown
  name, over-cap skill, over-cap total; `instructions_text(chosen) -> str` = `"Skill: <name>\n<body>"` joined by
  `"\n\n"` (the desktop's shape, `skill-selection.mjs:69-71`), empty-body skills contribute nothing.

### Server wiring (4 small edits in `server.py`)

1. `Service.__init__` (next to `self.mcp = None`, `server.py:5687`): `self.skills = None`.
2. `_main` (next to `svc.mcp = hub`, `server.py:12981`): `svc.skills = skills.from_config(cfg, a.config)` — works for
   `--engine remote` too: the front-end owns `req` and can merge before forwarding.
3. `do_GET` (next to `/mcp`, `server.py:9992-9996`):
   `if path == "/skills": if self._authorized(): self._json(200, svc.skills.status() if svc.skills else {"skills": []})`
   — same access rule as `GET /mcp`; the answer carries no paths, and there is no endpoint that serves skill files.
4. `_openai` (after the `with_shared`/grammar checks, before `openai_to_messages`, `server.py:10881`): if
   `req.get("strata_skills")` is a non-empty list, `chosen = svc.skills.resolve(...)` (ValueError → 400), merge the
   system message into `req["messages"]` (rule 3 above), and let everything downstream see it: `openai_to_messages`
   → local template; `remote_openai` forwards the modified body (`remote.py:444`, call site `server.py:10944-10951`);
   `run_with_mcp` re-renders the same `messages` every tool round (`server.py:8947`). Absent field or empty list →
   nothing, byte for byte.

### The page (mirrors the MCP switch)

- `loadSkills()`/`renderSkills()` (`app.js`, after `loadMcp` at `app.js:1139-1175`): fetch `metadata("skills")`
  (`metadata`, `app.js:263`), keep `skillsInfo`; hide the rows when the list is empty or the fetch fails (older server,
  404 — same as `loadMcp`'s `if (!r.ok) return`). Drawer open loads it (`app.js:2568`).
- `index.html` after the MCP row (`index.html:358-360`): a small group header row + a container `#skills-rows` for one
  `toggle-row` per skill (title = skill name, sub = its description, a `st-toggle` like `s-mcp`). No skills → hidden.
- Switch state: `settings.skills` = `{name: bool}`, saved on **Apply** like every drawer switch (`s-apply`,
  `app.js:2697-2707`; `store`, `app.js:25-28`), restored by `loadDrawer`; `DEFAULTS.skills = {}` (`app.js:1425`) —
  everything off until switched on; `s-reset` clears it (`app.js:2696`).
- Sending: `body.strata_skills = plan.names` only when non-empty (`app.js:2064` pattern) — the request is
  byte-identical otherwise. `plan = chatSkillPlan(chat, skillsInfo, settings)` also returns `missing` (chat's skills no
  longer in the catalog); the page drops them from the request and toasts `chat.skillsMissing` once per chat, so the
  chat still works.
- Snapshot: on the first send of a chat, `chat.skills ||= onNames()` from the **saved** settings; a chat created before
  the catalog arrives simply starts without skills (deterministic, documented).

## Line budget per file (one PR, target under 600 changed lines)

| File | Budget |
|---|---|
| `terminal/serve/skills.py` (new) | ~120 |
| `terminal/serve/test_skills.py` (new) | ~270 |
| `terminal/serve/web/test_web_skills.py` (new, node extract pattern like `test_web_thinking_rounds.py`) | ~75 |
| `terminal/serve/server.py` | ~40 |
| `terminal/serve/web/app.js` | ~55 |
| `terminal/serve/web/index.html` | ~6 |
| `terminal/serve/web/locales/*.json` (10 files × 3 keys) | ~30 |
| `docs/DETAILS.md`, `docs/FORK.md`, `.github/workflows/fork-check.yml` (add the 2 new test files to the named list, `fork-check.yml:106-120`) | ~35 |

**Cut order if it overflows:** (1) drop the `chat.skillsMissing` toast to a one-line note in the drawer; (2) move the
i18n catalogs for the three keys into the follow-up (the strings stay English in code, the completeness test is not
touched because keys are added with all translations or none). The next ticket would then hold: Anthropic
`/v1/messages` support, a per-skill enable/disable from the Monitor, skill order in the request.

## Codebase notes for the implementer

- `app.js` and `chats-ui.js` are classic scripts sharing top-level `let` bindings; `index.html:404` loads `chats-ui.js`
  before `app.js`. Do not introduce a module system.
- The drawer saves only on Apply; the MCP switch is `settings.mcp` sent as `body.strata_mcp` (`app.js:2064`). Skills
  follow the same flow, but per-skill rows are dynamic — bind their toggles at render time, not in the static loop at
  `app.js:2693-2695`.
- `renderMcp` hides `mcp-card`/`mcp-row` when the server has none (`app.js:1158-1165`); copy that hide pattern for
  skills so "no skills, no difference" holds on the page too.
- `GET /mcp` is the endpoint pattern to copy: `self._authorized()` + `self._json(200, ...)` (`server.py:9992-9996`).
- `RecordingEngine` (`test_server.py`) records prompts; `MockEngine` answers scripted text. Neither touches a GPU.
- ValueError raised in `_openai` becomes a 400 with the message — reuse it for skill errors.
- The desktop's skill parser tests to mirror: `app/host/tests/skill-head.test.mjs`, `skill-frontmatter-multiline-7484.test.mjs`.
- `tools/check`'s `snapshot` step (config snapshot of the four entry points) is **not** part of this PR's fork-check
  list; it stays green because setup does not write the `skills` key.
