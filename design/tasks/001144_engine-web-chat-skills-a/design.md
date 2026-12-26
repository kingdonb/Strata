# Design: Add skills to the web chat, the server half

One new server module, one new endpoint, one request field — and nothing on the page. The web page's switches are a
second ticket, built against the contract in `requirements.md`. Every line number was checked against `main` at
commit `4a068ec3d`; where this checkout differs from the review text, the code wins and the difference is named.

## What changed from the first plan (review findings, verified)

1. **Folder.** Not beside the run config: `strata launch` writes configs to the state folder and a hand start uses the
   install folder or the checkout — one person would see two lists, and a config key is lost on a fresh config or
   `strata models reset`. Instead: `STRATA_SKILLS_DIR` (absolute path, `ValueError` otherwise) or, by default,
   `profiles.profile_dir().parent / "skills"` — the exact pattern of `draft_costs_dir()`
   (`terminal/serve/server_parts/engines.py:1065-1073`); `profiles.profile_dir()` is
   `~/.config/strata/profiles` (`XDG_CONFIG_HOME` aware) and `%APPDATA%\Strata\profiles`
   (`terminal/strata_control/profiles.py:38-45`), so skills live in `~/.config/strata/skills` / `%APPDATA%\Strata\skills`.
2. **The field leaves the request.** `add_to_request` returns a new request dict **without** `strata_skills`, so the
   remote engine host (which gets `req["messages"]` from `remote_openai`, `terminal/serve/remote.py:444`, call site
   `server.py:10944`) never sees it — a host with the same feature could not answer 400 or add the text twice.
3. **Canonical text.** Names are deduplicated and sorted, and every file is decoded the same way (BOM removed, CRLF →
   LF), so the merged system message is byte-identical whatever order the page sends names in — the prompt head, and
   with it the engine's conversation cache, stays stable.
4. **Linked folders and files are followed**, not refused. Many people keep such files as links (dotfiles, ConfigMaps).
   The safety rule is different: a name from a request is only looked up in the list `find()` built, never joined to a
   path.
5. **The own-page rule.** With `"strata_skills" in req`, `_openai` first runs `self._own_page("skills can be used")`
   (`server.py:10530`, the `strata_mcp` gate): only JSON and no foreign Origin, so a foreign page that `cors_origins`
   lets in cannot have a skill read out.
6. **Empty conversation stays a 400.** The client's own list is decoded with `frontend._object_list`
   (`frontend.py:839`) and checked with `frontend.require_messages` (`frontend.py:960`) **before** the skill text is
   merged, so a skill can never hide an empty conversation.
7. **One limit.** `MAX_BYTES = 64_000` for one `SKILL.md` file and for the bodies of all chosen skills together.
8. **NemoChonk's template keeps only the last system message**, so a skill would be lost at the tool-round limit. That
   is an old fault; its fix is ready in PR 273 and is not part of this ticket.

## New module `terminal/serve/skills.py` (standard library only, no PyYAML)

- `MAX_BYTES = 64_000` — the limit for one `SKILL.md`, and for the chosen bodies together.
- `skills_dir() -> Path | None`:
  - `STRATA_SKILLS_DIR`, if set: `Path(...).expanduser()`; a relative path raises `ValueError` with one clear sentence.
  - Otherwise `profiles.profile_dir().parent / "skills"`, with `from strata_control import profiles` **inside the
    function**, as `draft_costs_dir()` does (`engines.py:1065`).
  - `Path.home()` can raise `RuntimeError` when there is no home folder → return `None`.
  - Never creates the folder.
- `parse(text) -> (description, body)`: ports `parseSkillFile` (`app/host/server/skill-files.mjs:77-96`) for the one
  field `description`; every other field is ignored. No front matter, or no closing `---`: empty description, the whole
  text is the body — never an error. A quoted value goes through `json.loads`; if that fails, the raw text is kept.
  Lines are split on `"\n"` only (not `splitlines()`, which also breaks on `\x0b`, `\x0c`, `\u2028` and would change
  the parse).
- `find(folder) -> dict[str, dict]`, sorted by name:
  - The name is the **folder name** in Unicode NFC form (`unicodedata.normalize("NFC", …)`); the front matter's `name`
    field is ignored.
  - Skips: names starting with a dot, names where `str.isprintable()` is false, folders without a regular `SKILL.md`
    (a link to one counts — links are followed), skills with an empty body.
  - Read bytes with `read(MAX_BYTES + 1)`. A file can be under 64,000 bytes and still decode to a body over the
    limit, because one bad byte becomes three bytes of U+FFFD: the limit is checked **twice**, on the bytes read and
    on the UTF-8 size of the decoded body. Over the limit in either case: the skill stays in the list with a
    `problem` text ("too long: the limit is 64,000 bytes") and without a body.
  - Decode UTF-8 with `errors="replace"`, remove one BOM, CRLF → LF, strip blanks around the body.
  - An unreadable skill is skipped; a missing or unreadable folder gives an empty dict. Only `SKILL.md` is ever opened.
- `listing(folder) -> {"limit": 64000, "skills": [...]}`: `limit` is always `MAX_BYTES` (the page half reads it; it is
  answered also when there are no skills); each entry `{"name", "description", "size"}`; `size` is the UTF-8 byte count
  of the **body**; the description is cut to 500 characters; a skill with a problem has `"problem"` instead of
  `"size"`. No disk path anywhere.
- `add_to_request(req, folder) -> dict` — see below.

Files are read at every call, so a new or edited skill needs no restart.

## Server wiring (4 small edits in `server.py`)

1. `Service.__init__`, beside `self.mcp = None` (`server.py:5687`): `self.skills = None` — it holds the folder path;
   tests set it directly.
2. Start-up, beside `hub = hub_from_config(...)` (`server.py:12513`): call `skills_dir()`; turn its `ValueError` into
   `ap.error(...)` (argparse exits 2, the pattern of `server.py:12515`). If `STRATA_SKILLS_DIR` is set and the folder
   does not exist, print one warning line and go on. No log line in any other case — rule 2.
3. Beside `if hub is not None:` (`server.py:12979`), **outside** that block: `svc.skills = <folder from 2>`.
4. `GET /skills` right after the `/mcp` route (`server.py:9992-9996`), same shape:
   `if self._authorized(): self._json(200, skills.listing(svc.skills) if svc.skills else {"skills": []})`.
   A top-level path, not `/v1/`, so `_cors` (`server.py:9609-9628`, headers only on `/v1/*`) adds no CORS headers — a
   foreign page cannot even read the list cross-site.

## The request path: `add_to_request(req, folder)`

Returns a **new** request dict without the field `strata_skills`; it never changes the client's own objects.

1. The field must be a list of strings. `null` or an empty list means no skills → return the dict without the field,
   nothing else done.
2. With names given, `strata_prefix` in the same request is refused: it numbers messages from the start
   (`server.py:7622-7639`, `resolve_prefix` at `7650`), and the skill text in front would put every number off by one.
3. Decode the messages with `frontend._object_list` and run `frontend.require_messages` on the **client's** list, so an
   empty conversation stays a 400.
4. `folder is None` → `ValueError` ("no skills folder on this server"). Every requested name (NFC form) is looked up in
   the dict `find()` built — never joined to a path.
5. Drop duplicates and sort the names (canonical order). Refuse unknown names, skills with a `problem`, and bodies
   totalling more than `MAX_BYTES` — the sum is the sum of the skills' `size` (the UTF-8 body bytes); the
   `## Skill: NAME` headings do not count.
6. Build the text; it holds no date, count or path:

   ```
   The person switched on these skills for this chat. Follow their instructions.

   ## Skill: NAME

   BODY
   ```

   More skills follow after a blank line, each with its own heading.

7. **Merge, never prepend a second system message** — `_late_system_to_user` (`frontend.py:831-836`) turns every system
   message after the first into a user message, which would both hide the skill and change it per turn:
   - Message 0 is `system` or `developer`: put the skill text and a blank line **in front of** its content.
     - String content → `skill_text + "\n\n" + existing`.
     - List of parts → one new text part `{"type": "text", "text": skill_text + "\n\n"}` first.
     - Missing or `null` content → the skill text becomes the content.
     - Any other content type → leave it untouched, so `openai_to_messages`' own check answers it.
   - Message 0 has another role → insert a new `system` message at index 0.

Every refusal is a `ValueError`; the handler already turns it into HTTP 400. Each sentence starts with `strata_skills`,
for example `strata_skills: there is no skill "x" on this server (GET /skills lists them)`.

### Where it hooks in

- `_openai`, right after `req = svc.with_shared(req, "openai")` (`server.py:10872`) and before
  `openai_to_messages(req)` (`server.py:10881`):

  ```python
  if "strata_skills" in req:
      if not self._own_page("skills can be used"):
          return
      req = skills.add_to_request(req, svc.skills)
  ```

  The place matters: the local path then converts the merged list (`openai_to_messages`), the remote path forwards the
  merged `req["messages"]` (`remote.py:444`), and the MCP tool loop re-renders the same merged list every round
  (`run_with_mcp`, `server.py:8947`) — one system message, one skill text, everywhere. `remote.py` needs no change.

- `_tokenize` (`server.py:11287`), in the messages branch, beside the `strata_mcp` refusal (`server.py:11324-11326`):
  refuse a non-empty `strata_skills` with a sentence — the skill text is not counted, so the figure would be too low.
  An empty list or `null` is allowed (the count would not change).

## How the design meets the rules

| Rule | Where it is met |
|---|---|
| 1. byte for byte without the field | `add_to_request` is only entered when the field is present; `NoSkills.test_a_request_without_skills_gives_the_same_prompt` pins it |
| 2. no folder, no log, no field | `skills_dir()` returns `None` silently; no start log unless the env var is set; the route answers `{"skills": []}` |
| 3. same bytes every turn | names deduped and sorted, decode normalised; `Chat.test_same_bytes_in_every_turn` |
| 4. once, everywhere | one merged system message in `req["messages"]`; local, remote and every tool round render that one list |
| 5. host never sees the field | `add_to_request` strips it before `remote_openai` forwards; `Remote.test_the_engine_host_reads_it_once` |
| 6. no name → path, no path out | names only looked up in `find()`'s dict; `listing()` carries name/description/size only |
| 7. access rules | `GET /skills` copies `/mcp`'s `_authorized()` gate; the field copies `_own_page` |
| 8. read-only, only SKILL.md | no write route exists; `find()` opens only `SKILL.md` inside each candidate folder |

## Line budget (aim 400 changed lines, at most 500)

| File | Budget |
|---|---|
| `terminal/serve/skills.py` (new) | ~130 |
| `terminal/serve/server.py` | ~30 |
| `terminal/serve/test_skills.py` (new) | ~230 |
| `docs/DETAILS.md`, `docs/FORK.md`, `.github/workflows/fork-check.yml` | ~45 |

If a step overruns, stop, push what is green, and say so in the task before going on.

## Codebase notes for the implementer

- **Test helpers are imported, not copied**: `from serve.test_mcp import ScriptedEngine, call_script` (ScriptedEngine
  records the engine's token ids per call, `test_mcp.py:40-50`) and `from serve.test_remote import RecordingMock,
  make_server` (`RecordingMock` records prompt *text*, `test_remote.py:45-55`; `make_server` builds
  `Service + serve(port=0)`, `test_remote.py:59-66`). **Never import `ToolLoop` by name** — it is a
  `unittest.TestCase`, and pytest collects imported TestCase subclasses, so its tests would run a second time.
- The remote test copies the `McpToolLoop` precedent (`test_remote.py:356-407`): upstream mock server + front-end via
  `RemoteEngine(upstream_base)`; there the MCP flag never reaches the host's prompts — the skills test asserts the same
  for `strata_skills` and that the skill text is in the host's prompt exactly once.
- `_cors` adds headers only on `/v1/*` paths (`server.py:9609-9628`) — that is why `/skills` must stay top-level.
- `_own_page` (`server.py:10530`) refuses non-JSON (415) and foreign Origin (403); the `strata_mcp` tests show the codes.
- `profiles.profile_dir()` evaluates `Path.home()` eagerly even when `XDG_CONFIG_HOME` is set — the `RuntimeError`
  guard belongs in `skills_dir()`.
- `ap.error(...)` is the established way to end a start with exit 2 and one sentence (`server.py:12515`).
- The NoSkills test sets `svc.skills` with a plain attribute assignment, so it passes on unchanged `main` too (the
  attribute is simply unused there) — that is what makes the Step 1 commit green before any feature code.
- The `strata_mcp` refusal to copy for `_tokenize` is at `server.py:11324-11326`; the messages branch of `_tokenize`
  starts at `server.py:11315`.
- Fork docs anchors: route table row after `GET /mcp` (`docs/DETAILS.md:499`), new section before line 1251 with a link
  in the top list (line 13); `docs/FORK.md`: a row in "What the fork adds" (line 70) with files and an "At a sync"
  note, and the new test file in item 4 (line 240). `.github/workflows/fork-check.yml`: the pytest list, after
  `terminal/serve/test_remote.py` (line 118) — a test not named there never runs in this repository.
