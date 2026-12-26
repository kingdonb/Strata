# Requirements: Add skills to the web chat

Strata's own web page (`terminal/serve/web`, served by `terminal/serve/server.py`) gets **skills**. A skill is a folder
`<name>/SKILL.md`: a short header (`name`, `description`) and plain Markdown instructions. In Chat settings, next to the
switch "Use tools from MCP servers", the person sees one switch per skill. While a skill is on, the model has its text as
standing instructions for the whole chat, and it works together with MCP tools. The desktop app already has skills; this
ticket does not touch it.

## User stories

1. **A person switches a skill on.** They open Chat settings, see one switch per skill (title = skill name, sub = the
   skill's description), switch it on, press Apply. Their next new chat carries that skill's instructions.
2. **An old chat keeps its skills.** A chat opened later uses the skills it was started with. Switches changed later do
   not affect it. If one of its skills is gone from the server, the page says so and the chat still works.
3. **A person adds a skill.** They make a folder next to `strata-<model>.json`, put a `SKILL.md` in it, restart nothing:
   the skill appears in the list the next time the drawer opens.
4. **An API client opts in.** A request to `POST /v1/chat/completions` may send `"strata_skills": ["name", …]`; the
   server puts their text into one system message at the start of the conversation. `GET /skills` lists what exists.
5. **A shared server stays safe.** The page may be open to a whole home network; skills are read-only metadata, and the
   docs say to put nothing secret in a skill.

## Rules that must hold

- **No skills, no difference.** Without the skills folder, or without `strata_skills` in the request, the request, the
  prompt and the page are exactly as before, byte for byte. A test proves it.
- **Everything is off until the person switches it on.**
- **Byte-identical skill text from turn to turn.** Within one chat, turn two's prompt starts with the same bytes as
  turn one's. (The engine re-reads the whole chat — up to a minute on the real pack — when the beginning changes.)
- **Read-only.** The page cannot add, change or delete a skill. Files beside `SKILL.md` are never run and never served.
- **A name from a request never becomes a path.** Names are matched against the list the server made itself. Links
  (symlinks) that lead out of the skills folder are refused.
- **Standard library only.** Nothing new to install.

## Acceptance criteria (Done when)

- [ ] `python -m pytest -q terminal/serve/test_skills.py` passes, covering: header cases (plain, multiline, quoted, CRLF,
      BOM, Unicode folder names), sizes and the size cap, names, symlinks out of the folder, `GET /skills` with and
      without an API key, unknown name → 400, unchanged request without skills, same first bytes on turn two, skills
      together with MCP tools, and the remote engine (the forwarded body carries the system message).
- [ ] The page's tests pass (`test_web_skills.py`, node), including one for a chat that remembers its skills and one for
      a server without skills.
- [ ] Every existing test that touches the changed files still passes; the PR lists the commands and the counts.
- [ ] `python tools/check_no_ggml.py --sources` says 0 problems.
- [ ] The new tests run in `.github/workflows/fork-check.yml`.
- [ ] `docs/DETAILS.md` explains how to add a skill (with a short example) and `docs/FORK.md` lists the difference.

## Out of scope

Typing `/name` in the message box; the model choosing a skill by itself; files beside `SKILL.md`; creating or editing
skills in the page; `app/desktop`, `app/host`; anything under `engine/`; the Anthropic `/v1/messages` endpoint (the page
only posts to `/v1/chat/completions`).

## Open Questions

1. The size caps (16 KiB per skill, 64 KiB total per request) are my proposal. If you would rather have no cap, or
   different numbers, say so — they are two constants in `skills.py`.
2. A skill folder named differently from its header `name` field: the plan makes the **folder name** the skill's identity
   (what `GET /skills` lists and what the request names). OK?
3. A branch of a chat (Rewind → Branch): the plan inherits the parent chat's skill list, because the branch continues the
   same conversation. If you want branches to start without skills, say so.
