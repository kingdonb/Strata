# Requirements: Add skills to the web chat, the server half

Strata's server gets **skills**: folders `<name>/SKILL.md` (a short front-matter header and plain Markdown body) that a
person can put on the machine, listed by `GET /skills` and applied to a chat with `"strata_skills": ["name", …]` in
`POST /v1/chat/completions` — one system message at the start of the conversation, byte-identical in every turn. The
web page gets its switches in a **second ticket**, built by another agent against the contract below; this ticket is
the server half only. The desktop app already has skills and is not touched.

All line numbers are at `main`, commit `4a068ec3d`.

## User stories

1. **An API client opts a chat into skills.** It posts `strata_skills: ["code-review"]`; the model sees the skill's
   instructions as standing instructions for the whole chat, together with MCP tools. An unknown name is a 400 whose
   sentence starts with `strata_skills`.
2. **A person adds a skill without a restart.** They create a folder under the settings folder
   (`~/.config/strata/skills` on Linux and macOS, `%APPDATA%\Strata\skills` on Windows) or set `STRATA_SKILLS_DIR`,
   drop a `<name>/SKILL.md` in it, and `GET /skills` lists it at the next call — files are read at every call.
3. **A shared server stays safe.** `GET /skills` has the access rules of `GET /mcp`; the chat field has the own-page
   rule of `strata_mcp`. Skills are read-only, no answer contains a disk path, and the docs say to put nothing secret
   in a skill.
4. **The page half builds on the contract** (second ticket): one switch per skill from `GET /skills`, the field sent
   only when non-empty.

## The contract with the page half

- `GET /skills` answers `{"limit": 64000, "skills": [{"name", "description", "size"}, …]}`, sorted by name; a
  skill that is too long has `"problem"` instead of `"size"`. No skills: `{"limit": 64000, "skills": []}`. The page
  half reads `limit`.
- `POST /v1/chat/completions` takes `"strata_skills": ["name", …]`. An unknown name is a 400, and the sentence starts
  with `strata_skills`.

## Rules that must hold

1. A request without `strata_skills` gives the same prompt as before, byte for byte.
2. No skills folder means no log line and no new field anywhere.
3. The skill text is byte-identical in every turn of a chat, whatever the order of the names.
4. A skill is in the prompt exactly once: locally, with a remote engine, and in every tool round.
5. The engine host behind a remote front-end never sees the field `strata_skills`.
6. A name from a request never becomes a path. No answer contains a disk path.
7. `GET /skills` has the access rules of `GET /mcp`. The field in a chat request has the own-page rule of `strata_mcp`.
8. Nothing can add, change or delete a skill. No other file in a skill folder is opened, run or served.

## Acceptance criteria (Done when)

- [ ] `.venv/bin/python -m pytest -q -p no:cacheprovider terminal/serve/test_skills.py` passes.
- [ ] `.venv/bin/python -m pytest -q -p no:cacheprovider terminal/serve/test_mcp.py terminal/serve/test_mcp_result_names.py
      terminal/serve/test_remote.py terminal/serve/test_server.py` passes.
- [ ] `.venv/bin/python tools/check --only docs` has no failure that `main` does not have.
- [ ] `.venv/bin/python tools/check_no_ggml.py --sources` says 0 problems.
- [ ] The real server lists a skill and shows no path (`--engine mock` smoke run on the sandbox, `curl /skills`).
- [ ] The same start with a relative `STRATA_SKILLS_DIR` ends with exit code 2 and one clear sentence.
- [ ] `git diff --name-only origin/main...HEAD | grep -E '^(engine|app)/|serve/web/'` prints nothing.

## Out of scope

The page half (drawer switches, per-chat memory, i18n keys — second ticket); `app/desktop`, `app/host`; anything under
`engine/`; the Anthropic `/v1/messages` and `/v1/responses` routes; NemoChonk's keep-only-the-last-system-message fault
(fix ready in PR 273, not part of this ticket); creating or editing skills from the API.

## Open Questions

None — every point of the review was checked against the code and matches (one ±1 line note: `_late_system_to_user`
sits at `frontend.py:831-836` in this checkout).
