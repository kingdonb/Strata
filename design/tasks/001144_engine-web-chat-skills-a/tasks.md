# Implementation Tasks: Add skills to the web chat

Tests first, then the code that makes them pass. Branch from `main` of `kingdonb/Strata`; one PR titled
`[Engine] serve: skills for the web chat`. Commit after every step (`feat(serve): …`, `test(serve): …`, `docs(serve): …`).

## Server: module and endpoint

- [ ] Write `terminal/serve/test_skills.py` header tests first (plain header, several-line description, `|`/`>` blocks,
      quoted values, CRLF, BOM, no frontmatter, missing fields, Unicode folder names), mirroring
      `app/host/tests/skill-*.test.mjs`; confirm they fail (`test(serve): skills parser cases, red`)
- [ ] Add the tests for names, symlinks out of the folder, size caps and `resolve()` errors, `GET /skills` with and
      without an API key (same access rule as `GET /mcp`, `server.py:9992`), and 400 on an unknown name
- [ ] Write `terminal/serve/skills.py` (stdlib only): `parse_skill_header`, `find_skills`, `from_config`,
      `SkillRegistry.status/resolve`, `instructions_text`; run the header tests green (`feat(serve): skills module`)
- [ ] Wire `server.py`: `svc.skills = None` (`__init__`, near `server.py:5687`), `svc.skills = skills.from_config(...)`
      in `_main` (near `server.py:12981`), the `/skills` GET route (near `server.py:9992`)
- [ ] Add the byte-equality tests with `RecordingEngine` (setup copied from `test_server.py:84-99`): prompt with skills
      = baseline + prepended system message; without `strata_skills` byte-identical to a baseline server; turn two's
      prompt starts with turn one's bytes; skills together with MCP tools (copy the system+tools harness of
      `test_mcp.py:536-544`); remote engine forwards the merged body (`test_remote.py` fake upstream)
- [ ] Implement the `_openai` insertion (after the `with_shared`/grammar checks, before `openai_to_messages`,
      `server.py:10881`) and make the byte-equality tests green (`feat(serve): skills in the chat prompt`)
- [ ] Run `python -m pytest -q terminal/serve/test_skills.py` and `python -m pytest -q terminal/serve/test_server.py
      test_mcp.py test_remote.py test_web_i18n.py`; record counts for the PR

## Page: drawer switches, per-chat memory

- [ ] Write `terminal/serve/web/test_web_skills.py` (node, extract pattern of `test_web_thinking_rounds.py`): a chat
      that remembers its skills (snapshot at first send, missing name dropped + noted, old chat without the field),
      a server without skills (no rows, no field sent), Apply/Reset of `settings.skills`
- [ ] Add `loadSkills`/`renderSkills` to `app.js` (mirror `loadMcp`, `app.js:1139-1175`), the drawer rows after the MCP
      row in `index.html:358`, `chatSkillPlan` + snapshot in `generateReply`, `body.strata_skills` when non-empty,
      branch inherits skills; make the web tests green (`feat(serve): skill switches in the drawer`)
- [ ] Add the three i18n keys (`drawer.skills`, `drawer.skillsNote`, `chat.skillsMissing`) to all ten catalogs in
      `web/locales/`; `python -m pytest -q terminal/serve/test_web_i18n.py` stays green
- [ ] Run `python -m pytest -q terminal/serve/test_web_*.py` and record the counts

## Checks, docs, PR

- [ ] Add `terminal/serve/test_skills.py` and the new web test to the named list in
      `.github/workflows/fork-check.yml` (near `fork-check.yml:106-120`)
- [ ] `python tools/check_no_ggml.py --sources` says 0 problems
- [ ] `docs/DETAILS.md`: how to add a skill (folder beside `strata-<model>.json`, a short `SKILL.md` example), the
      request field, the size caps, "an edited file changes the standing instructions from the next turn";
      `docs/FORK.md`: add the difference to the list
- [ ] Run the fork-check steps that apply here: the new tests, `node --check` on changed JS, the two `test_frontend.py`
      classes, `terminal/tests/snapshot` stays untouched (setup writes no `skills` key)
- [ ] Fill `.github/pull_request_template.md` in order; list every command with its machine and count, then a "Not run"
      list (Metal build, the real 30B pack, sm_120); rebase onto `main` and note the commit; open the PR to
      `kingdonb/Strata` only
