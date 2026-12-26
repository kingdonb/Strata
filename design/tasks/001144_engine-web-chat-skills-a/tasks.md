# Implementation Tasks: Add skills to the web chat, the server half

Server half only — the page is a second ticket against the contract in `requirements.md`. Tests first: the test commit
of a step comes before that step's code commit. Commit and push after every step, also when the next step is small
(`feat(serve): …`, `test(serve): …`, `docs(serve): …`). Branch from `main` of `kingdonb/Strata`; title:
`[Engine] serve: skills for the web chat, the server half`.

## Step 0 — setup

- [x] `tools/fork/sandbox_setup.sh`, then `.venv/bin/python -m pip install -r terminal/requirements-dev.txt`
      (no GPU, no model needed)

## Step 1 — pin today's behaviour (passes on unchanged `main`)

- [x] Create `terminal/serve/test_skills.py` with `NoSkills.test_a_request_without_skills_gives_the_same_prompt`
      (imports `ScriptedEngine, call_script` from `serve.test_mcp`): a temp folder with one skill, `svc.skills` set by
      plain attribute assignment, request **without** the field; the engine's tokens equal the `tokens` of
      `POST /tokenize` for the same body — with and without a client system message (`subTest`)
- [x] Run it on unchanged `main`; it must pass. Commit (`test(serve): pin the prompt without skills`)
- [ ] Add `NoSkills.test_without_the_field_skills_py_is_not_entered` (`add_to_request` and `find` patched to raise;
      the chat still answers 200) — written with Step 2's commit (the module must exist to patch), green at Step 4

## Step 2 — `skills.py`: find and read

- [x] `Files.test_front_matter` first: table of parse cases — one line, wrapped lines, `>`, `|`, both quote kinds, a
      colon in the text, CRLF, BOM, no front matter, no closing `---`, a `---` rule in the body, a bad byte
- [x] `Files.test_which_folders_count`: skipped — no `SKILL.md`, empty body, dot name, plain file; found — a linked
      folder, a linked SKILL.md, a decomposed-Unicode name (NFC key); a missing folder gives an empty dict; `listing`
      answers `limit` also with skills present
- [x] `Files.test_size_limits` (added with the reviewer's second point): the file at the limit passes; over on the
      bytes read is a `problem`; at the limit in bytes but over once decoded (one bad byte → three of U+FFFD) is a
      `problem`
- [x] `Files.test_where_the_folder_is`: the env var, a relative path (`ValueError`), the default folder
      (`profiles.profile_dir().parent / "skills"`), no home folder (`None`)
- [x] Then the code: `terminal/serve/skills.py` — `MAX_BYTES = 64_000`, `skills_dir()`, `parse(text)`, `find(folder)`,
      `listing(folder)` exactly as `design.md` specifies (no PyYAML, lines split on `"\n"` only, links followed, names
      NFC, no path in any answer)
- [x] `.venv/bin/python -m pytest -q -p no:cacheprovider terminal/serve/test_skills.py` green for the Files class.
      Commit the tests before the code (`test(serve): skills folder and front matter`, then
      `feat(serve): skills module`)

## Step 3 — the folder at start, and `GET /skills`

- [x] `Chat.test_get_skills` first: sorted names, description and size, a too-long skill with its `problem`, the temp
      path never in the answer, with an API key no access without it, no CORS header with `cors_origins ["*"]`, no
      folder gives `{"limit": 64000, "skills": []}`
- [x] Then the wiring: `self.skills = None` beside `self.mcp = None` (`server.py:5687`); `skills_dir()` beside
      `hub_from_config` (`server.py:12513`) with `ValueError` → `ap.error(...)` and one warning line for an env folder
      that does not exist; `svc.skills` beside `if hub is not None:` (`server.py:12979`) but outside the block; the
      `GET /skills` route after `/mcp` (`server.py:9992-9996`), outside `/v1/`
- [x] Commit (`test(serve): GET /skills`, then `feat(serve): the skills folder and its route`)

## Step 4 — `strata_skills` in `/v1/chat/completions`

- [x] Chat tests first (one class, table + `subTest`):
      `test_the_skill_starts_the_prompt_once`; `test_it_joins_the_clients_system_message` (string, list of parts,
      `developer`); `test_same_bytes_in_every_turn` (another order and duplicate names give the same prompt; turn 2's
      prompt starts with turn 1's); `test_refusals` (400 and no engine call for a wrong type, an unknown name, `../x`,
      a too-long file, too much together, `strata_prefix`, an empty message list — every sentence starts with
      `strata_skills`); `test_only_from_the_own_page` (415 for `text/plain`, 403 for a foreign `Origin`);
      `test_tokenize_refuses_the_field` (400 with a sentence)
- [x] `WithTools.test_the_skill_is_in_every_round` (two rounds and the limit round: the text once in each prompt;
      harness from `serve.test_mcp`); `Remote.test_the_engine_host_reads_it_once` (front-end has the folder, host has
      none; the host's prompt holds the text once, `strata_skills` never in it, answer 200; harness from
      `serve.test_remote` — `ToolLoop` not imported)
- [x] Then the code: `add_to_request(req, folder)` in `skills.py` (new dict, field stripped, validation order and merge
      rules per `design.md`); the `_openai` hook after `svc.with_shared` (`server.py:10880` in this checkout) with the
      `_own_page` gate before it; the `_tokenize` refusal in the messages branch beside the `strata_mcp` one
- [x] Run: `terminal/serve/test_skills.py` (15 passed, 31 subtests), then `test_mcp.py test_mcp_result_names.py
      test_remote.py test_server.py` (670 passed, 1 skipped, 821 subtests). Commit (`test(serve): strata_skills in the
      chat`, then `feat(serve): skills in the prompt`)

## Step 5 — CI, docs, PR

- [ ] `.github/workflows/fork-check.yml`: add `terminal/serve/test_skills.py` to the pytest list, after
      `test_remote.py` (line 118)
- [ ] `docs/DETAILS.md`: a `GET /skills` row in the route table (after line 499) and a new section "Skills for the web
      chat" before line 1251, linked from the top list (line 13): where the folder is, `STRATA_SKILLS_DIR`, a small
      example file, the limits, read-only from the page, **put nothing secret in a skill — everyone who can open the
      page can use it and have the model read it out**, an edit re-reads each using chat once from the start, other
      files in a skill folder are not used, the desktop app keeps its own skills elsewhere
- [ ] `docs/FORK.md`: one row in "What the fork adds" (line 70) with the files and an "At a sync" note; the new test
      file in item 4 (line 240)
- [ ] `.venv/bin/python tools/check --only docs` — no failure that `main` does not have
- [ ] `.venv/bin/python tools/check_no_ggml.py --sources` — 0 problems
- [ ] Smoke run on the sandbox: `cd terminal && STRATA_SKILLS_DIR=/full/path timeout 60 ../.venv/bin/python -m
      serve.server --engine mock --port 8095 > ../.scratch/skills.log 2>&1 &`, wait for it, then
      `curl -s http://127.0.0.1:8095/skills` — the skill is listed, no path in the answer
- [ ] The same start with a relative `STRATA_SKILLS_DIR` ends with exit code 2 and one clear sentence
- [ ] `git diff --name-only origin/main...HEAD | grep -E '^(engine|app)/|serve/web/'` prints nothing
- [ ] Write the filled pull request template to `.scratch/pr-body.md`: title `[Engine] serve: skills for the web chat,
      the server half`; for every check the exact command, the machine and the count, then a "Not run" list (Metal
      build, the real 30B pack, the page half); say that upstream closed a similar offer (number 1144, October,
      written without a `#`) without merging it and that no code was taken from it; describe the feature only — no
      person, no private machine, no other project
- [ ] Rebase onto `main`, note the commit, and open the PR to `kingdonb/Strata` only
