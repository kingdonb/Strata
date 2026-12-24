# Implementation Tasks: Carry custom tool calls, tool searches and namespaces through a delegated /v1/responses round

Implementation happens later, in `/home/retro/work/Strata` (kingdonb/Strata fork, `origin`), on a
branch off `main`. Commit subjects: `test(remote): ...` for the red tests, `fix(remote): ...` for the
fix; the commit hook refuses anything else — check the exit code, `| tail` hides its refusal. Push
after every commit. Keep each edit under 60 lines. Write results under `.scratch/`.

- [x] Create the feature branch off the newest `main` (record the commit it was cut from; rebase onto `main` again right before the PR). Cut at `ffcbf92c7`; baseline there: pytest serve/test_remote.py + serve/test_responses.py → 129 passed, 1 skipped, 40 subtests.
- [x] Reproduce: add `DelegatedCallItems(ScriptedBase)` to `terminal/serve/test_remote.py` with the driver that scripts the **real Assembler's** events (design.md), and the three red tests (custom call, tool search, namespaced call). All six new tests red (3 cases + the reviewer's mixed-turn, incomplete and streaming tests); old 51 still green. Commit `0824a8f61`.
- [~] Fix `terminal/serve/remote.py`: import `CALL_ITEMS` + `CLIENT_TOOL_SEARCH` from `serve.responses`, add `_call_name`, widen the `output_item.added` gate to `CALL_ITEMS`, and extend the `output_item.done` handler for `custom_tool_call` (arguments `{"input": <text>}`) and `tool_search_call` (arguments object), keeping the `function_call` path byte-identical.
- [ ] Verify red: the three new tests fail on `main`, and `../.venv/bin/python -m pytest serve/test_remote.py serve/test_responses.py -q` still shows the baseline counts for the old tests (129 passed, 1 skipped, 40 subtests @ `1ec53015e`).
- [ ] Add the two not-quite-red companions in the same commit: `test_an_incomplete_custom_call_is_not_passed_on` (expected green: the gate already exists for the unpassed call) and `test_a_custom_call_streams_as_a_direct_client_sees_it` (expected red); note which were red in the commit message.
- [ ] Commit `test(remote): reproduce the lost custom calls, tool searches and namespaces of a delegated /v1/responses round` and push. The suite is intentionally red here; state that in the commit body.
- [ ] Fix `terminal/serve/remote.py`: import `CALL_ITEMS` + `CLIENT_TOOL_SEARCH` from `serve.responses`, add `_call_name`, widen the `output_item.added` gate to `CALL_ITEMS`, and extend the `output_item.done` handler for `custom_tool_call` (arguments `{"input": <text>}`) and `tool_search_call` (arguments object), keeping the `function_call` path byte-identical.
- [ ] Verify green: the whole `serve/test_remote.py` + `serve/test_responses.py` run passes (expect baseline + 5 new tests, no skips lost); record the counts with the commit SHA.
- [ ] Also run `python3 tools/check_no_ggml.py --sources` (0 problems) — the fork check runs it on every PR.
- [ ] Confirm the limits: only `remote.py` + `test_remote.py` changed, under 200 changed lines, `responses.py`/`server.py` untouched (`git diff --stat main`).
- [ ] Commit `fix(remote): pass custom tool calls, tool searches and namespaces through a delegated /v1/responses round` and push.
- [ ] Write the PR body draft in this specs folder (`pr-body.md`), filling `.github/pull_request_template.md` verbatim and in order: Problem and result; Related discussion (`n/a — <reason>`); Scope and cleanroom; Approach; Validation (Passed: the pytest counts before/after with SHAs and the machine; Failed: none observed; Not run: no real engine or real model, the two other SSE routes are code-read only, Metal build n/a — Python-only change); Quality and parity (`n/a — <reason>`: no model math changed); Limits (the drift fallback, the non-str input note, "found, not changed" for `_openai_round`/`_anthropic_round`).
- [ ] Say "ready for review" and stop — the coordinator opens the pull request.
