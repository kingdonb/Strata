# Implementation Tasks: Carry custom tool calls, tool searches and namespaces through a delegated /v1/responses round

Implementation happens later, in `/home/retro/work/Strata` (kingdonb/Strata fork, `origin`), on a
branch off `main`. Commit subjects: `test(remote): ...` for the red tests, `fix(remote): ...` for the
fix; the commit hook refuses anything else — check the exit code, `| tail` hides its refusal. Push
after every commit. Keep each edit under 60 lines. Write results under `.scratch/`.

- [x] Create the feature branch off the newest `main` (record the commit it was cut from; rebase onto `main` again right before the PR). Cut at `ffcbf92c7`; baseline there: pytest serve/test_remote.py + serve/test_responses.py → 129 passed, 1 skipped, 40 subtests.
- [x] Reproduce: add `DelegatedCallItems(ScriptedBase)` to `terminal/serve/test_remote.py` with the driver that scripts the **real Assembler's** events (design.md), and the three red tests (custom call, tool search, namespaced call). All six new tests red (3 cases + the reviewer's mixed-turn, incomplete and streaming tests); old 51 still green. Commit `0824a8f61`.
- [x] Verify red: the three new tests fail on `main`, and the old suites still pass (51 passed, 5 subtests of test_remote.py with the new class deselected).
- [x] Add the two not-quite-red companions in the same commit: `test_an_incomplete_custom_call_is_not_passed_on` and `test_a_custom_call_streams_as_a_direct_client_sees_it` (both proved red too), plus the reviewer's mixed-turn test — all six red in commit `0824a8f61`.
- [x] Commit `test(remote): reproduce the lost custom calls, tool searches and namespaces of a delegated /v1/responses round` and push. The suite is intentionally red here; stated in the commit body.
- [x] Fix `terminal/serve/remote.py`: import `CALL_ITEMS` + `CLIENT_TOOL_SEARCH` from `serve.responses`, add `_call_name`, widen the `output_item.added` gate to `CALL_ITEMS`, and extend the `output_item.done` handler for `custom_tool_call` (arguments `{"input": <text>}`) and `tool_search_call` (arguments object), keeping the `function_call` path byte-identical. Commit `5bc4abdb0`.
- [x] Verify green: the whole `serve/test_remote.py` + `serve/test_responses.py` run passes (expect baseline + 5 new tests, no skips lost); record the counts with the commit SHA. → 136 passed, 1 skipped, 40 subtests passed (baseline 129 + 7 new tests) @ `5bc4abdb0`.
- [x] Also run `python3 tools/check_no_ggml.py --sources` (0 problems) — the fork check runs it on every PR. → `check_no_ggml sources: 73 files carry provenance wording, 0 problem(s)`.
- [x] Confirm the limits: only `remote.py` + `test_remote.py` changed, under 200 changed lines, `responses.py`/`server.py` untouched → vs `origin/main`: 2 files, 146 insertions(+), 8 deletions(-).
- [x] Commit `fix(remote): pass custom tool calls, tool searches and namespaces through a delegated /v1/responses round` and push → `5bc4abdb0`.
- [x] Write the PR body draft in this specs folder (`pr-body.md`), filling `.github/pull_request_template.md` verbatim and in order.
- [x] Rebase onto the newest `main`, push the feature branch, propose the pull request, then say "ready for review" and stop. Rebased on `origin/main` @ `ffcbf92c7` (up to date, mergeable); branch pushed at `5bc4abdb0`; PR proposal `prp_01mam2zrs9zc54785vkd129b8s` awaiting approval.
- [x] PR #233 opened from this branch; its checks all passed (reported by the user). Waiting on the user's merge; follow-ups after merge: re-check whether anything needs carrying.
