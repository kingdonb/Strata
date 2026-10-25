# Implementation Tasks: Fix Lifeline Watcher Token Race in Server Suite

- [x] Reproduce first on `main`: `python3 -m unittest serve.test_lifeline -v` (or via the requirements-only venv) — confirm the watcher test fails, so the fix is measured against a red baseline. (Done: on the feature branch at main's commit, the watcher test fails, the other 5 pass, module time 18.4 s.)
- [~] In `serve/lifeline.py`, change `lifeline._start_token` to build the token from `ps -o lstart= -p <pid>` only and return `"" if not out else "s:" + out` (drop the `endswith("Z")` branch together with the `stat=` column).
- [~] In `serve/lifeline.py`, make the same change inside the `_WATCHER` template's `start_of(p)` helper (drop `stat=`, return `None if not out else "s:" + out`), so the recomputed token matches the parent's format.
- [ ] Check for docstring/comment references to the old token contents in `serve/lifeline.py` (the module docstring's "PID, start time" wording stays correct); update only if now inaccurate.
- [ ] Run `python3 -m unittest serve.test_lifeline -v` 3 times — all 6 tests green every time, including `test_the_portable_watcher_ends_the_child_when_the_server_is_killed`.
- [ ] Create the requirements-only venv exactly as the workflow does (`python -m venv …; pip install -r requirements.txt`) and run the full suite `python -m unittest discover -s serve -p 'test_*.py'` — 930 tests, 0 failures.
- [ ] Verify the diff touches only `serve/lifeline.py` (no `metal/`, no workflow edits, no test weakening); Linux/Windows launch paths unchanged.
- [ ] Commit on the feature branch with a conventional-format subject (`fix(serve): …` — the commit-msg hook enforces conventional commits; verified against recent fork history) and put the `[Engine]` area prefix on the PR title per CONTRIBUTING.md, then confirm the "Minimal serving runtime" workflow is green on both `push` and `pull_request` events.
- [ ] If the owner approves the upstream report (requirements.md Open Question 1), file the upstream issue/PR on `Niko1221/Strata` with the same evidence (state-letter token race, same-commit pass/fail runs #298/#299); otherwise skip.
