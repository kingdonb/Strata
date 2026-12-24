# Design: Measure Serve Test Suite Hangs on Main After the v0.2.41 Sync

## Approach

No product code is redesigned. The work is a scripted measurement pass over `terminal/serve/` (292 files), a classification pass over whatever hangs, and — only if a hang is fork-caused — a minimal fix. The deliverable is one PR: the table, the causes, a docs/FORK.md section, and (if needed) the fix with its regression test.

## Key Decisions

### D1 — Invocation, pinned
- Cwd `terminal/` (as `tools/check` does), paths `serve/<file>`. Verified: passing bare `test_<name>.py` from `terminal/` collects **nothing**; `serve/test_parser_stub.py` collects 2 tests + 66 subtests. Root-cause: files import `from serve.frontend import ...` and expect `terminal/` as the import root.
- Interpreter: `/home/retro/work/Strata/.venv/bin/python` (3.13.7, pytest 9.1.1 — `faulthandler_timeout` is core, no plugin needed).
- Per-file: `timeout 300 ../.venv/bin/python -m pytest -q -p no:cacheprovider -x serve/<file>` (from `terminal/`), matching the ticket. `-x` stops a file at its first failure; failures end fast, timeouts cost exactly 300 s.
- Environment: plain shell is enough (calibration passed without it); set `PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1` to match the Fork check's env. Never set `STRATA_TEST_ALLOW_NETWORK`.
- No xdist, no `-n`, no background, no `&`. GPU untouched: `terminal/conftest.py` stubs `nvidia-smi`, so serve tests behave as on a runner regardless of the sandbox card.

### D2 — Progress file and batching
- `.scratch/serve_hang/progress.tsv`, columns `file\tseconds\texit\tlast_line`; one `printf >> ` append per run. Created before the first run; nothing else lives there except faulthandler dumps (`<file>.stack.txt`).
- Terminal tool `timeout_ms` set above the command timeout (330000 / 430000) so the tool never kills a run before `timeout` does.
- Default: one pytest per terminal call (strict reading of "ONE command at a time"). Permitted when a stretch of files is fast: a sequential `for` loop that runs pytest one at a time, appends the TSV row after each, and stops after ~4–5 min wall — same foreground semantics, fewer calls. Loops never parallelize.
- Turn budget (~25 calls): ~10–20 fast files per turn strictly, far fewer if hangs appear. End every turn with one line naming the next step.

### D3 — Timeout handling (exit 124)
Rerun the file with `timeout 400 ../.venv/bin/python -X faulthandler -m pytest -q -p no:cacheprovider -x -o faulthandler_timeout=120 serve/<file>`, stdout/stderr to `.scratch/serve_hang/<file>.stack.txt`. `faulthandler_timeout=120` dumps every test stuck >120 s (pytest core feature) but does not kill it; `timeout 400` ends the process. Extract: the test name + the innermost non-stdlib frame (accept/read, join, wait, lock). Distinguish a file that is merely slow (e.g. `test_server.py` at 150.66 s would dump but finish) from one truly stuck (dump at 120 s, still running at 400 s).

### D4 — Classification, with evidence rules
- **(a) sandbox lacks something** — the stack waits on a resource this sandbox does not have (a Windows-only API as in `test_winjob*.py`, a browser/Node tool, a locale, a port policy, a GPU the test expects). Evidence: quote the stack line and name the missing thing. Note: a missing resource usually fails fast in this suite because the conftest network guard raises immediately; a true (a) hang means the code retried instead of giving up.
- **(b) upstream hangs too** — `git fetch origin --tags` first (mirror may lack tags; if so use second parents: v0.2.41 = `b931c3063`, v0.2.40 = `715c2c3b1`), then `git worktree add .scratch/upstream-v0241 b931c3063`, and run only the hanging file there from its `terminal/` dir with the main repo's absolute venv python (same command shape, same timeout). Same hang ⇒ upstream's, not ours; record it and move on. Remove the worktree when done.
- **(c) fork-only** — passes (or is absent) upstream, hangs here. Find the fork change: `git diff b931c3063 6286538a8 -- terminal/serve/<file> terminal/serve/<module-under-test>`, plus `git log --oneline b931c3063..6286538a8 -- <paths>` for the commits. Fix smallest, add a regression test, keep it hermetic (no network, no real GPU). Also spend one short look for the same class of fix in upstream's other engines (`git log --oneline -i --grep=<word> -- engine/src`) and name what was found, per the owner's rule 6a.
- Order of checking: (c) is only claimed after (b) is disproven in the worktree. (a) is claimed only with the named missing resource.

### D5 — Deliverable PR structure
- Branch off `main` (`6286538a8`); rebase onto `main` before opening; say which commit.
- PR title: `[Other] measure the serve suite on main (v0.2.41): per-file table + hang causes` (adjust to findings).
- Contents: full 292-row table (PR body, collapsed `<details>`; if the body chokes, a committed `docs/` table file — decide when writing the PR, both satisfy "the PR holds the table"), per-hang causes, the fix + test if (c), and the "Not run" list. Every count in the form command + machine + number (e.g. `pytest 292/292 files, 0 hung, 3 h 12 m, Helix sandbox i5-13500, Python 3.13.7`).
- docs/FORK.md: short section under "CI in the fork" — measured date/commit/Python, the under-60 s fast set (count + compact list, exceptions named), phrased as a candidate list for the Fork check. `fork-check.yml` itself is NOT touched (another engineer owns it now).
- Validation before push: `python tools/check_no_ggml.py --sources` (cheap, expected 0 problems); if any code changed, also the fork's own pytest files exactly as the Fork check runs them and the Cascade-3 CPU CMake+CTest (insurance; the CI runs them regardless). Full `tools/check` is skipped per guidelines §3 (10–13 min, hang-prone in this sandbox).

## Risks and Notes

- **Sandbox ≠ runner speed.** This box (i5-13500-class, 12 cores) differs from ubuntu-24.04 runners on Python 3.12; the table is a this-sandbox measurement by design, labelled as such. Timing claims name machine + commit; no estimates.
- **`-x` changes per-file counts** vs the full-suite run (a file stops at first failure). The table records what was run; if a (c) fix changes a file, rerun that one file without `-x` to show its full green count.
- **Known slow files** (from upstream history): `test_server.py` 150.66 s here; e2e/startup files (`*_serve_e2e.py`, `test_crash_loop_restart.py`, `test_fatal_gpu_restart.py`, `test_faulthandler.py`, `test_keepawake.py`) start fake engines via subprocess — the likeliest hang suspects; run them early rather than strictly alphabetically? No — keep alphabetical order per the ticket so the table is reproducible; just expect them.
- **Worktree reuse of the venv**: upstream v0.2.41 uses the same `terminal/requirements.txt` shape; if an import differs, record it in "Not run"/caveats rather than building a second venv.
- If the sandbox stops mid-sweep, the TSV preserves everything; the restart resumes at the first file not in the TSV (`comm -13 <(cut -f1 progress.tsv | sort) <(ls serve/test_*.py | sort)` from `terminal/`).

## Implementation notes (what actually happened, 2026-12-23)

- The sweep took 9 batches (~20 min wall) for all 292 files. **Sum of per-file times = 1,500 s** — coincidentally exactly the longest the earlier run waited. The v0.2.40-era "hang" is the suite's length; a pytest step prints nothing until it ends.
- Exactly one file hit the 300 s cap: `serve/test_vision_workdir.py`. Diagnosis from the faulthandler dump: `test_a_picture_is_read_after_the_folder_of_a_running_reader_returns` builds its stand-in Vision with `v.lock = threading.Lock()` (test line 100) while the real `Vision.__init__` uses `threading.RLock()` (server.py:3998); `encode()` holds the lock and calls `restart()` (server.py:4497, the #5755/#5900 work-folder fix) → `restart()` re-acquires at server.py:4281 → self-deadlock on the plain Lock. **(b) proven**: identical stack on the upstream worktree `b931c3063` (restart at upstream 4240 ← encode 4456 ← same test line 111); test file byte-identical between trees. Not fixed (upstream's).
- Six fast failures; 4 are (b) (fail identically upstream: dsv41_1214 `strata_tokenizer` missing, expert_heat experts-tab regex, monitor innerHTML, vision_elastic_http 12× `400 != 503`); 2 are (c) fork-only: test_web_follow.py (passes upstream) and test_web_thinking_rounds.py (fork-added file, absent upstream → rc=4 there). Root cause of both (c): the v0.2.41 merge (d0ec2b1f6 + 9c088c9da) dropped `followText` (kept inlined in `fillRoundThinking`, app.js 1649-1658) and renamed patchAnswer→paintAnswer with keep-by-shell matching (app.js 1625-1630) without carrying the two pins.
- Fixes applied (test-only): test_web_thinking_rounds.py `test_the_page_uses_it` now pins `fillRoundThinking(bubble, m)`, the at-end rule, and the shell matcher; test_web_follow.py `box()` harness re-pointed from `between(..., "function followText", ...)` to `function fillRoundThinking` with a stand-in `details.think-round` bubble (`roundThinking` stubbed, one round, text grows per step). Both green (6 passed / 5 passed). Gotcha learned: when a test's first assert fails, later asserts were never evaluated — verify each replaced assert against the current file before assuming it still passes.
- Reviewer's named tests all green: web_tool_rows 0.22 s, frontend 0.58 s, `-k PerRoundThinkingIsCarriedOntoTheRedesign` 0.15 s. Fork's own four files all pass under the 900 s cap (worst 75 s here; minutes on GitHub runners).
- main moved twice during the work (→12921ec5f→f0a607099, PR #185 added the named web tests + tools/check compile to fork-check.yml). Merged twice; one FORK.md conflict (both sides appended measurement paragraphs) resolved by keeping both. The Strata commit-msg hook enforces conventional format even on merge commits (`chore: merge ...`).
- Validation on the merged tree: cleanroom 0 problems; fork-check pytest list 317 passed/1 skipped/381 subtests/181 s; Cascade-3 CPU ctest 18/18.
- Evidence kept in `.scratch/serve_hang/` (gitignored): progress.tsv (298 rows), causes.md, failures.md, stack dumps, upstream comparison outputs, table.md.

## Reviewer round 2 (2026-12-24) — corrections that stuck

- **The headline was wrong and the reviewer's arithmetic fixed it**: `test_vision_workdir.py` is file 263 of 292 in run order; files before it sum to 1,168 s, its cap was 300 s, files after it 32 s → real work ≈1,200 s. The 290 s wait was only a long suite; the 1,500 s wait was most likely stuck in that test for minutes and would never have finished. Under-60 passers = **283** (285 pass at all; server 150 s + stream_ownership 190 s are the other two). Lesson: check what a run-order sum means before calling a suite "long, not stuck".
- **The deadlock fix is one line**: the test's stand-in takes `threading.RLock()` (the real Vision's kind). Ours: 5 passed, 0.19 s; upstream `b931c3063` + same line: 5 passed, 0.51 s. Owner offers it upstream; we never push/post there.
- **`test_vision_elastic_http.py` 400≠503 root cause** (empirically, not by reading alone): the failing method `test_real_encoder_failure_retries_and_reaps_each_child` uses a REAL `Vision` (exe exits 71), not the `ElasticVision` stand-in my first probe reused — with the real Vision the request path validates the image eagerly (`normalize` → "the image could not be read" → 400 invalid_request_error via `except ValueError` at server.py:10159-10164) and **no reader child is ever spawned** (children: []), so the 503 start-failure is unreachable with the test's 1-byte `eA==` payload. Stand-in vs real Vision was the whole difference; pytest's environment was irrelevant. Lesson: replicate the exact failing method (including which stand-in it swaps in) before blaming the harness.
- **Full-run answer**: one `pytest serve` run the way tools/check does (background, log file, polled, `timeout 1800`) **finishes in 1,183.18 s** with 3,676 passed / 17 failed / 44 skipped / 37,310 subtests; the 17 sit in the 6 known files. 1,183 s < the 1,500 s per-file sum because per-file runs pay startup+collection 292 times.
- **The two web-pin edits were dropped** (`git checkout origin/main --`): the owner's page fix changes the page code they read and carries its own versions. PR text names them as "two fork tests that the page fix carries". Lesson: when a parallel PR owns the same files, revert yours and name the carrier instead of shipping a duplicate fix.
- Final branch diff vs origin/main: `docs/FORK.md` (+16), `terminal/serve/test_vision_workdir.py` (+3/−1) — nothing else.

- `tools/check` steps live in `STEP_FUNCS` (tools/check ~L414, L584); py-serve = `pytest terminal/serve` with cwd `terminal/`, timeout 1800 s, and `--shard I/N` exists for short-job machines — a widening of the Fork check could reuse that mechanism instead of listing files.
- The suite is hermetic by construction (`terminal/conftest.py`): network guard fails fast (raises `ConnectionRefusedError`/`gaierror`), `nvidia-smi` stubbed off, config/state in a temp home, `PSModulePath` scrubbed on Windows. A hang therefore cannot be "waiting for the network" — the guard raises. It can only be loopback sockets, threads, subprocesses or locks.
- Serve tests are unittest-style with heavy `subTest` use; a "0.26 s" file can hold 66 subtests. Judge time by running, not by line count — but `test_server.py` at 9,318 lines / 546 tests / 150.66 s here is the tail.
- The Helix git mirror carries no upstream tags; reach upstream states through merge second parents (`80d52c66f^2` = v0.2.41 = `b931c3063`, `b107b4cdd^2` = v0.2.40 = `715c2c3b1`).
- pytest from the venv must be invoked with `serve/...` paths from `terminal/`; bare filenames collect nothing (import-root mismatch).
