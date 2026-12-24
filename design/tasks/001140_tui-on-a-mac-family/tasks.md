# Implementation Tasks: Refuse --family qwen36 Without a Size on a Mac

- [ ] Rebase onto newest `main` (git fetch origin, rebase; today's tip is ffcbf92c7) and note the commit in the PR body
- [ ] Re-run the baseline counts on the rebased main: `test_launch.py`, `test_launch_qwen36_rows.py`, `test_cascade3_control.py`, `test_tui2_023_plan.py` (see design.md for the recorded numbers; the one pre-existing `test_launch.py` failure stays out of scope)
- [ ] Add the carrying branch in `settings_from_args` (`terminal/strata_cli/launch/cmd.py`, after the cascade-3 elif): `elif a.family == "qwen36" and not s.model_path: s.family = a.family` — commit `fix(launch): …`
- [ ] Add the Mac refusal in `apply_defaults` (after the cascade-3 branch): `s.family == "qwen36" and not s.model and not s.model_path` + `hw.get("mac")` → error `Notice("error", "; ".join(mac_q36.SOURCE_ONLY))` — same commit or the next `fix(launch): …`
- [ ] Add `terminal/tests/terminal/test_launch_qwen36_mac.py` with the six tests from design.md (Mac plan refusal, Mac yes/no-tui refusal with a Runner.run sentinel, named size UD-Q2_K_XL as before, named size UD-Q4_K_XL as before, own files as before, PC as before) — commit `test(launch): …`
- [ ] Run the touched files and the launch tests that read the same functions (the pytest list in design.md) and record before/after counts with the commit SHAs
- [ ] Run the cleanroom check: `python3 tools/check_no_ggml.py --sources` (must report 0 problems)
- [ ] Verify no stray artifacts: `.scratch/` reproduction stays uncommitted (`git status` clean apart from the two source edits and the test file)
- [ ] Rebase onto newest `main` again if it moved, fill `.github/pull_request_template.md` in order (as a draft file in the specs folder), push the branch, say "ready for review", and stop — the coordinator opens the pull request
