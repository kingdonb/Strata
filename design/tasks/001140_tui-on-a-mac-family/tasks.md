# Implementation Tasks: Refuse --family qwen36 Without a Size on a Mac

- [ ] Rebase onto newest `main` (today's tip: ffcbf92c7), create `feature/001140-refuse-family-qwen36`, note the commit
- [ ] Re-run the baseline counts on the rebased main (see design.md for the recorded numbers) and investigate the pre-existing `test_launch.py` `test_a_mac_is_judged_by_unified_memory_and_the_words_follow` failure
- [x] Add the Mac refusal in `settings_from_args` (`terminal/strata_cli/launch/cmd.py`, one check before the size is resolved): `--family qwen36`, no `--model-path`, no preset, `catalog.hardware().get("mac")` → `raise ValueError("; ".join(mac_q36.SOURCE_ONLY))` — commit `fix(launch): …`
- [ ] Add `terminal/tests/terminal/test_launch_qwen36_mac.py`: Mac plan refusal, Mac `--yes --no-tui` refusal with the Runner.run sentinel, Mac `UD-Q2_K_XL` refused, Mac `UD-Q4_K_XL` refused, PC `UD-Q4_K_XL` resolves as today, PC family-only as today, Mac own files as today, Mac preset-with-model not refused — commit `test(launch): …`
- [ ] The `test_launch.py` Mac row-set expectation: if the cause is the fork's Qwen3.6 row in the Mac model list, correct the expectation in its own commit (`test(launch): …`); otherwise only report it
- [ ] Run the touched files and the launch tests that read the same functions, record before/after counts with the commit SHAs; run `python3 tools/check_no_ggml.py --sources`
- [ ] Fill `.github/pull_request_template.md` in order as a draft (`pr-draft.md`) in the specs folder; push the feature branch; say "ready for review" and stop (the coordinator opens the pull request)
