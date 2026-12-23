# Requirements: Wolf keeps v0.2.41's Kujirachan CHiPS-Abliterated packs out (Part A)

## What this ticket is (rewritten by the reviewer after the independent audit, 2026-12-23)

PART A: the Wolf Terminal does not know the third-party packs, and does not name them.
Already DONE in commit `cbc815d31` (on main `6286538a8`): `train_policy.size_repository()` / `size_allowed()`, `_prune_tables()` over setup's tables in module mode, the setup `main()` wrapper and `Tools.install_plan` for a NAMED size, and the first tests.

**Part B** (ticket `spt_01majmv91qdmxjvhm4j31ec8vw`) is its own ticket and starts when this one merges: a pack file found on the disk (`--gguf-dir`, `strata launch --model-path`, `adopt.py`, MCP install with gguf_dir), a run config of such a pack (`config_refusal`), the packaged `terminal/data/*-sources.json` files, and the Hugging Face cache reuse in `setup.download` / `transfer.download`. Do not do Part B's work here.

**NOT IN SCOPE AT ALL**: the app's catalogs under `app/host` (the app is not in the Wolf Terminal package, `package_terminal.py` ~99-110, and the train ships no app); the default `mbp.rtx` train (upstream's `test_kujirachan_chips.py` must pass untouched, and a tree with no policy must behave as before); engine code; a Wolf tag.

## In scope (each with a test that fails on main before the change; show the failing run and the passing run)

- **A1** (audit W1, the worst): setup run as a program still offers 11 Kujirachan builds in the Muse-Glimmer size menu and never judges the pick — `strata install --family glimmer` with no `--model` prints 23 sizes and asks "Which size?". The menu reads `glimmer_family.BUILDS` (setup.py ~16659); in program mode setup's tables are not pruned at all (train_policy.py ~1408-1411).
- **A2**: `strata launch --plan --family nemochonk --model CHiPS-Ultra`, `--family glimmer --model CHiPS-NVFP4`, and the aliases (`chips-ultra`, `kujirachan-compact`, `nemochonk-chips-ultra`, `gsq-rco-chips-iq3_s`, one extended name such as a CHiPS-UD-... build) are refused: exit code 2, no "Plan for", nothing fetched. The words may be the train's sentence or the Terminal's ordinary "There is no model called ..." line — pick one, say which in the PR, pin it.
- **A3**: the scan offers no set and no pin of a size the train does not offer, and no pin whose source names a repository the policy does not list (`model_scan.build_sets`). Only that.
- **A4** (audit W4, the train's words): `glimmer_family.BY` (~21) and `GLIMMER_FAMILIES['glimmer']['about']` (setup.py ~16282) reworded with exact old-to-new pins that fail closed; `nemochonk_family.CHIPS_GGUF_UNSUPPORTED_WORDS` (~994-999) replaced by `GGUF_UNSUPPORTED_WORDS` under a policy; setup.py ~17092's fixed hint "install Compact, Ultra, CHiPS-Compact, or CHiPS-Ultra (.strata) instead" handled by an exact-text pin that fails closed (or a bake `replace` row); "Kujirachan" added to `wolf.policy.json` `not_named` and to `LEFT_OUT_NAMES` in test_fork_wolf_e2e.py (~73). "CHiPS" stays off the list (a refusal echoes the name the person typed).
- **A5**: the audit's tests (a) menu, (c) resolve, (e) scan, (h) e2e launch, (j) program-mode --help; plus strip `STRATA_GLIMMER_` variables in the test child's environment beside `STRATA_INKLING_`/`STRATA_NEMOCHONK_` (audit W9).
- **A6**: docs — `docs/FORK.md` v0.2.41 entry says what Part A closed and keeps one sentence pointing at Part B; `docs/WOLF.md` says in plain words that a Wolf Terminal does not know the third-party packs, so it neither lists nor offers them. Do not write yet what happens to a pack file on the disk (Part B decides and writes that).

## Acceptance criteria

1. The Fork check passes (run its steps locally first); `python3 tools/check_no_ggml.py --sources` reports 0 problems.
2. Every new test is shown failing on main before the change and passing after (show both runs).
3. The hook-site pins (`APPLIED_IN_BAKED`, `HOOKED`, `HOOK_NEEDS` for the two new sites) are updated exactly — say what each side is now, do not loosen.
4. The default train is unchanged: upstream's `test_kujirachan_chips.py` still passes untouched; a tree with no policy behaves as before (hook lines return at once).
5. Do not regenerate `terminal/data/settings-register.json` in the sandbox (its output there differs from main's in thousands of lines); if a check asks for it, say so in the PR and the reviewer regenerates it.
6. Every audit finding is unconfirmed static analysis: reproduce each before fixing, and say in the PR which reproduced and which did not.
7. PR title starts with `[Other]`; body uses `.github/pull_request_template.md` headings in order, with the exact command, the machine and the count for each check, and a plain "Not run" list.

## Open Questions

None — the reviewer answered all three: the sources JSON is Part B; the app catalogs are out of scope for good; the audit findings are the description above.
