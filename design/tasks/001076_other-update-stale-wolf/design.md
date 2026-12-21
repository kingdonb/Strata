# Design: Update Stale Wolf Tests for the Cascade-3 Family

## Approach

Tests-only change. The runtime (train policy, setup.py, strata_mcp.py, the workflow YAML, fork_release.py, feed_tool.py) already implements the 3-family world and must not be touched. Each failing assertion is updated to mirror what the runtime/workflow actually produces, and the two fixtures that build release content are extended to produce the cascade3 pieces the real publish job produces. Nothing is loosened: assertions stay `assertEqual`/`assertIn` on exact values.

Key facts established by running the tests and reading the runtime (as of tree `4bbe04126`):

- `wolf.policy.json` families, in policy order: `inkling-2-mini`, `nemochonk`, `cascade-3`. `tp.families()` and `tp.recommend_order()` return that order (tuple).
- `offer_words()` = `"Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)"` — comma-separated, "and" before the last. Two expected strings were written with the Cascade-3 clause but kept the old no-comma join, so they fail on the comma only.
- `cascade3_family` (`terminal/strata_control/cascade3_family.py`): `FAMILY = "cascade-3"`, `SHAPE = "cascade3"`, `COMPONENT = "strata-cascade3"`, `HF_REPO = "kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata"`, `ORIGINAL_REPO = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"`, one size: `Q4G32`.
- `wolf.json` feed: `shapes: [inkling2, nemochonk, cascade3]`, `fork_shapes: [cascade3]`. The audit accepts a fork-shape entry with a flat asset name (`strata-…`, no `/`) and skips the per-platform fork-shape completeness check.
- The e2e FEED child reports `"shapes": sorted({p.shape for p in loaded.shape_engines})` — **sorted**, so the expected literal must be `["cascade3", "inkling2", "nemochonk"]` once the fixture carries cascade3.
- The baked-catalog child (`test_fork_train_policy.py` BakedCopy) reports `families` **sorted** (`['cascade-3', 'inkling-2-mini', 'nemochonk']`), tables keyed `strata_setup_for_mcp.<NAME>_FAMILIES` (setup.py defines `CASCADE3_FAMILIES`; strata_mcp.py only reads it via getattr, so no `strata_mcp.CASCADE3_FAMILIES` key appears), and `visible` = names of `<x>_visible` module attributes that are true (`cascade3_visible()` exists).
- The real publish job names the cascade3 archive `strata-cascade3-<ver>-linux-x86_64-cuda-cuda13.tar.gz` (`pack-engine --prefix strata-cascade3` over the package folder `<ver>-linux-x86_64-cuda-cuda13`). In tests any name matching the `strata-cascade3-*.tar.gz` glob works; use the test files' synthetic `0.9.9` version for consistency.
- The **rehearse** job keeps the step name `Sign the feed` and does not pack cascade3; only the **publish** job's step was renamed to `Sign and pack Cascade-3 engine, then sign the feed` and does the pack (`sign-package` + `pack-engine --url-prefix="" --prefix strata-cascade3` + `cp` to the release folder). The tests must follow this asymmetry, not "fix" the workflow.

## Change catalog

### A. `terminal/tests/terminal/test_fork_train_policy.py` (9 failures)

1. `PolicyFile.test_the_wolf_file` (~L176-209):
   - L181/182: `tp.families()` / `tp.recommend_order()` → `(INKLING, NEMOCHONK, CASCADE)`.
   - L195: extend the constants tuple with `cascade3_family.FAMILY`.
   - After the nemochonk repo loop: add the cascade repos (`cascade3_family.HF_REPO`, `cascade3_family.ORIGINAL_REPO`).
   - L204-206: `listed` iterates all three families; the expected repo list gains the two cascade repos.
   - Module header: define `CASCADE = "cascade-3"` next to `INKLING`/`NEMOCHONK` and import `cascade3_family`.
2. `Hooks.test_retired_refuses_what_the_train_leaves_out_and_still_refuses_deepseek` L1039: insert the comma — `...(Thinking Machines), "` (the concatenation with L1040 then reads as the runtime sentence).
3. `BakedCopy.test_3_the_catalog_lists_exactly_the_two_families` → rename to `test_3_the_catalog_lists_exactly_the_three_families` and update:
   - `baked["families"]`, `baked["own_families"]` → the 3-family list (sorted order as the child emits it).
   - L2107 family set across tables → add CASCADE; L2108 → add `"strata_setup_for_mcp.CASCADE3_FAMILIES"` (sorts first).
   - Add `self.assertEqual(baked["sizes"][CASCADE], ["Q4G32"])`.
   - L2111 `visible` → `["cascade3_visible", "inkling_visible", "nemochonk_visible"]` (child sorts); L2112 `scan` → include CASCADE.
   - L2114/2115 `rec["listed"]`/`rec["rows"]` → the 3-family order the child emits (run to confirm exact order); L2118 `mine` includes `"Q4G32"`.
   - The instructions `assertIn` at L2130-2131 is already 3-family and stays.
4. `BakedCopy.test_4_the_place_setup_judges_another_models_size_stops_and_the_ram_line_names_no_model` and the two sibling test_4 tests: fixed by the shared constant —
   - L2262-2264 `CHECK_STOP`: replace the 2-family sentence with the runtime wording: `"The list of sizes that setup would show here (they are sizes of other models) is not part of the Wolf release of Strata. It offers only Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA). Run `strata launch --plan` to see which sizes of this release's models fit this computer; nothing is changed by it."` (source: `train_policy.py` `not_offered(...)` at the `model_fit_label` hook, ~L1295).
5. `BakedCopy.test_4_a_train_that_offers_a_size_of_the_main_engine_keeps_upstreams_ram_lines` L2421: `got["offered"]` → `["inkling-2-mini", "nemochonk", "cascade-3", "qwen"]` (the synthetic `qwen` family is appended by the test; confirm exact order by running — it follows the policy order).
6. `BakedCopy.test_6_what_the_mcp_server_tells_an_assistant_names_the_trains_models_and_no_other`:
   - Helper `install_sizes()` (~L2498): iterate `(INKLING, NEMOCHONK, CASCADE)`.
   - L2529: `install["family"]["enum"]` → `[INKLING, NEMOCHONK, CASCADE]`.
   - L2536 family-enum subset → `{INKLING, NEMOCHONK, CASCADE}`.
   - Optionally add `assertIn("Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)", install["family"]["description"])`.
   - Docstring says "names its two models" → three.
7. `BakedCopy.test_7_strata_drafting_names_sizes_and_fetches_no_drafter_of_another_model` L2626: insert the comma after `(Thinking Machines)`.

### B. `terminal/tests/terminal/test_fork_wolf_release.py` (27 failures: 11 Workflow, 16 PublishSteps)

Workflow expectations follow `.github/workflows/fork-wolf-release.yml` as it now is:

1. `test_what_starts_it` L1855: `sorted(self.jobs)` gains `"cascade3"` → `["cascade3", "control", "plan", "publish", "rehearse", "tests"]`.
2. `test_what_runs_when` L1892: `publish.needs` → `["plan", "tests", "control", "cascade3"]`. L1900 `assertNotIn("self-hosted", self.text)` must be dropped/re-scoped: the control job may run on the owner's self-hosted Mac when `vars.WOLF_MAC_RUNNER == 'self'` (docs/MAC_RUNNER.md, PR #127). Keep the "publish/rehearse/plan/tests run on ubuntu-24.04" assertions (cascade3 also runs on ubuntu-24.04; add it to the loop if desired).
3. `test_the_trains_tests_run_in_a_checkout_that_is_not_baked_and_hold_nothing` L1914: the pytest file list gains `terminal/tests/terminal/test_cascade3_control.py` (4 files, sorted, as the workflow's tests job lists them at ~L183).
4. `test_the_mac_runner_starts_only_when_the_plan_lists_it` L1928: `control["runs-on"]` is now ``${{ (matrix.platform == 'macos-arm64' && vars.WOLF_MAC_RUNNER == 'self') && fromJSON('["self-hosted", "macOS", "ARM64", "strata-fork-mac"]') || matrix.os }}``. The later `assertNotIn("macos", code)` (L1933) must be dropped or narrowed — the runs-on expression itself contains `macos-arm64`; keep the "the matrix rows still come from the plan" assertions (`control_matrix` output).
5. `test_the_commit_has_one_source` L1997-2004: the cascade3 job's line is `commit=$(git rev-parse --short 'HEAD^{commit}')` (feeds BUILD.json's short commit). Accept exactly the two known forms: the full form everywhere else, the short form only in the cascade3 build step (keep "a line of its own, git failure stops the step").
6. `test_a_call_that_fails_is_never_read_as_nothing_there` L2062: the delete-asset case line is now `strata-control-*|strata-cascade3-*) [ -f "$name" ] || gh release delete-asset "$ROLLING" "$name" --yes ;;`.
7. `test_the_key_is_written_outside_the_checkout_and_removed_whatever_happens` L2076: `names.index("Sign the feed")` → `"Sign and pack Cascade-3 engine, then sign the feed"`; the (write+1, write+2) ordering assertion stays.
8. `test_a_seed_of_another_key_is_stopped_one_step_on_at_signing` L2158: same step-name fix (`assertIn("build-feed", ...)` still holds on the renamed step).
9. `test_the_feed_is_built_with_control_and_shape_engines_only` L2163: look the step up per job — rehearse keeps `"Sign the feed"`, publish uses the renamed one. Suggest also pinning the new publish-only lines (`pack-engine`, `--prefix strata-cascade3`) while keeping every `assertNotIn` flag list as is (`pack-engine` does not contain the substring `--engine`).
10. `test_the_rehearsal_runs_the_release_steps_word_for_word` L1794/L2184: `SHARED_STEPS` contains `"Sign the feed"` but publish renamed it and its run now differs (cascade3 lines). Remove the sign step from `SHARED_STEPS` and assert the two sign steps explicitly (rehearse's run == publish's run minus the cascade packaging lines, or compare their shared `build-feed` line directly); the rehearse-side `KEY` assertion at L2186 keeps the old name (correct for rehearse).
11. `test_actions_are_pinned_to_a_commit_with_the_version_beside_it` L1797: `ACTIONS` gains `"astral-sh/setup-uv": ("36300bab3f61b84e19f32b6bd26b7897f3c7e951", "v10.4.2")` (used in the control job for the owner's-Mac Python path).
12. `test_a_rehearsal_and_a_release_keep_their_packages_apart` L2203: the publish job's `download-artifact` list is now `["wolf-control-*", "wolf-cascade3-linux-x86_64"]`; the rehearsal-only set (`wolf-rehearsal-*`) stays.

PublishSteps — one fixture fix cascades to all 16 failures:

13. `built()` (~L2724): docstring "seven files" → eight; add one cascade3 archive, e.g. `"strata-cascade3-0.9.9-linux-x86_64-cuda-cuda13.tar.gz": ...` to the dict. Reason: the workflow's upload/download/rolling steps now name the `strata-cascade3-*.tar.gz` glob, and the `gh` stand-in fails with `strata-cascade3-*.tar.gz: no such file` when the glob matches nothing.
14. L1807 `SIX_FILES` → rename to `SEVEN_FILES` and add `strata-cascade3-*.tar.gz` (used at L2230, 2231, 2247); L2232-2233's expected download line gains `--pattern 'strata-cascade3-*.tar.gz'`.
15. The other PublishSteps assertions (`sorted(rolling) == sorted(files)`, `rolling[-2:] == ["strata-feed.json", "strata-feed.json.sig"]`, assets == files, …) hold automatically once `built()` includes the new file; re-run and adjust only if an exact-count assertion elsewhere says a number of files.

### C. `terminal/tests/terminal/test_fork_wolf_e2e.py` (4 failures)

1. `test_the_catalog_offers_the_two_families_and_recommends_one_of_them_or_nothing` → rename to say three families; L720 `t["families"]`, the `tables`/`listed`/`rows` subset checks (L720-725) and `rec["family"] in (INKLING, NEMOCHONK, None)` (L725) all gain `CASCADE` (define `CASCADE = "cascade-3"` beside the other two at ~L59).
2. `test_what_the_mcp_server_gives_an_assistant_names_the_trains_models_and_no_other`: both `sizes = [size for family in (INKLING, NEMOCHONK) …]` helpers → include CASCADE; the `family`/`model` enum assertions (L910-911, L913, L919-920) gain CASCADE; `install["model"]["enum"] == sizes` stays as is once `sizes` includes Q4G32.
3. `test_a_left_over_build_of_another_model_is_not_planned_and_an_unknown_name_lists_the_trains_sizes`: L851 `sizes` includes CASCADE (its `Q4G32` is what the runtime appends); update the docstring ("two families" → three).
4. `test_the_baked_terminal_accepts_the_wolf_feed_and_refuses_a_stable_one` L979-980: fixture fix — after `fr.carry(...)`, write one cascade3 shape entry into `cls.tmp / "carry" / "shapes"` (e.g. `cascade3-0.9.9-linux-x86_64-cuda-cuda13.entry.json` built with the module's `engine_entry("cascade3", "strata-cascade3", "linux-x86_64", "cuda", "cuda13", "0.9.9", absolute=False)` → flat url `strata-cascade3-0.9.9-linux-x86_64-cuda-cuda13.tar.gz`), mirroring what the publish job does with `pack-engine`. Then `got["shapes"]` (sorted by the child) is `["cascade3", "inkling2", "nemochonk"]` — fix the expected literal to sorted order. The audit and notes steps tolerate the extra entry (fork-shape flat name; notes assertions are `assertIn`).
5. Cleanup of a latent stale constant: `NAME_THE_MODEL` (L76-77) → `"name the model to set up: --family and --model. The Wolf release of Strata offers only Inkling-2-Mini (Thinking Machines), NemoChonk-Nano-95B-A7B (Mistral AI) and Nemotron-Labs-Cascade-3-30B-A3B (NVIDIA)"` (runtime: `train_policy.py` ~L1177). Its users are darwin-only or take a branch Linux never reaches, but the wording must not stay wrong.

## Why not other options

- Changing the workflow (e.g. renaming rehearse's step, or having rehearse pack cascade3) to make tests simpler is out of scope and would change release behavior; the workflow is the record of what runs.
- Loosening the failing `assertEqual`s to subsets would hide real regressions; only the shapes-order case (child sorts) changes representation, not strictness.
- Splitting the mac-runner/workflow-assertion updates into a separate PR is possible but leaves `test_fork_wolf_release.py` red, which defeats the stated goal of 0 failures on all three files.

## Validation plan

1. `python -m pytest terminal/tests/terminal/test_fork_train_policy.py -q` → 0 failures.
2. `python -m pytest terminal/tests/terminal/test_fork_wolf_release.py -q` → 0 failures (largest suite, ~2 min).
3. `python -m pytest terminal/tests/terminal/test_fork_wolf_e2e.py -q` → 0 failures (~minutes; bakes a tree copy in setUpClass).
4. `grep -rn "NemoChonk-Nano-95B-A7B (Mistral AI) and" terminal/tests/terminal/test_fork_{train_policy,wolf_e2e}.py` and `grep -n "two families" terminal/tests/terminal/test_fork_*.py` — confirm no stale wording or wrong-count names remain.
5. Optionally `python tools/check --only py-tests` for the wider terminal test set (the full `python tools/check` is the merge runner's job).

## Implementation Notes (learned while implementing)

- Everything landed as designed; the only surprises were output **orders**, each discovered by running:
  - The strata_install tool's `family` enum is in **policy order** (`inkling-2-mini, nemochonk, cascade-3`), not sorted — unlike the baked-catalog child's `families`/`tables`/`visible` and the e2e FEED child's `shapes`, which sort.
  - The RAM-lines child's `offered` list is **sorted** (`['cascade-3', 'inkling-2-mini', 'nemochonk', 'qwen']`).
  - The e2e mcp test's `sizes` helper and the install `model` enum are in the helper's own family order (`(INKLING, NEMOCHONK, CASCADE)` → SQ-20 … Q4G32); only the family enum is policy order.
  - Rule of thumb that worked: write the expected literal in the order the harness emits, and let the first run tell you; do not "normalize" both sides with sorted() where the runtime order is meaningful (the policy order of the enum pins the train's listing order).
- The e2e fixture cascade3 entry revealed one more stale test that was passing before: `test_the_feed_is_the_trains_and_passes_the_audit` asserted the feed's shapes/platforms/`len(engines)` for 2 shapes. Updated to `sorted(["inkling2", "nemochonk", *fork_shapes])`, `2 * len(SYSTEMS) + len(fork_shapes)`, and the per-engine loop now checks the fork-shape flat-asset rule instead of upstream's URL for the cascade3 entry. The audit itself accepted the entry as is (fork shapes need a flat `strata-` name, no `/`).
- The e2e audit and the release notes tolerate the extra cascade3 entry unchanged; the release folder listing stays the same because `lay_out` (unlike the workflow's publish job) does not copy the cascade3 archive into the folder.
- Loose substring disjunctions that already match the 3-family runtime were deliberately left alone (e.g. `"inkling-2-mini, nemochonk" in text or "Wolf release of Strata" in text` in both files): they pin a refusal signature, not the full list, and tightening them is out of scope.
- Final counts: train_policy 95 passed + 70 subtests, release 129 passed + 298 subtests, e2e 29 passed + 1 skipped (darwin-only), 0 failures everywhere; `git diff --stat origin/main` touches only the three test files.

## Learnings for future agents

- The Wolf suites are the fork's release gate: they assert workflow YAML text, stand-in `gh` transcripts, and baked-catalog wording word for word. Any change to `fork-wolf-release.yml`, `wolf.policy.json`/`wolf.json`, or the hook sentences in `train_policy.py`/`setup.py` moves assertions in **all three** files — update them together in the same PR.
- `offer_words()` is the single source of the "It offers only A, B and C." sentence family; test literals must be derived from it (comma after the first maker, `and` before the last).
- Two child harnesses sort their output: the e2e FEED child sorts `shapes`, the BakedCopy child sorts `families`/`tables`/`visible` keys. Policy order and sorted order differ (`cascade` sorts before `inkling`); write the expected literal in the order the harness emits.
- Test fixtures mirror the publish job: `built()` for the release folder, `fr.carry` + hand-written entry JSON for the carry folder, `engine_entry(...)` helpers for shape-engine entries. When the workflow starts packaging another artifact, extend the fixture in the same change.
- The `gh` stand-in (defined in the test file) fails any glob that matches nothing — a new glob in the workflow's upload/download/rolling steps needs a matching file in `built()` or those tests fail with `<glob>: no such file` from deep inside 16 different tests.
