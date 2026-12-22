# Design: Sync Upstream v0.2.38 and Allowlist Muse-Glimmer in Wolf Train

## What upstream v0.2.38 contains (verified against tag `91eb3c22e`)

- **Meta Muse-Glimmer 1.5 30B** end to end: `engine/src/glimmer/` (CUDA, HIP, SYCL, Metal), `terminal/strata_control/glimmer_family.py` + `glimmer_fit.py`, `terminal/serve/glimmer_*.py` / `muse_*.py`, `app/host` glimmer route/catalog, `tools/packaging/glimmer/`. Family constants: `FAMILY="glimmer"`, `ARCH="muse-glimmer"`, `SHAPE="glimmer"`, program `strata-glimmer`.
- Model repos pinned in `glimmer_family.py`: `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` (primary, revision-pinned), `unsloth/Muse-Glimmer-1.5-30B-GGUF`, `meta-models/Muse-Glimmer-1.5-30B-GGUF` (companion repo: `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` drafter sidecar + `mmproj-*.gguf` vision files).
- New data file `terminal/data/glimmer-sources.json` (release gate: `released: true`, pins the ISTA-DASLab repo/revision).
- Single-pass `strata update` fix (+122 `update_cmd.py`, +122 `updater.py`, +73 `engine_update.py`) and stale-server restart reminder.
- Qwen4 thinking-to-code fix in `terminal/serve/frontend.py` (+173) with new test `terminal/serve/test_parser_think_end_quotes.py`.
- Upstream feed `v0.2.38` shape entries: glimmer engines for linux-x86_64 (cuda12, cuda13, hip halo/rx6000/rx7900/rx9070) and macos-arm64 (metal) — both Wolf Control platforms are covered; no Linux SYCL glimmer build (fine: one engine per platform is all the audit needs).

## Merge strategy

Branch `feature/001103-other-sync-upstream` from `main` (mirrors PR #132 flow). Fetch the tag from upstream (`git fetch https://github.com/Niko1221/Strata.git tag v0.2.38 --no-tags` — verified present; tag object `f390221ab` dereferences to `91eb3c22e`), then `git merge v0.2.38`. New upstream files apply clean. Conflicts are limited to files changed on **both** sides; the exact intersection (26 files, computed with `git diff --name-only v0.2.37 HEAD` ∩ `git diff --name-only v0.2.37 v0.2.38`):

- `AGENTS.md` — take upstream's version bumps (0.2.38 / engine 0.1.90), keep fork's fork-describing lines.
- `app/host/server/agent/agent-bridge.mjs`, `app/host/server/agent/profile.mjs`, `app/host/server/index.mjs`, `app/host/server/native-control.mjs`, `app/host/src/components/ComposerControls.tsx`, `app/host/src/lib/native-catalog.ts`, `app/host/src/lib/store.ts` — union: fork's strata-gate / tool-approval / built-in-tools code + upstream's glimmer route / ATEM levels / catalog entries.
- `engine/include/strata/artifact/gguf_reader.hpp` (+21 upstream), `engine/include/strata/artifact/model_family.hpp` (upstream registers muse-glimmer family), `engine/tests/core/model_family_test.cpp` — hand-merge; fork's Cascade-3/qwen3.6 additions stay, upstream's glimmer family registration comes in.
- `terminal/data/settings-register.json` — both sides appended at **different offsets** (fork: Q36M block ~line 72k; upstream: glimmer entries ~line 103k); expect a clean auto-merge.
- `terminal/serve/frontend.py`, `terminal/serve/server.py`, `terminal/serve/server_parts/http_api.py`, `terminal/serve/test_family_name.py` — biggest hand-merge (fork: builtin MCP, remote engine, stall check; upstream: glimmer serve + think-end fix).
- `terminal/setup.py` (+407 upstream: glimmer catalog, `GLIMMER_FAMILIES`; `PREBUILT_URL` still at the exact form the bake rewrites — verified), `terminal/strata_cli/launch/{adopt,catalog,cmd,modelstate,runner,settings}.py`, `terminal/strata_control/{models,shape_engine}.py` (fork adds `CASCADE3_SHAPE`, upstream adds glimmer shape — union both in `exe_name` chain / `CUSTOM_SHAPES` / `PROGRAM_TITLES`), `terminal/tools/strata_mcp.py` (fork's built-in tools + upstream's `glimmer_visible()`).

## Wolf train changes

**`tools/fork/trains/wolf.json`**
1. `feed.shapes`: `["inkling2", "nemochonk", "cascade3", "glimmer"]` (carry upstream's `strata-glimmer` packages; NOT `fork_shapes`).
2. `package.keep`: add `"terminal/data/glimmer-sources.json"` — the family is a train family and the file pins the official GSQ repo, so keep it verbatim (unlike `qwen4-sources.json` / `ling32-sources.json` / `hy4-sources.json` whose families are left out and get `set: {released:false, sources:[]}`; `nemochonk-sources.json` needs `keep_hosts` because it has ModelScope mirrors — glimmer's file has none of that). Ruled-in-`keep` is what `test_every_file_of_terminal_data_has_one_ruling` and the bake's step-5 ruling check require for the one new `terminal/data/` file.
3. `refuse_in_names`: **no change** — keep `"dflash"` as-is. Rationale (checked against code):
   - The release-time audit (fork_release.py:1160) scans only feed entries' `url + name`. With `main_engine: false` / `drafters: false`, the Wolf feed carries only `control` + `shape_engines`; carried glimmer engine names (`strata-glimmer-0.1.90-…`) contain no refuse word, and HF companion file names never appear in the feed.
   - The runtime gate for the `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` companion (train_policy.py `_hub_repository`) is the family `repos` allowlist — allowed by adding `meta-models/Muse-Glimmer-1.5-30B-GGUF` below.
   - Qwen's DFlash2 stays blocked: `drafters: false` never carries the `qwen3.8-flash-next-dflash2*.pack` entries, the `qwen` family is refused (`excluded` + `refuse_in_names`), and `strata drafting` remains hooked to Inkling-only (upstream's `drafting_cmd.py` is unchanged in v0.2.38; Glimmer's drafter arrives via setup/launch sidecar, not via `strata drafting`).

**`tools/fork/trains/wolf.policy.json`**
1. New family entry:
   ```json
   {
     "id": "glimmer",
     "title": "Meta Muse-Glimmer 1.5 30B",
     "maker": "Meta Superintelligence Labs",
     "shape": "glimmer",
     "arch": ["muse-glimmer"],
     "programs": ["strata-glimmer"],
     "repos": [
       "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
       "unsloth/Muse-Glimmer-1.5-30B-GGUF",
       "meta-models/Muse-Glimmer-1.5-30B-GGUF"
     ]
   }
   ```
   (`repos` are lower-cased by the loader; matches the three repo constants in `glimmer_family.py`. Western-origin eligibility per docs/WOLF.md.)
2. `network.release_assets`: add `"^strata-glimmer-"` — otherwise the audit refuses every carried glimmer engine ("the train's policy does not let a Terminal download …"), since assets are matched by file-name regex against `https://github.com/Niko1221/Strata/releases/download/v0.2.38/…`.
3. `recommend`: add `"glimmer"` (assumed: appended after `"cascade-3"`).
4. `excluded`: unchanged (glimmer is allowed, not excluded).

**Tests to update**
- `test_fork_train_policy.py`: line ~181 `families() == (INKLING, NEMOCHONK, CASCADE)` and `recommend_order()` — add `GLIMMER` (constants imported from `glimmer_family`, mirroring the cascade pattern); the setup.py-catalog-⊆-families∪excluded test then exercises glimmer automatically.
- `test_fork_wolf_release.py`: line ~251 shapes list `["inkling2", "nemochonk", "cascade3", "glimmer"]`; the mock upstream feed (`engine_entry(shape, …)` builder, docstring "all five shapes on three systems") needs glimmer entries added and expected counts updated (`carried` gains `{"glimmer": 3}`, `left_out.shapes` keeps hy4/ling32/q4_lite) — otherwise `_carry_train` raises "upstream's feed has no engine for the shape glimmer".

## Docs

- `docs/WOLF.md`: line 4 "three families" → four (append **Meta Muse-Glimmer 1.5 30B**); update stale "It lists two families" / "speaks for the two families" wordings; note Glimmer's DFlash drafter sidecar and mmproj vision files fetch beside the model from Meta's official GGUF repo (runtime-gated by the repos list). The `notes` command builds the GitHub release body from this policy + the signed feed, so this wording feeds the release notes.
- `docs/FORK.md`: add the note that GitHub Releases serves assets flat — when a release build calls `feed_tool.py pack-engine` (default `url_prefix="engine/"`), strip the prefix (pass `--url-prefix=""` as the wolf workflow already does at `fork-wolf-release.yml:410`) so entry URLs don't 404 when `build-feed` assembles `strata-feed.json`.
- `AGENTS.md` / `docs/FORK.md`: version references to 0.2.38 / engine 0.1.90.
- ELI5 release-notes draft (PR description): Muse-Glimmer 1.5 30B arrives for Wolf; Cascade-3 measured 45.92 tok/s (carry the measured-on context from the prior wolf release notes verbatim).

## Validation plan (sandbox policy: no full `tools/check`)

1. Targeted pytest: `.venv/bin/python -m pytest terminal/tests/terminal/test_fork_train_policy.py terminal/tests/terminal/test_fork_wolf_release.py terminal/serve/test_parser_think_end_quotes.py -q` (plus any serve tests touching merged `server.py` hunks that fail on import).
2. Cascade-3 build: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` — covers the shared-header merges.
3. `python3 tools/check_no_ggml.py --sources` → 0 problems.
4. **Bake rehearsal in a throwaway `git worktree`** (the wolf bake rewrites the tree in place — never run it on the working tree): `python tools/fork/fork_release.py bake --train wolf`. The bake's stop messages name exactly what needs updating (rulings, replace rows, CHANNEL_SITES/RELEASES_PAGE_SITE, DEFAULT_FEED/PREBUILT_URL, hook sites). `update_cmd.py`'s `DEFAULT_FEED` (line 36) and `setup.py`'s `PREBUILT_URL` (line 314) verified still present in v0.2.38; `drafting_cmd.py` unchanged; `updater.py`'s `channel: str = "stable"` must still appear exactly once (upstream touched that file).
5. Docker CUDA compile of the fork's Cascade-3 (sm_89 + sm_120) only if the shared-header merge is nontrivial — cascade3 sources are unchanged, so the host CMake build normally suffices.

## Release readiness

- `v0.2.38-mbp.rtx.1`: no config change needed (mbp train has no file; the workflow reads the tree version).
- `v0.2.38-wolf.1`: `fork-wolf-release.yml` consumes the updated `wolf.json`/`wolf.policy.json`; sequence = upstream's 164 × 1000 + offset + N. Tagging happens as a follow-up after this PR merges (Wolf cadence policy: batched, ELI5, after live verification on chudmax).

## Learnings / gotchas for future agents

- Upstream v0.2.38 switched newly-built feed entries to **relative URLs** (plain file names); `fork_release.py carry` already rewrites them (`if "://" not in e["url"]: e["url"] = base + e["url"]`), and the audit's `same` check accepts upstream plain URLs by filename. No code change needed — just don't be surprised by short URLs in upstream's feed.
- `feed_tool.py pack-engine` defaults to `url_prefix="engine/"`; GitHub Releases has no folders, so entry URLs must be flat (`--url-prefix=""`), which the wolf workflow already does — that's the docs/FORK.md note.
- The bake only checks `--family NAME` commands in **baked** docs (`docs/TERMINAL_LAUNCH.md`, `docs/MANAGEMENT_PROTOCOL.md`, and `.md` files under `terminal/strata_cli|strata_control|serve`) — upstream's new `--family qwen` examples in other docs (e.g. TROUBLESHOOTING.md) don't stop the bake.
- Every file under `terminal/data/` needs exactly one ruling in wolf.json (`keep` / `remove` / `sources`); a new upstream file stops the bake with a named message. v0.2.38 adds exactly one: `glimmer-sources.json`.
- Fork vs upstream `settings-register.json` additions sit at different line offsets, so the file auto-merges despite both sides appending hundreds of lines.
- The mock feed in `test_fork_wolf_release.py` is the only place `carried`/`left_out` counts are pinned — adding a shape to `feed.shapes` requires touching both the mock feed builder and the assertions.
- **After a merge, regenerate the three generated docs files** or `tools/check --only docs` fails: `python3 tools/capability_table.py --write`, then run `python3 tools/bench_results_index.py` and `python3 tools/settings_register.py` **without** `--check` (they have no `--write`; bare invocation writes). The settings-register regen also normalizes the `first_commit`/`last_commit`/`since` metadata that a merge leaves inconsistent between the two sides — commit the regenerated files and the check stays green (the metadata derives from when each setting name appeared in code, not the JSON's own history).
- **Version bumps for fork-built engines follow `<upstream-lineage>.<fork-patch>`** and live in 4 spots of `engine/src/cascade3/c3_main.cpp`; `tools/fork/cascade3_release.sh` reads the number live from `--version` to name the release pack. Bumped to `0.1.90.1` on this sync (owner's choice) because the merged shared headers compile into the binary.
- **`git worktree add` + symlink for app/host checks on another commit:** `node_modules` is gitignored, so a worktree typecheck needs `ln -s <main checkout>/app/host/node_modules <worktree>/app/host/node_modules`.

## Implementation Notes (in progress)

**Merge (done, commit `3d7af6d3c` on `feature/001103-sync-upstream-v0238-and`):** 15 real conflicts (11 of the 26 candidates auto-merged, incl. `settings-register.json`). All resolutions were unions of fork additions + upstream glimmer. Key structures:
- `server.py` (9 hunks): upstream refactored `sampling_keys` — new `_penalty_keys` helper + a `muse` branch; the fork's `cascade3` kwarg/delegation re-added on top of upstream's structure. Imports unioned (`cascade3_kind` + `muse_kind`/`muse_dialect`, `remote_api` + `muse_vision`). `set_family` chain and strict-model check carry both `cascade3` and `muse` clauses.
- `runner.py`: fork's cascade-3 engine-args block + upstream's glimmer block kept in sequence (mutually exclusive conditions); `is_cascade3` + `is_glimmer` methods, both in `is_native_strata_family`.
- `app/host/server/index.mjs`: resolved with a script — fork's side as base (tool-approval `extra:{...(ask?{tools}:{strata_mcp:...posture==='bypass'})}`) + upstream's `glimmerLocal` local and `glimmerLocal?glimmerEffortWord(thinkKey):` inserted into the effort chain.
- `shape_engine.py`: glimmer is "the fifth" upstream / cascade3 is "the fifth" fork-side → merged comment now says sixth for glimmer; `PROGRAM_TITLES` carries both.
- After resolution: all 60 changed .py files compile (ast.parse); `git diff v0.2.38 HEAD` shows only fork additions (252 files, +72658/−225).

**Wolf config (done):** `wolf.json` shapes `[inkling2, nemochonk, cascade3, glimmer]` + `keep` gains `terminal/data/glimmer-sources.json`; `wolf.policy.json` gains the glimmer family (repos GSQ/Unsloth/meta-models, arch muse-glimmer, program strata-glimmer), `^strata-glimmer-` in release_assets, `glimmer` appended to recommend. `refuse_in_names` unchanged as designed.

**Train-policy module updates (done) in `terminal/strata_control/train_policy.py` (fork-owned):**
- `_SETUP_REVIEWED` += `glimmer_intel_setup`, `install_glimmer`, `mac_glimmer_setup` — read first: all three end in `install_glimmer(a, family, ...)` (auto-wrapped); downloads go through `glimmer_family.urls_for` → guarded `download()` with sha256 pins.
- `DIRECT_FETCH_REVIEWED` += `setup.py`: upstream's `_probe_strata_health` (127.0.0.1 `/health` stale-server probe, glimmer single-pass-update work) — localhost-only, nothing downloaded.

**test_fork_train_policy.py — ALL GREEN (95 passed, 70 subtests).** Updates: GLIMMER constant + import; families/recommend tuples; 10 × offer-words strings (watch line-wrap in string literals — 3 occurrences needed a second pass); `BakedCopy.test_3` renamed to "four families" (catalog sizes[GLIMMER] = `glimmer_family.BUILDS` only — the MCP catalog lists `models`, not `legacy_models`); install-enum checks: the tool's `model` enum is `strata_mcp.own_size_names()` = own-path families' `models` keys in table order with **first-occurrence dedupe** — Ling-3.2's `GSQ-RCO-IQ3_S` and Qwen3.6's `UD-Q4_K_XL`/`Q8_0` shadow glimmer's same-named builds, so the set is pinned (18 names), not the order; the install-tool error wording check now verifies `model must be one of: <names ⊆ train sizes>`; `nvfp4`/`iq3_xxs` dropped from forbidden-word lists (they are glimmer's own words now; `names_left_out` still guards left-out models); `test_4` ram-lines `offered` gains glimmer.

**Progress log:**

**Addendum (post-Fable-review sweep for release blockers):**
- **Cascade-3 version (Fable's point, NEEDS THE OWNER'S DECISION):** `strata-cascade3` reports `0.1.89.2` in 4 places in `engine/src/cascade3/c3_main.cpp` (`--version` print + 3 `engine_name` strings). Nothing mechanical pins it (no test/tool/workflow reads the number except `tools/fork/cascade3_release.sh`, which reads it live from `--version` to name the pack). But the engine binary changes this release (the merged shared headers compile into it), so keeping 0.1.89.2 would label a new binary with the old version. Fork convention: `<upstream-engine-lineage>.<fork-patch>` (0.1.89.1 first release, 0.1.89.2 Metal serve path). Options: **0.1.90.1** (new lineage resets the counter — recommended) or **0.1.90.2** (continues the counter across the rebase). One-line change in 4 spots + docs/CASCADE3.md wording if it names the version.
- **Pre-existing main breakage, FOUND AND FIXED on this branch (53d93d3d0):** `app/host/src/components/ComposerControls.tsx` still carried the dead "Enable connected tools?" Dialog of the pre-posture design, but its `toolsOpen`/`setToolsOpen` declaration was lost in the 0.2.16 layout move — the host typecheck has been red on main since, and the `native-chat.test.mjs` pin "the tools toggle opens no dialog" failed too. Fixed by removing the dead dialog JSX (the test is the record of the settled design: the host's ask/posture gate is the only approval path) and flipping `useTools` directly on the toggle. `npm run typecheck` clean, `npm test` fail 0.
- **Both bakes rehearsed green in throwaway worktrees:** the wolf bake (`--train wolf`, incl. the .md family check, DEFAULT_FEED rewrite, glimmer-sources keep) and the mbp.rtx bake (no --train) both exit 0.
- **Remaining before the release:** (1) the cascade3 version number decision + bump; (2) docs/FORK.md: new sync row (v0.2.38, the 15 conflicts) + the flat-assets note; (3) docs/WOLF.md: four families + Glimmer sidecar note; (4) ELI5 release-notes draft in the PR; (5) PR via propose_pull_request. The release builds/notes run on GitHub Actions (`v0.2.38-mbp.rtx.1`, then `v0.2.38-wolf.1` after live verification on chudmax per the cadence policy).

**Original list (completed):**
1. `test_fork_wolf_release.py`: 7 failed + 24 errors. Root cause confirmed: the mock upstream feed has no glimmer engine entries → `_carry_train` raises `upstream's feed has no engine for the shape glimmer` (fork_release.py:781), which errors the Carry/Audit/Notes fixtures. Fix: add glimmer engine entries to the mock feed builder (`engine_entry(...)` shapes list — currently "all five shapes on three systems"), then update pinned assertions: `TrainFile.test_the_policy_names_the_same_shapes_as_the_feed` (shapes + policy shapes sets), `test_the_wolf_train_is_what_the_owner_settled` (pinned wolf.json fields), `test_what_the_reworded_option_rows_say_is_what_the_code_does` (kv/mtp rows may gain glimmer words), Carry `carried` counts (`{"glimmer": N}`) and `left_out.shapes`, plus any audit expectations listing carried shapes.
2. `tools/check_no_ggml.py --sources` (expect 0 problems incl. `engine/src/glimmer/`).
3. Cascade-3 standalone CMake + CTest (`.scratch/build-c3`, timeout-wrapped).
4. Bake rehearsal in a throwaway `git worktree` (`python tools/fork/fork_release.py bake --train wolf`).
5. Docs: WOLF.md (four families + drafter/mmproj sidecar note), FORK.md (flat-assets note + version bumps), AGENTS.md already at 0.2.38/engine 0.1.90 via the merge.
6. ELI5 release-notes draft in the PR description; PR via `propose_pull_request` against kingdonb/Strata main.
