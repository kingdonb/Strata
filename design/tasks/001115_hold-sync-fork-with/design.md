# Design: Sync Fork With Upstream v0.2.40

## What upstream v0.2.39 + v0.2.40 contains (verified against tag `c4420c0d60`)

- 87 commits since the merge-base `91eb3c22e` (v0.2.38). Two releases inside the range: `Release: bump Strata version to 0.2.39 / engine 0.1.91` and `dsv41: update official HF 5-shard catalog & bump Strata 0.2.40 / Control 0.1.92`.
- **DeepSeek-V4.1-Flash-1214** (`engine/src/dsv41`, 13 commits): new engine, family key `dsv41_family.FAMILY == "deepseek41"` (verified in `terminal/strata_control/dsv41_family.py`), new `terminal/data/dsv41-sources.json`. Carries third-party-ported files ("Project Maya", MIT, NOTICE — flagged to the owner, no decision yet).
- **NemoChonk GSQ-RCO**: kernels across CUDA/HIP/SYCL/Metal + SIMD CPU, wired through catalog/fit/UI, but `NEMOCHONK_GSQRCO_RELEASED = false` in `app/host/server/nemochonk.mjs` and `app/host/src/lib/nemochonk-catalog.ts` (both auto-merge). `nemochonk-sources.json` gains GSQ-RCO rows. Per the owner: leave the switch as upstream has it; no Wolf policy repo entry.
- ~a dozen NemoChonk memory fixes (elastic KV growth, pool shrink, conv-cache, Metal `recommendedMaxWorkingSetSize`), Glimmer prefill sync-stall + vision fixes, TUI delete of local model files, HF cache recognition, `app` 128 MiB body limit, UMA/Strix-Halo and RDNA2 launch fixes.
- Upstream extended `tools/check_no_ggml.py` (+5) and its test (+8) — provenance wording for the dsv41 files; auto-merges.
- Upstream does **not** touch `engine/src/cascade3` (verified: 0-line diff over the range).

## Merge strategy

Follow `docs/FORK.md` "Syncing with upstream" — merge the tag, never hand-apply path diffs:

1. `git fetch https://github.com/Niko1221/Strata.git tag v0.2.40 --no-tags` — the sandbox `origin` is the Helix mirror of the fork and carries no upstream tags. Verify: `v0.2.40` = `c4420c0d60`, `git rev-list --count main..v0.2.40` = 87, `git merge-base main v0.2.40` = `91eb3c22e`.
2. Branch from current `main` (fork `main` is `d790adec9` and moves — rebase onto `main` before opening the PR and say which commit).
3. `git merge v0.2.40` with message `Merge tag 'v0.2.40' into feature/001115-hold-sync-fork-with`. Expect exactly the 16 conflicts below (re-verified read-only via `git merge-tree --write-tree --name-only d790adec9 v0.2.40` during planning).

**Resolution rule (fork's rule):** for each file, take upstream's side and re-apply the fork's addition on top; where upstream fixed what the fork also fixed, take upstream's and drop the fork's. The fork's side of any file = `git diff 91eb3c22e HEAD -- <file>` (inspect **before** staging the resolution; the v0.2.38 merge silently cut two fork lines in hunks where the fork's block ended just before upstream's — `36edb2240` had to restore them).

## The 16 conflicts (fork delta / upstream delta measured, added+deleted lines)

| File | Fork Δ | Upstream Δ | Resolution |
|---|---|---|---|
| `AGENTS.md` | 6+/0− | 2+/2− | Upstream's version + families text (0.2.40, engine 0.1.92, DeepSeek family); keep the fork's pointer lines (FORK.md, AI_REFERENCE, MEDIA_KIT). |
| `app/host/server/index.mjs` | 28+/7− | 20+/11− | Union: fork's tool-approval / strata-gate + Cascade-3 aliases beside upstream's dsv41 + 128 MiB body-limit changes. |
| `app/host/src/lib/native-catalog.ts` | 4+/1− | 9+/5− | Union: fork's Cascade-3 catalog row + upstream's dsv41 row. `NEMOCHONK_GSQRCO_RELEASED` lives in `nemochonk-catalog.ts` (auto-merges, stays `false`). |
| `docs/bench-results/README.md` | 4+/1− | 2+/1− | Take upstream's side, then regen: `python tools/bench_results_index.py` in a clean checkout. |
| `engine/metal/src/mtl_rt.mm` | 77+/2− | 635+/1− | **Hardest file.** Take upstream's Metal work wholesale, re-apply the fork's Qwen3.6 additions beside it: `DispatchTally`/`tally_on`/`serial_graphs` fields, `tally_bucket()`, `STRATA_Q36M_DISPATCH_LOG` env read, `dispatch_tally_reset()/dispatch_tally()/set_serial_graphs()`. Delicate spot: the fork changed `pipeline(...)`'s `reflection:nil` → `&refl` while upstream rewrote `pipeline()` — merge both intents. **Cannot be compiled here (macOS only) — say so in the PR.** |
| `terminal/data/settings-register.json` | ~6k churn | 783+/721− | Generated file — never hand-merge. Take upstream's side, then run `python tools/settings_register.py` on the merged tree so the fork's STRATA_* entries return; keep only new entries with `status`/`owner`/`note` filled. The config-snapshot check must stay green. |
| `terminal/serve/server.py` | 373+/79− | 157+/22− | Union: fork's Cascade-3 serving/dialect/monitor lines beside upstream's tool-arg streaming, `[IMG]` placeholders, dsv41 dispatch, legacy `all_cached` acceptance. |
| `terminal/serve/server_parts/http_api.py` | 3+/1− | 11+/1− | Union. |
| `terminal/serve/test_family_name.py` | 1+/1− | 2+/1− | Union: fork's `cascade-3` row + upstream's `deepseek41` row in the family-name table. |
| `terminal/serve/test_inkling_card_sampling_7092.py` | 1+/1− | 2+/1− | Union, same shape (fork added nemochonk/cascade-3 rows at `0fc2615dc`; upstream adds deepseek41). |
| `terminal/setup.py` | 122+/12− | 355+/29− | Take upstream's dsv41 integration; re-apply the fork's Cascade-3 wiring: `private_config` import + mode-keeping calls in `migrate_run_configs`/`write_config`/`write_setup_config`, `cascade3_family` in the strata_control import line (upstream's line now also carries `dsv41_family`), the `CASCADE3_FAMILIES` table, `CASCADE3_FAMILIES` in `special_fams`/`skip`, and the `--kv-dtype`/`kv_dtype` plumbing. |
| `terminal/strata_cli/launch/catalog.py` | 18+/6− | 4+/1− | Union: fork's Cascade-3 launch rows + upstream's dsv41/Uma rows. |
| `terminal/strata_cli/launch/screens.py` | 32+/1− | 133+/8− | Union: fork's Cascade-3 screen bits + upstream's dsv41 screens. |
| `terminal/strata_cli/launch/settings.py` | 12+/1− | 97+/5− | Union. |
| `terminal/strata_control/shape_engine.py` | 11+/3− | 17+/3− | Union `CASCADE3_SHAPE` + upstream's dsv41 shape; the ordinal comments ("fifth", "sixth") drift at every family add — renumber so they read consistently after the union. |
| `terminal/tools/strata_mcp.py` | 274+/27− | 97+/7− | Union: fork's built-in Strata tools beside upstream's serving-mcp-tools-guard / inferenceBodyLimit / dsv41 tool lines. |

## Wolf train: nothing to add (verify only)

`deepseek41` is **already** in `tools/fork/trains/wolf.policy.json` `excluded` (pre-added at `678e5e382`) and in `LEFT_OUT` in `terminal/tests/terminal/test_fork_train_policy.py` (L53). The policy test's dynamic rule ("every family in `setup.py`'s tables must be under `families` or `excluded`", ~L250) enforces the rest. Verified in planning: upstream's family key is literally `deepseek41`, so the existing test line covers it — **no new test line needed**; add one only if the merged tree surfaces a differently-spelled family key. `families`/`recommend` stay `(inkling-2-mini, nemochonk, cascade-3, glimmer)`. No repo entry for the GSQ-RCO packs.

Ruling on the new data file: `terminal/data/dsv41-sources.json` — run the three Wolf test files; if the bake's self-test stops on the unknown file, rule it (family is excluded, so it does not need a `package.keep` row the way `glimmer-sources.json` did) and record the ruling in the PR.

## Docs

- `docs/FORK.md`: add the v0.2.39/v0.2.40 sync row; update the "push the upstream tags" list line (see Open Question on tag push).
- `AGENTS.md`: resolved in the conflict (version line + families list become upstream's).
- Regens as needed: settings-register (above), bench-results index, `docs/CAPABILITIES.md` if the docs check asks for it.
- Session log: append the sync + the cross-engine read results to `docs/chudmax-sessions/`.

## Cross-engine read (FORK.md "Carrying a fix across engines" — read, not implement)

42 commits touch `engine/src/{nemochonk,glimmer,dsv41,core,kernels}`. The v0.2.39 lessons are already ticketed (`docs/chudmax-sessions/2026-12-23.md`: elastic-KV/OOM, one-accumulation-order, prefill host-syncs). This task scans the commit list once more for anything the session log missed (candidate: `cpu_pool` affinity/`--pool-cores` fix, `core/generate` UMA cache-cap off-by-one), records each as a candidate Cascade-3 ticket in the session log and PR, and implements none of them here.

## Validation plan (sandbox policy §3: no full benchmark sweeps; no GPU needed — v0.2.40 changes no engine binaries and Cascade-3 is untouched)

1. `python3 tools/check_no_ggml.py --sources` → 0 problems.
2. Cascade-3 standalone: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` → 14/14.
3. Targeted pytest (the Fork check's file list + the touched serve/launch areas): `test_cascade3_control.py`, `test_fork_private_run_configs.py`, `test_fork_train_policy.py`, `test_fork_wolf_e2e.py`, `test_fork_wolf_release.py`, `serve/test_cascade3_dialect.py`, `serve/test_cascade3_kind.py`, `serve/test_cascade3_resume.py`, `tools/test_cascade3_reference.py`, `serve/test_family_name.py`, `serve/test_inkling_card_sampling_7092.py`, `setup` tool tests if present.
4. App host: `npm run typecheck` && `npm test` in `app/host` (two conflicted files there).
5. `python tools/check` in the sandbox (the user's done-when): `python tools/check --list` first, then run the steps (with `--only STEP` and `timeout`), logging to `.scratch/`. Name any step that could not run in the PR (expected candidates: the CUDA/HIP compile steps — no nvcc/toolkit here; the CPU CMake preset runs fine).
6. Adjacent-hunk loss check: `git diff v0.2.40 HEAD --` greps prove the fork-only markers survived (`CASCADE3_FAMILIES`, `private_config`, `strata-cascade3`, `STRATA_Q36M_DISPATCH_LOG`, CASCADE3_SHAPE).
7. Fork check steps green locally before pushing (that is exactly steps 1–3); the GitHub Fork check runs them again on the PR.

## Learnings / gotchas for future agents

- Upstream tags must be fetched from `https://github.com/Niko1221/Strata.git` (the Helix `origin` mirror carries only the fork's tags). `--no-tags` keeps other upstream tags out.
- `git merge-tree --write-tree --name-only <ours> <theirs>` reproduces a trial merge read-only — no worktree touched. Use it to re-verify a conflict list before planning resolutions.
- `terminal/data/settings-register.json` is generated; both sides' churn is mostly regen ordering. Resolve by regen, never by hand-merging hunks.
- The `shape_engine.py` ordinal comments ("is the fifth/sixth …") must be renumbered in every union that adds a family — mechanical, but a wrong number makes the serve table tests fail.
- Every family added upstream must land in the Wolf policy under `families` or `excluded` or `test_fork_train_policy.py` fails (dynamic rule); `deepseek41` was pre-added to `excluded` ahead of this sync.
- The Wolf `package.keep` list in `tools/fork/trains/wolf.json` only needs a sources file for an *offered* family (glimmer precedent); an excluded family's data file is handled by the bake's refusal rule instead.
- Sandbox terminal: pass the working directory via the `cd` **parameter**, not an inline `cd <dir> && …` — during planning the inline form intermittently failed with "tool input was not fully received" while the parameter form worked.
- After a merge, upstream workflows added under new filenames start enabled — after this PR, check `gh workflow list --all` and disable what the fork does not need (FORK.md "CI in the fork").
