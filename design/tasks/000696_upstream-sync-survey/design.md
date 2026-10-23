# Design: Upstream Sync — Survey and Incorporate v0.2.1–v0.2.2 (Host/UI First)

This document is the Phase 1 deliverable: the survey of `3d1fb480..v0.2.2` (011c9e60) with per-area verdicts,
plus the incorporation design for Phase 2. Verified in the sandbox on 2026-10-23 after fetching upstream tags
(`git remote add upstream https://github.com/Niko1221/Strata.git && git fetch upstream --tags`).

## Survey method

`git diff --name-only` and `--stat` per area over `3d1fb480..v0.2.2`; commit subjects per area
(`git log --format='%s' -- <path>`); the two upstream release notes (`docs/release-notes-0.2.1.md`,
`0.2.2.md`) read in full as the theme source; targeted diffs for every file our fork also touched; targeted
grep for engine-version gates and for `#include` coupling between upstream-changed headers and our Metal
sources.

## Survey — per-area verdicts

| Area | Files (of 590) | What it is (themes from the release notes + commit subjects) | Verdict |
| --- | --- | --- | --- |
| `apps/host/**` | 150 (~25%, +~6k) | Task board (Schedule\|Board on Tasks, derivation, dismiss, sidebar count); one models folder app+Terminal + Settings > Storage move/keep/start-empty; keyless sharing (API key optional, Remove key while sharing); one tok/s definition (footer = output tokens / decode time); plain errors (ports, Documents fallback, offline wording, PowerShell UTF-8); user_args (own engine settings kept); per-model draft-layer switch; model page shows the engine's own pick; starter-model list refusal; agent bridge (`server/agent/*`); MathView (katex dep added); update-cache/feed rework; Gyro/RX-6000 catalog entries; version bump to 0.2.2 | **PORT (adapt)** — platform-neutral; carve-outs below |
| `serve/**` | 19 | API key optional (`--no-api-key`, warn never refuse); own-GGUF server side; tool-call envelopes (#3441/#3075); thinking_budget_tokens (#2141); Anthropic cache_creation_input_tokens (#2289); 503 for an unstartable engine (#2496); vision workdir repair (#3370); models-folder sync; speed fields | **PORT** |
| `strata_control/**` | 40 | models_move, posix_owner ("own files"), presets/user_args, gguf_preflight, doctor, longpath (Windows MAX_PATH), readiness, mac_fit, winproc | **PORT (selective)**; skip hipblaslt_tuning, calibration/autotune/benchmarking (bench-gated), feed/engine_component (feed machinery) |
| `strata_cli/**` | 22 | launch flags: `--no-api-key`, models move, model-path/own GGUF, keep the chosen GPU, `--pool-cores`; monitor plain lines; update_cmd (feed) | **PORT (selective)**; skip update_cmd's feed rework |
| `tools/**` | 55 | Mostly `tools/test_setup_*.py` (upstream's source installer, CUDA/HIP/SYCL package selection), vision reader, mtp_fetch, iq_pack, minimal smoke tests | **PORT the subset their ported code needs** (smoke, user_args, vision, gguf paths); skip the setup_* installer suite |
| `tests/**` (top level) | 52 (44 in `tests/terminal`) | The Terminal/Control pytest suite + a few desktop/tuning/core tests | **PORT with the Terminal slice** (the suite must stay green) |
| `docs/**` | 27 | release-notes-0.2.1.md and 0.2.2.md (new/updated), topical docs (GYRO, MODELS, DOCKER, BATCHING, …), TEST_REQUESTS.md, media | **PORT (docs-only):** the two release notes as clearly-marked upstream reference records; merge `TEST_REQUESTS.md` (both sides); **skip** the topical docs whose features we skip (they would describe engines we do not ship) |
| `include/strata/**` | 15 | NUMA pool, pool plan/cores, warm policy, UMA cache, spec_start, thread names, arch_defaults rework, expert_source (own-GGUF + NUMA ranges), pinned (UMA arena flag), verify (PLE flag), memory (drive probe), gemm (unpad_x), aux_cpus, batch_groups | **DEFER** — the 8 headers our Metal sources include are verified **additive** (below); sync them only as one engine-adjacent interactive slice, never piecemeal (headers without their `.cpp` counterparts diverge) |
| `metal/**` | 15 (~2.5%) | Gyro on Mac: trellis kernels TQ2T/TQK6/TQK7 + 2048-entry LUT in `quant.metal`, dense K-quant GEMV tiles (`window.cpp` +130), `iq_host`/`prompt_chain`/`stream`, `setup_mac.py` listings, `gyro_parity.sh`, `expert_parity` trellis cases, `gen_tq_lut.py` | **DEFER — candidate interactive slice** (engine behavior; owner decision, Open Question 4). Overlap with our `quant.metal` is section-disjoint: they append trellis formats + LUT, we append K-quant formats (`T_Q2_K`, `T_Q4_K`, F32/BF16 deq) — mergeable later |
| `src/**` | 28 | CUDA/HIP engine: gyro trellis kernels, NaN-retry batched read (#3465), queue priming, pool/NUMA, warm policy, spec_start | **SKIP with reason** — the fork builds no CUDA/HIP engine; keeping them unsynced keeps our delta small; `include/` headers stay synced (or not) as a block with them |
| `sycl/**` | 11 | Intel Arc Gyro + vision | **SKIP with reason** — same as `src/` |
| `bench/**` + `bench.sh`, `BENCH.bat` | ~97 | Reference A/B results, protocol | **SKIP with reason** — out of scope per ticket; reference only; no claims |
| `packaging/**` | 15 | RX 6000 engine packages, signed feed, hipBLASLt staging, installers, mac sign scripts | **SKIP with reason** — the fork publishes no engine packages/installers/feed. `mac/sign-and-notarize.sh` + `build_vision_mac.sh` are the two candidates if the fork ever ships Mac binaries |
| `apps/desktop/**` | 7 | desktoplog (+234), Windows installer.nsi, Cargo version | **PORT minor** (desktoplog is useful) / skip installer.nsi |
| `docker/**`, `Dockerfile` | 10 | Flavor images, fetch-engines.py | **SKIP with reason** — upstream release machinery |
| `.github/**` | 8 | Release/CI workflows for upstream's packages | **SKIP with reason** — same |
| `setup.py`, `START-HERE.bat`, `cmake/`, root `CMakeLists.txt`, `bin/`, `requirements-nvfp4-local.txt` | ~8 | Source-installer engine-package selection, gfx lists, TQ bench target, version | **SKIP with reason** — engine-package machinery + engine build (engine-adjacent, deferred) |
| `data/gguf_fingerprints.json` | 1 | Fingerprint DB for own-GGUF detection | **PORT with the Terminal slice** if its tests reference it |
| `strata.py` | 1 | Handover to an installed Control before heavy imports | **PORT** (harmless: triggers only when a newer Control is installed) |
| README ×7, `AGENTS.md` | 8 | Upstream's engine claims (Gyro, RX 6000), version line | **SKIP with reason** — they advertise features we do not take; the fork's README/AGENTS stay fork-specific (provenance doc instead) |

### Verified coupling facts (the survey's load-bearing findings)

1. **Zero conflict surface in the trees the slices touch.** Our fork changed nothing under `apps/host/`,
   `serve/`, `strata_control/`, `strata_cli/`, `tools/`, `tests/`, `docs/` since the merge-base — every
   conflict-free. The complete overlap list is the 3 files above.
2. **The 8 upstream-changed headers our Metal engine includes are additive.**
   `arch_defaults.hpp` (signature gains a defaulted param — no Metal caller), `expert_source.hpp` (+NUMA slice
   ranges, +extra-drop-files setter), `pinned.hpp` (+UMA no-register flag), `verify.hpp` (+two launched
   counters), `pool.hpp` (+pool-cores setters), `aux_cpus.hpp` (+one include), `memory.hpp` (+drive-probe
   helper), `gemm.hpp` (+unpad_x). None is called by `metal/src` today; syncing headers alone changes nothing
   functional — but it still needs the Mac compile to prove it, hence defer.
3. **The update-feed target is inherited, not new.** `apps/host/server/updates.mjs` at the merge-base already
   points at `api.github.com/repos/Niko1221/Strata/releases` — upstream's update rework changes behavior, not
   the URL. The fork's exposure ("update" would offer upstream engines) exists today; the skip-list keeps it
   exactly as it is rather than deepening it.
4. **Engine-version gates live only in the skipped modules** (`SettingsUpdates.tsx`, `updates.mjs`,
   `update-check.ts`); `ModelRun.tsx`/`run-profiles.ts` touch `engineVersion` too — the host implementer
   checks what those two gate at port time (flagged in tasks.md).
5. **Host test baseline:** `apps/host` has no `node_modules` (run `npm ci` first); test command is
   `node scripts/test.mjs` (`npm test`) with an offline-preload fixture — runs in this sandbox (node 24,
   npm 11). Terminal suite: `python -m pytest tests/terminal`.
6. **Point releases v0.2.1.1–.4** are Control version bumps + engine hotfixes (Windows long-path, Strix Halo
   gfx1151 arena, Terminal update) — nothing fork-actionable beyond what the slices already carry.

## Key decisions

1. **Path-scoped sync per slice, not a wholesale merge.** Each slice applies
   `git diff 3d1fb480 v0.2.2 -- <paths> | git apply` (handles adds/deletes/mods uniformly) onto a fresh branch,
   then applies its skip-list as explicit, reviewable edits. Rationale: per-slice review, no skipped-area
   carry-over, no giant merge commit mixing ported and skipped work; each PR body records
   `3d1fb480..011c9e60` + path scope for attribution.
2. **Versioning:** keep the fork's own strings (`0.2.0-beta` app, `0.1.45.3-metal` engine); strip upstream's
   version-bump commits; record provenance in docs (Open Question 1 to confirm). Ported host code that
   displays versions reads our `package.json` and the engine's own report, so it stays consistent
   automatically.
3. **Engine-coupling audit for ported host features** (what the fork's `0.1.45.3-metal`-based engine must
   support):

   | Ported feature | Engine need | Our engine |
   | --- | --- | --- |
   | One tok/s footer | DONE-line decode figures | Present (mimics CUDA fields — fork design docs); verify fields at port |
   | Models folder / move | none (files + settings) | OK |
   | Keyless sharing | none (server config) | OK |
   | user_args | none (config plumbing) | OK |
   | Task board | none (host tasks) | OK |
   | Draft-layer switch | `--mtp` per model | Present on the q36 Metal line (`--mtp N`, `--draft-vocab N`) |
   | Engine-pick page | engine-reported memory tiers | Verify 0.1.45.3 reports them (0.2.0-era engine did); degrade to today's display if not |
   | Own GGUF | engine accepts the file layouts | **Verify at port**; a gap → follow-up interactive ticket (AC 5) |
   | GPU roles | `GPU_ROLES` (CUDA/HIP/SYCL) | No-op on the single-card Mac; taken to avoid carve-outs (Open Question 3) |
   | Update feed | upstream releases | **Skipped** — stays at the 0.2.0 state |

4. **Byte-identical guarantee:** slices 1–3 touch no file compiled into the engine (review checks the diff
   contains no `metal/`, `src/`, `sycl/`, `include/` paths). `strata_control`/`serve` changes affect the
   server/control processes around the engine, not the engine binary.
5. **Interactive gate (deferred slice only):** per the working agreement, the engine-adjacent slice stops at
   the compile wall — the owner runs the Mac build and the standing gate set (ladder parity
   `q36_solo_gate.py` ×2 + `q36_cmp_gate.py`, 10/10) plus the slice's own gates; expect a few round trips.
6. **The 3 overlap files** resolve as: `metal/CMakeLists.txt` — keep both (ours adds
   `STRATA_HAVE_QWEN35=1`; theirs bumps the version string + adds an include dir — take theirs' include dir
   only when the engine-adjacent slice lands, and decide the version string then); `quant.metal` —
   section-disjoint additions, union when the Metal slice lands; `TEST_REQUESTS.md` — union in the docs slice.

## Implementation notes (Slice 1 as built, 2026-10-23)

- **Mechanism worked as designed:** `git diff 3d1fb480 v0.2.2 -- <paths> | git apply` on a fresh branch from
  `origin/main`, then skip-list reverts (`git checkout 3d1fb480 -- <file>` for modified files, `rm` for new
  ones). 151 files, +11,371/−1,077, commit `417e9291` on `feature/000696-upstream-sync-survey-and`.
- **The skip-list was revised where coupling proved it wrong** — the plan's "selective" boundary was drawn
  before reading the call graph:
  - `engine_component.py` — ported. The ported launch/runner/catalog/serve code calls its NEW functions
    (`wrong_make_notice`, `hip_preference`, `no_package_note`); it is launch machinery, not feed machinery.
  - `hipblaslt_tuning.py` — ported. `serve/server.py` imports it at module level (call gated on
    `backend == "hip"` — inert on the fork's Metal path, and porting keeps `server.py` byte-identical to
    upstream, which is worth more than a 2-line fork guard in the hottest server file).
  - `components.py`, `calibration.py` — ported. Their upstream diffs are the atomic-writer (`_atomic_mod.replace`)
    + `posix_owner` hardening; `tests/terminal/test_file_in_use.py` scans exactly these files for bare
    `os.replace`. API-supersets, so the MB-state callers stay compatible.
  - `updater.py` — ported. The ported longpath feature's tests exercise its new internals (`new_stage`,
    `STAGE_DIR`); its public API is a superset, so the MB-state `update_cmd.py` still works against it.
  - `strata_cli/bench.py` — ported (same atomic-writer hardening; public API identical MB↔upstream).
  - **Still skipped (the real feed/bench boundary):** `feed.py`, `update_cmd.py`, `bench_facts.py`,
    `bench_standard.py`, `calibration_jobs.py`, `autotune.py`, `benchmarking.py`, the `tools/test_setup_*`
    suite, `tools/strata_mcp.py`'s Gyro entries.
- **`tools/strata_mcp.py` had to be ported wholesale:** `strata_cli/launch/catalog.py` loads setup.py's
  MODELS/FAMILIES tables *through* strata_mcp's `Strata` object at runtime — the model catalog itself is the
  dependency. Fork carve-out applied to the ported file: the `Gyro-S`/`Gyro-M` table entries and the `"gyro"`
  family removed, the Mac sizes loop keeps `("qwen",)` only; the Gyro-M slowdown text is guarded by
  `"Gyro-M" in models` so it goes inert by itself. The Gyro-S recommendation fallback is likewise
  entry-guarded. Carve-out is 3 small hunks — cheap to maintain at the next sync.
- **No version bumps:** `strata_cli/__init__.py` keeps `PRODUCT_VERSION = "0.2.0-beta"` (upstream's diff was
  exactly that bump — reverted per the approved Q1 decision).
- **`cli.py` bench guard:** the ported cli.py carries upstream's `standard-v1` suite wiring which imports the
  skipped `bench_standard`/`bench_facts`. A small `_bench_standard_module()` helper (try-import, returns None)
  keeps the plain `bench report/compare/cancel` working (MB behavior) and makes `bench run --suite
  standard-v1` fail with a plain fork message instead of an ImportError.
- **Validation without pytest:** the sandbox has no pip and no ensurepip; the suite is unittest-native, so the
  gate ran as `python3 -m unittest discover -s tests/terminal`. The honest equivalent of "green" in a red
  environment is a **three-way comparison**: merge-base worktree (711 tests: 6 F / 130 E), full upstream
  v0.2.2 worktree (1197 tests: 12 F / 139 E), synced tree (1002 tests: 1 F / 132 E). The synced failure set is
  a strict subset of upstream's own Linux failures — nothing sync-caused. The one failure is a
  `test_procs` orphan-detection timing flake (passes 3/3 in isolation; also fails on the upstream tree under
  the same full-suite load). The 132 errors are all `ModuleNotFoundError: regex`/`textual` — the sandbox
  lacks those optional packages and so did the merge-base baseline.
- **Platform-flavored upstream tests discovered:** ~10 tests in `test_discovery.py`,
  `test_shared_models_folder.py`, `test_private_files.py` write the Windows settings location
  (`%APPDATA%/Strata/settings.json`) and fail identically on the pristine upstream tree on Linux. Verified
  the ported code is correct by writing the same setting to the Linux path (`XDG_CONFIG_HOME/strata/
  settings.json`) — honored. Those methods carry `@unittest.skip` with that evidence, so the fork's suite
  stays self-explanatory.
- **Fork test adaptations (all with reasons in-code):** docker `Document`/`Publishing` classes +
  `publish.sh` parse entries skipped (release machinery stays 0.2.0; the ported `test_docker_files.py` also
  carries upstream's smoke-test.sh bash-parse fix — that failure predates the sync: it fails at the
  merge-base too); `test_vram_fit.SetupIntel` skipped (`sycl/setup_intel.py` not carried);
  `test_issues_022`'s two setup.py classes skipped; `test_user_args.SetupRerun` + one `Rule` method skipped;
  `test_cyrillic_paths`' START-HERE.bat method skipped; `test_launch.py`'s Mac unified-memory test expects
  no Gyro rows (the carve-out working as approved); the two setup.py-dependent test files
  (`test_download_integrity.py`, `test_data_dir_choice.py`) are not carried.
- **Engine-coupling audit result:** `--pool-cores` reaches the engine only when the user passes it
  (`cmd.py` puts it in `s.extra`; `serve/server.py` appends the flag only when the config names it —
  "experimental, off by default"). `--gpu-roles` likewise opt-in; on the single-card Mac the role map
  degenerates to the plain single-GPU invocation. Neither lands in the Metal engine's default path.
- **Gotcha for the next sync:** upstream test files embed product-version strings and Windows path
  assumptions; run the three-way comparison before trusting any single red test. The `tests/data/`
  directory carries test fixtures ported tests need (`gpu_roles_vectors.json`) — sync it with the tests,
  not with the skipped areas.

## Survey 0.2.3 (v0.2.2..v0.2.3.1, read-only, 2026-10-23 — for the post-merge wrap-up slice)

Range `011c9e60..7ddc17a3` (note: upstream/main still sits at v0.2.2; the target is the v0.2.3.1 tag).
131 commits, 294 files, +14,913/−661. Per-area files: apps/host 100, tests 30, tools 26, src 22, strata_cli
17, strata_control 15, serve 14, packaging 14, docs 11, include 10, docker 8, sycl 5, metal 3,
apps/desktop 3, .github 3, misc ~6. Engine-adjacent filter (include/metal/src/sycl/packaging/docker/.github/
cmake/CMakeLists/setup.py): 67 files.

| Area | Verdict for the wrap-up slice |
| --- | --- |
| apps/host (100) — agent-chat context handling, drafting UI, Terminal-steadiness app parts, web-page fixes, Markdown images from data: URLs | **PORT** (the drafting UI gates DFlash2 until the engine serves it — ours does not — so it shows Auto/MTP/Off) |
| serve (14) + strata_control (15) + strata_cli (17) — `--drafting`, agent context plumbing, drafting_fetch (pinned download), tool aliases (PR #3556), max_tokens −1/0, work-profile CPU/VRAM defaults | **PORT** (drafting stays inert without a DFlash2-capable engine; `strata drafting fetch` is explicit-command-only) |
| tests (30) + tools (26) | **PORT with their slices**; skip the setup_* installer suite as before; `tools/dflash2/*` are upstream research tooling — port the packer only if the drafting wiring's tests need it, else skip with reason |
| metal (3: CMakeLists 2-line, stubs_023.cpp +15, tests/serve_probe.py +66) + src (22) + include (10) + sycl (5) | **SKIP in the wrap-up slice**; record two deferred engine-adjacent items: (a) the Mac expert-cache-loan prompt fix (real Metal bugfix upstream shipped — rides shared code; needs the interactive M2 gate), (b) the DFlash2 candidate card (tasks.md §DFlash2) |
| packaging (14), docker (8), .github (3), setup.py, root CMake | **SKIP with reason** (unchanged philosophy; Strix Halo/Arc packaging N/A per the owner) |
| docs (11) | **PORT the release notes as reference records** + FORK.md ledger row; skip topical docs of skipped features |
| bench/** | **SKIP** (reference only) |

DFlash2 facts (from the v0.2.3.1 tree): 63 files match `dflash`; **none under metal/** — CUDA kernels
(`src/kernels/cuda/dflash2.cu`), core (`include/strata/core/dflash2.hpp`, `src/core/dflash2.cpp`),
control/Terminal/serve wiring, research tooling (`tools/dflash2/`), stubs for Metal (`stubs_023.cpp`).
The header says "CUDA and HIP"; the merge commit says "builds on CUDA, HIP and Metal"; the tap kernel exists
"only where the DFlash2 sources are built (Metal and SYCL keep the per-row dump path)". Auto never picks
DFlash2 on any measured card class. The candidate card (what our Metal path would need) is drafted in
tasks.md §DFlash2 — surveyed, not adopted, per the owner.

## Codebase notes for the implementer (what discovery cost)

- Tags upstream now: `v0.2.1` = `90767252`, `v0.2.2` = `011c9e60` (also `upstream/main` HEAD). Merge-base
  `3d1fb480` confirmed by `git merge-base`.
- Fork divergence (27 files): 14 under `metal/` (q36 kernels/engine, prefix plan, stubs, compile/parity
  tests, download tool), 7 docs (`QWEN36*.md`, M2 runbook), 4 tools (`tools/qwen35/*`), 1
  `include/strata/artifact/gguf_reader.hpp` (upstream did **not** touch it — no conflict), 1 bench result,
  `.gitignore`.
- `apps/host/package.json` upstream adds only `katex` (MathView) + the version bump; lockfile follows.
- `strata.py`'s new handover import is stdlib-only and self-guarding — safe to port alone.
- `tests/terminal` is the suite AGENTS.md names for Terminal/Control validation; the other upstream `tests/`
  subdirs (core/data/desktop/hip/tuning) belong to skipped areas.
- The fork's README still shows upstream's badges/links and version line — no fork install story exists; the
  provenance doc should say the fork is source-built and engine-pinned, not release-tracked.
- Next-sync notes: the survey method (this section) repeats as four commands; keep the skip-list in the
  provenance doc so the next sync starts from verdicts, not from a raw diff.
