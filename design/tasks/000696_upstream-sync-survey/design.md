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
