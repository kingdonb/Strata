# Implementation Tasks: Upstream Sync — Survey and Incorporate v0.2.1–v0.2.2 (Host/UI First)

Phase 1 (survey) is delivered with this spec — `design.md` §Survey carries the per-area verdicts and is
normative for the skip-lists below. Phase 2 works in slices, one PR each, host/UI first. Every slice branch is
built from `main` and applies `git diff 3d1fb480 v0.2.2 -- <paths> | git apply`; every PR body records the
upstream range, the path scope, and the skip-list applied. PR titles carry the area prefix per CONTRIBUTING.md.

## Slice 1 — Terminal / Control / serve sync (PR, area `[TUI]` or `[Other]`)

- [x] Sync `serve/`, `strata_cli/`, `strata.py`, `tests/terminal/`, `data/gguf_fingerprints.json` (if tests
      reference it) and the selective `strata_control/` set (models_move, posix_owner, presets/user_args,
      gguf_preflight, doctor, longpath, readiness, mac_fit, winproc + their tests)
- [x] Apply the skip-list inside `strata_control/`: `hipblaslt_tuning.py`, `calibration*`, `autotune`,
      `benchmarking`, `feed`, `components`, `engine_component` (bench-gated / feed machinery) — **as built:
      revised** (see design.md §Implementation notes — `engine_component`, `hipblaslt_tuning`, `components`,
      `calibration` proved required by ported callers/tests and were ported; `feed`, `update_cmd`,
      `calibration_jobs`, `autotune`, `benchmarking` stayed at the 0.2.0 state)
- [x] Apply the skip-list inside `strata_cli/`: `update_cmd.py` feed rework (keep the 0.2.0 update behavior)
- [x] Sync the `tools/` subset their ported code needs (minimal smoke, user_args, vision, gguf paths tests);
      skip the `tools/test_setup_*.py` installer suite — **as built:** `tools/strata_mcp.py` ported wholesale
      (the runtime catalog surface `launch/catalog.py` loads) with the Gyro model entries carved out;
      `tools/vision/` ported (the Mac Metal GPU reader — fork-relevant, standalone binary)
- [x] Engine-coupling audit: confirmed the ported serve changes do not depend on CUDA/HIP/SYCL-only engine
      flags on the Metal path (GPU roles pass-through stays inert on the single-card Mac; `--pool-cores`
      accepted by the CLI, ignored by our engine — verified opt-in: neither flag reaches the engine unless
      the user asks)
- [x] Validate: the suite is unittest-native and the sandbox has no pip/pytest — validated with
      `python3 -m unittest discover -s tests/terminal` (1002 tests) plus the three ported `tools/` test
      modules. Result: **1 failure** (a timing flake that also fails on the pristine upstream v0.2.2 tree
      under the same load; passes 3/3 in isolation), **132 errors** all from missing optional packages
      (`regex`, `textual` — the merge-base baseline lacks them too), **97 skips**. The failure set is a
      strict subset of the pristine upstream v0.2.2 tree's own failures on Linux (151 over 1197 tests) —
      verified by running the full upstream tree in a worktree
- [x] Open the PR (upstream range + skip reasons in the body)

## Slice 2 — Host app sync (PR, area `[GUI]`)

- [x] Sync `apps/host/**` (server, src, tests, scripts, `package.json` + lockfile with the katex dep) and the
      `apps/desktop` `desktoplog.rs` minor
- [~] Carve-outs (keep at the 0.2.0 state): `server/updates.mjs`, `src/lib/update-cache.ts`,
      `src/lib/update-check.ts`, `server/update-messages.mjs`, `src/components/SettingsUpdates.tsx` — take no
      update-feed rework; no Gyro or RX-6000 catalog/model entries; no version bump
      (`package.json` stays `0.2.0-beta`) — **as built: revised** (see design.md §Implementation notes —
      the update modules are ported because ported code/tests import them; the feed target itself is
      unchanged from the inherited 0.2.0 state; installer.nsi and all version strings stay 0.2.0-beta;
      Gyro/RX-6000 needed no carve-out — the host's references are engine-report-guarded)
- [ ] Engine-coupling audit results recorded in the PR: DONE-line fields for the tok/s footer; whether
      `ModelRun.tsx`/`run-profiles.ts` engine-version references gate anything our engine fails; the
      engine-pick page's memory-tier report (degrade gracefully if our engine does not report it)
- [ ] Own-GGUF check: the host/Terminal acceptance must not advertise file layouts the Metal engine refuses —
      if a gap is found, file the follow-up interactive ticket instead of fixing it here
- [ ] Validate: `npm ci && npm test` green in `apps/host` in the sandbox
- [ ] Confirm the slice diff touches no `metal/`, `src/`, `sycl/`, `include/` path (byte-identical engine, AC 5)
- [ ] Open the PR

## Slice 3 — Docs + provenance (PR, area `[Docs]`)

- [~] Add `docs/release-notes-0.2.1.md` and `docs/release-notes-0.2.2.md` as clearly-marked upstream reference
      records (upstream's own claims on their hardware — not ours)
- [ ] Merge `docs/TEST_REQUESTS.md` (the one real doc overlap: keep both sides' additions)
- [ ] Write the provenance doc (README section or `docs/FORK.md`): synced-through `011c9e60`, merge-base
      `3d1fb480`, the skip-list with one-line reasons, next-sync notes (the four-command survey method)
- [ ] Confirm the fork's own `QWEN36*.md` / M2 docs are untouched
- [ ] Open the PR

## Slice 4 — Engine-adjacent sync (DEFERRED, INTERACTIVE, opt-in — only on owner approval, Open Question 4)

- [ ] Owner decides scope: (a) shared `include/strata/` headers block + their `.cpp` counterparts, and/or
      (b) Metal Gyro port (`quant.metal` trellis types + LUT, `window.cpp` dense tiles, `iq_host`,
      `prompt_chain`, `stream`, `setup_mac.py`, `gyro_parity.sh`, `expert_parity` cases, `gen_tq_lut.py`)
- [ ] Design pass in a fresh spec ticket (this ticket does not carry the engine design)
- [ ] Interactive: stop at the compile wall; the owner runs the Mac build, the standing gate set (ladder
      `q36_solo_gate.py` ×2 + `q36_cmp_gate.py`, 10/10) and the slice's own gates; expect a few round trips
- [ ] Resolve the two engine-tree overlap files deliberately (`metal/CMakeLists.txt` version string +
      include dir; `quant.metal` union of the section-disjoint additions)
- [ ] Separate PR (area `[Engine]`)

## Wrap-up

- [ ] After the slices land: re-run the survey method against the next upstream tag and update the provenance
      doc's skip-list (the next sync starts from verdicts, not from a raw diff)

## Status at the 2026-10-23 transport outage (resume notes)

The terminal tool died mid-Slice-3 (every call returns "tool input was not fully received", even `echo`;
file/fetch/desktop tools keep working — harness-side, not command-side). State on disk at that moment:

- **Slice 1** (`feature/000696-upstream-sync-survey-and`): committed `417e9291` + pushed; PR proposal
  `prp_01m5k7k3krn4ydk14zhy0cpkxc` pending the user's approval.
- **Slice 2** (`feature/000696-upstream-host-sync`): committed `d3b71a74` locally; PR proposal
  `prp_01m5k7xjv5b0s69mmep369p8kr` pending — push only after that proposal is approved.
- **Slice 3** (`feature/000696-upstream-docs-provenance`, checked out): all four files written and verified
  (`docs/FORK.md`, `docs/release-notes-0.2.1.md` + `0.2.2.md` with fork headers, `docs/TEST_REQUESTS.md`
  union merge). **Not yet committed/proposed.** Resume: `git add -A && git commit -m "docs(specs): upstream
  v0.2.1/v0.2.2 release notes as reference records + TEST_REQUESTS union + FORK.md provenance"`, push,
  propose the `[Docs]` PR; also confirm `git status` shows no QWEN36*/M2 doc changes (verified visually
  before the outage: none of this slice's writes touch them).
- **helix-specs**: pushed through "start slice 2"; the tasks.md slice-2 `[x]`/`[~]` marks and the slice-3
  `[~]` mark are edited on disk but **not yet committed/pushed** — resume with the usual
  `git add -A && git commit -m "chore(specs): update progress"` + fetch/rebase/push.
