# Implementation Tasks: Upstream Sync — Survey and Incorporate v0.2.1–v0.2.2 (Host/UI First)

Phase 1 (survey) is delivered with this spec — `design.md` §Survey carries the per-area verdicts and is
normative for the skip-lists below. Phase 2 works in slices, one PR each, host/UI first. Every slice branch is
built from `main` and applies `git diff 3d1fb480 v0.2.2 -- <paths> | git apply`; every PR body records the
upstream range, the path scope, and the skip-list applied. PR titles carry the area prefix per CONTRIBUTING.md.

## Slice 1 — Terminal / Control / serve sync (PR, area `[TUI]` or `[Other]`)

- [ ] Sync `serve/`, `strata_cli/`, `strata.py`, `tests/terminal/`, `data/gguf_fingerprints.json` (if tests
      reference it) and the selective `strata_control/` set (models_move, posix_owner, presets/user_args,
      gguf_preflight, doctor, longpath, readiness, mac_fit, winproc + their tests)
- [ ] Apply the skip-list inside `strata_control/`: `hipblaslt_tuning.py`, `calibration*`, `autotune`,
      `benchmarking`, `feed`, `components`, `engine_component` (bench-gated / feed machinery)
- [ ] Apply the skip-list inside `strata_cli/`: `update_cmd.py` feed rework (keep the 0.2.0 update behavior)
- [ ] Sync the `tools/` subset their ported code needs (minimal smoke, user_args, vision, gguf paths tests);
      skip the `tools/test_setup_*.py` installer suite
- [ ] Engine-coupling audit: confirm the ported serve changes do not depend on CUDA/HIP/SYCL-only engine
      flags on the Metal path (GPU roles pass-through stays inert on the single-card Mac; `--pool-cores`
      accepted by the CLI, ignored by our engine — verify the CLI tolerates the engine's absence)
- [ ] Validate: `python -m pytest tests/terminal` green in the sandbox
- [ ] Open the PR (upstream range + skip reasons in the body)

## Slice 2 — Host app sync (PR, area `[GUI]`)

- [ ] Sync `apps/host/**` (server, src, tests, scripts, `package.json` + lockfile with the katex dep) and the
      `apps/desktop` `desktoplog.rs` minor
- [ ] Carve-outs (keep at the 0.2.0 state): `server/updates.mjs`, `src/lib/update-cache.ts`,
      `src/lib/update-check.ts`, `server/update-messages.mjs`, `src/components/SettingsUpdates.tsx` — take no
      update-feed rework; no Gyro or RX-6000 catalog/model entries; no version bump
      (`package.json` stays `0.2.0-beta`)
- [ ] Engine-coupling audit results recorded in the PR: DONE-line fields for the tok/s footer; whether
      `ModelRun.tsx`/`run-profiles.ts` engine-version references gate anything our engine fails; the
      engine-pick page's memory-tier report (degrade gracefully if our engine does not report it)
- [ ] Own-GGUF check: the host/Terminal acceptance must not advertise file layouts the Metal engine refuses —
      if a gap is found, file the follow-up interactive ticket instead of fixing it here
- [ ] Validate: `npm ci && npm test` green in `apps/host` in the sandbox
- [ ] Confirm the slice diff touches no `metal/`, `src/`, `sycl/`, `include/` path (byte-identical engine, AC 5)
- [ ] Open the PR

## Slice 3 — Docs + provenance (PR, area `[Docs]`)

- [ ] Add `docs/release-notes-0.2.1.md` and `docs/release-notes-0.2.2.md` as clearly-marked upstream reference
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
