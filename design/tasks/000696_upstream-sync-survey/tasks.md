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
- [x] Engine-coupling audit results recorded in the PR: DONE-line fields for the tok/s footer; whether
      `ModelRun.tsx`/`run-profiles.ts` engine-version references gate anything our engine fails (they are
      runtime data, no hardcoded gates); the engine-pick page's memory-tier report (renders whatever the
      engine reports; with our engine it behaves like the 0.2.0 page)
- [x] Own-GGUF check: the host/Terminal acceptance must not advertise file layouts the Metal engine refuses —
      the ported surface was audited and no gap was found in it; the engine-side verification rides the next
      M2 session, and a gap there would file the follow-up interactive ticket per AC 5
- [x] Validate: `npm ci && npm test` green in `apps/host` in the sandbox — **975 tests: 878 pass, 96 skipped,
      1 failure** (`tests/timeskip-real.test.mjs` Stop/grandchild semantics — proven to fail at the
      merge-base baseline in this sandbox too, with the 0.2.0 module restored: environment, not the sync)
- [x] Confirm the slice diff touches no `metal/`, `src/`, `sycl/`, `include/` path (byte-identical engine, AC 5)
- [x] Open the PR — **PR #19** (branch pushed after proposal approval; the update-feed modules were ported
      instead of carved out — coupling forced it; recorded in the PR body)

## Slice 3 — Docs + provenance (PR, area `[Docs]`)

- [x] Add `docs/release-notes-0.2.1.md` and `docs/release-notes-0.2.2.md` as clearly-marked upstream reference
      records (upstream's own claims on their hardware — not ours)
- [x] Merge `docs/TEST_REQUESTS.md` (the one real doc overlap: keep both sides' additions)
- [x] Write the provenance doc (README section or `docs/FORK.md`): synced-through `011c9e60`, merge-base
      `3d1fb480`, the skip-list with one-line reasons, next-sync notes (the four-command survey method)
- [x] Confirm the fork's own `QWEN36*.md` / M2 docs are untouched
- [x] Open the PR — **PR #20** (proposal approved, branch pushed, PR opened)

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

## Sync-forward wrap-up slice (BLOCKED until PRs #18/#19/#20 merge — owner instruction, 2026-10-23)

Upstream shipped v0.2.3 + v0.2.3.1 (range `v0.2.2..v0.2.3.1` = `011c9e60..7ddc17a3`: 131 commits, 294 files,
+14,913/−661; note: upstream/main itself still sits at the v0.2.2 commit — the range target is the
v0.2.3.1 tag). Sequencing per the owner: the three v0.2.2-range PRs merge first; then ONE wrap-up slice from
merged main:

- [~] Survey done (read-only, 2026-10-23 — design.md §Survey 0.2.3): per-area verdicts recorded; nothing
      built
- [ ] Rebase/wrap-up branch from MERGED main (after #18/#19/#20); port the host/Terminal parts that apply:
      agent-chat context handling (f-023-agent: measured-token context pressure, summaries in pieces that
      fit, recovery from the context-window 400, oversized-message preflight, quote-aware read-only shell
      detection, visible compaction) and Terminal steadiness (f-023-tui1/tui2/fix3: second-launch
      reuse-or-ask with `--restart`, context change on the same port, status/logs find the launch, key kept,
      retune stops its own model, folder checks, Ctrl+C, `--model-path` wins, failed-start cleanup). Also
      the `--drafting` UI/config wiring — safe because the app gates DFlash2 until the engine serves it (ours
      does not), so the ported app shows Auto/MTP/Off
- [ ] Strix Halo / Arc packaging stays N/A (owner instruction); skip-list philosophy unchanged (engine trees,
      setup.py, docker/release machinery, bench stay out)
- [ ] Update `docs/FORK.md`'s ledger (v0.2.3.1 row) and record the two deferred engine-adjacent items in the
      PR body: (a) the Mac expert-cache-loan prompt fix upstream shipped ("a prompt of 4K+ no longer aborts
      the Metal engine"; metal diff in range is only stubs_023.cpp +15 / CMakeLists 2 / serve_probe test —
      the fix itself rides shared code), (b) the DFlash2 candidate card (below)
- [ ] DFlash2: surveyed-but-NOT-adopted — the candidate interactive card goes in the wrap-up PR body, not
      built (design.md §DFlash2 candidate card)
- [ ] Validate + PR (one PR; upstream range + skips in the body)

## DFlash2 candidate card (DRAFT for the wrap-up PR body — not built)

- What it is: incoai/Qwen3.8-Flash-Next-DFlash2 (Apache-2.0), a block drafter — 5 transformer layers, hidden
  2560, reading the TARGET's hidden-state taps (mean of the 4 hyper-connection streams after layers
  5, 15, 25, 35, 45); an 8-row block (anchor + 7 masks) proposes 7 drafts per forward; top-16 selector walks
  left to right; Q8_0 pack ~0.76 GB from a 1.2 GB safetensors; ~0.8 GB GPU buffers; ring holds committed rows
  only (a rejected draft leaves nothing to roll back).
- How upstream ships it: run-config `"drafting": auto|mtp|dflash2|off` → engine flags `--draft dflash2
  --draft-model <pack>`; `strata drafting fetch` does the pinned download (never at start); Auto = MTP on
  every measured card class (strix_halo faster on chat/code/json but slower on tool_call −6%; blackwell
  faster on code only; rdna4/ampere slower everywhere).
- What our Metal path would need (study): our fork's Metal engine is `0.1.45.3-metal` (upstream's Mac
  engine) + the q36 line. DFlash2 targets **Qwen3.8-Flash-Next** — on the fork's Mac that is the MAIN Metal
  engine, not the q36 line (the q36 engine drafts through the model's own MTP block: `mtp_draft`,
  `push_mtp_block_row`, draft KV `mtp_kc/mtp_vc`, chained seeds, draft-vocab subset head — a different
  mechanism; no DFlash2 drafter exists for Qwen3.6). A Metal port would need: (1) the tap — hidden states of
  5 layers out of the main engine's verify window (upstream: `Verifier::record_window`; Metal/SYCL keep a
  per-row dump path — no fused tap kernel); (2) the drafter forward in Metal — conv, norm+rope, K/V ring
  write, windowed non-causal attention, tiled Q8 GEMM (upstream rides the engine's multi-column MMVQ),
  top-16 selector + walk; (3) the per-context-row-count graph captures replaced by pre-encoded Metal dispatch
  lists; (4) ~0.8 GB of buffers + the head/bind wiring (`load/bind/bind_raw/reset/context/draft`).
- Gate set if ever adopted (interactive, per the working agreement): Mac build + ladder parity ×2 (10/10) +
  the drafter's own parity harness (`dflash2_parity.cpp` equivalent) + an acceptance measurement on the M2 —
  which is a behavior measurement, gated like all M2 sessions; Benchmark Day rules for anything published.

## Status at the 2026-10-23 transport outage (resume notes)

The main session's terminal tool died mid-Slice-3 (every call returns "tool input was not fully received",
even `echo`; file/fetch/desktop tools keep working — harness-side, session-specific: a spawned sub-agent's
terminal works). Resolution: a sub-agent ran the blocked git steps. All three slices are done and their PRs
are open: **PR #18** (Slice 1, Terminal/Control/serve), **PR #19** (Slice 2, host app), **PR #20** (Slice 3,
docs + provenance). No exec steps remain in this task; the remaining actions are the user's merges on GitHub.
If another push is ever needed while the main session's terminal is out, the sub-agent channel
(session `60cd328b-5024-4392-b26d-f3bf0625e062`) is the proven fallback.
