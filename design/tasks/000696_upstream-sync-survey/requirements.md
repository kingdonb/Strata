# Requirements: Upstream Sync — Survey and Incorporate v0.2.1–v0.2.2 (Host/UI First)

Tracking/incorporation ticket for the kingdonb/Strata fork (0.2.0-based, divergent Apple-Silicon
Metal/Qwen3.6 line on top). Upstream Niko1221/Strata shipped v0.2.1, v0.2.1.1–v0.2.1.4 and v0.2.2 since our
sync point. Verified in the sandbox (2026-10-23, tags fetched from upstream):

- Fork `main` = `3f9900c`; merge-base with upstream = `3d1fb480` ("Release notes 0.2.0"); upstream `v0.2.2` =
  `011c9e60` (= `upstream/main` HEAD).
- Delta `3d1fb480..v0.2.2`: **404 commits, 590 changed files, +52,967 / −2,271 lines.**
- Fork divergence since merge-base: 27 files, concentrated in `metal/` (14), our docs (7), measurement tools
  (4), plus `include/strata/artifact/gguf_reader.hpp`, `.gitignore`, one bench result.
- Overlap between the delta and our divergence: exactly **3 files** — `metal/CMakeLists.txt`,
  `metal/kernels/quant.metal` (both section-disjoint; see design.md), `docs/TEST_REQUESTS.md`.
- Everything under `apps/host/`, `serve/`, `strata_control/`, `strata_cli/`, `packaging/`, `src/`, `sycl/`,
  `include/`, `bench/`, `docs/` is upstream-only since the merge-base → git-level conflict-free.

This is **not** a blind rebase: Phase 1 surveys the delta and assigns per-area verdicts (**port / adapt /
skip-with-reason** — delivered in design.md); Phase 2 incorporates what applies in small, one-PR slices,
host/UI first.

## User stories

1. **Fork maintainer:** I can read a per-area survey of the 404-commit delta with an explicit verdict per area
   and a reason for every skip, so incorporation is deliberate and the skips stay recorded for the next sync.
2. **Fork user on Apple Silicon:** I get the host/Terminal improvements that apply to my platform (task board,
   one models folder, keyless sharing, plain errors, own-GGUF acceptance) without the engine's behavior
   changing by even a byte, and without the app offering me upstream engine packages that would clobber the
   fork's Metal engine.
3. **Future agent (next sync):** I find a provenance record (synced-through commit, merge-base, skip-list with
   reasons) and a survey method that repeats cheaply, so the next upstream sync does not rediscover everything.
4. **The working agreement:** any slice that touches `metal/` or headers shared with the kernels is
   INTERACTIVE — development and sandbox verification here; Metal compiles and runtime gates run on the
   owner's M2, stopping at the compile wall (working agreement 2026-10-20 rev. 2). The first three slices do
   not touch those paths; the engine-adjacent slice is deferred behind an owner decision.

## Acceptance criteria

1. **Survey delivered** (this spec): design.md carries the per-area verdict table for all 9 area groups of the
   delta, each verdict port / adapt / skip-with-reason, with the verified counts.
2. **One PR per slice**, scoped exactly as design.md §Slices; each PR body records the upstream range
   (`3d1fb480..011c9e60`), the path scope, and the skip-list applied inside that scope.
3. **Terminal/Control + serve slice:** `python -m pytest tests/terminal` is green in the sandbox after the sync.
4. **Host app slice:** `npm ci && npm test` is green in `apps/host` in the sandbox after the sync (host tests
   are designed to run offline; `node_modules` must be installed first).
5. **Engine untouched by the first three slices:** their diffs contain no `metal/`, `src/`, `sycl/`, `include/`
   paths — the engine binary the fork builds stays byte-identical. Anything discovered to need an engine-side
   change (e.g. an own-GGUF gap on the Metal engine) is filed as a follow-up interactive ticket, not fixed ad
   hoc inside a host PR.
6. **No blind version bumps:** `apps/host/package.json` stays `0.2.0-beta`, the engine stays
   `0.1.45.3-metal`, the README version line stays — until the versioning scheme (Open Question 1) is decided
   by the owner. Upstream's version-bump commits are not carried.
7. **Skip-list enforced** (design.md §Survey is normative): update-feed behavior stays at the 0.2.0 state;
   Gyro and RX-6000 model/package entries do not appear; `packaging/`, `docker/`, `.github/`, `bench/`,
   `setup.py` engine-package machinery stay untouched.
8. **Provenance recorded:** a fork doc states synced-through upstream commit, merge-base, the skip-list with
   one-line reasons, and notes for the next sync.
9. **Docs slice:** upstream `release-notes-0.2.1.md` / `0.2.2.md` land as clearly-marked upstream reference
   records; `docs/TEST_REQUESTS.md` merges both sides' additions (the one real doc overlap); the fork's own
   `QWEN36*.md` / M2 docs are untouched.
10. **No benchmark content:** no `bench/results/**` deltas are incorporated, no speed claims are added to any
    slice, no measurement scope is created. Upstream's bench material is reference reading only; Benchmark Day
    stays gated. Upstream's Gyro-vs-Q2_0 slowdown figures are recorded (if at all) as upstream's own claims on
    their hardware, never as ours.

## Explicitly out of scope

- Benchmarks and any published measurement (per ticket; upstream `bench/**` is reference only).
- Engine behavior changes in the first three slices — including "harmless" ones. The Metal/Qwen3.6 line stays
  byte-identical by default.
- Taking upstream's CUDA/HIP/SYCL engine code (`src/`, `sycl/`) — the fork does not build those backends.
- Creating fork release/installer infrastructure (packaging, Docker, workflows) — none exists today; building
  one is a separate decision.

## Open Questions

1. **Fork versioning scheme (the owner flagged this as a deliberate decision).** Proposal: the fork keeps its
   own version line (`0.2.0-beta` app / `0.1.45.3-metal` engine) and records upstream provenance in docs
   instead of adopting upstream's `0.2.2` / `0.1.46` / `0.1.47` bumps. Confirm, or name the scheme you want
   (e.g. `0.2.0-fork.1` after the first host slice).
2. **The fork's update story.** The host's update check has pointed at `api.github.com/repos/Niko1221/Strata`
   since the merge-base (inherited); upstream's update-feed rework would keep the same target. Options: (a)
   keep the inherited behavior untouched (this spec's default), (b) disable the upstream-feed check in the
   fork's host, (c) build a fork feed later. (a) preserves today's behavior exactly; (b) protects fork users
   from "updating" onto an upstream engine but is a fork-specific behavior change.
3. **GPU-roles UI on the fork.** Upstream's Main/Helper/Off per card is meaningful only for multi-GPU
   CUDA/HIP/SYCL machines; on the fork's single-card Mac it is a no-op. Default proposal: take it as a no-op to
   avoid carving files out of the host slice — unless you prefer it skipped.
4. **Metal Gyro support (upstream's trellis kernels on Mac).** The only engine-behavior-adjacent piece of the
   delta. It would let the fork's Mac engine load Gyro-S/M files. Wanted at all, and if so, as the follow-up
   interactive slice after the host/UI slices? This spec defers it by default.
5. **Own-GGUF on the Metal engine.** The host/Terminal side of "your own GGUF files load again" ports cleanly,
   but it must not advertise what the Metal engine refuses. If the port-time check (design.md §Engine-coupling)
   finds a gap, the fix is a follow-up interactive ticket — acceptable?
