# Design: Cascade-3 CUDA KV Tier Growth OOM — Expert-Pool Release and Clear Failure

## What exists today (code findings)

- **The ladder.** `plan/c3_memory_plan.hpp`: `KV_TIER_START = 16384`, `kv_initial_tier()`,
  `kv_next_tier()` (double, clamp to ceiling). `kElasticAutoCtx = 65536` (`c3_main.cpp` L231):
  `--ctx 131072` turns elastic on. Serving chunk `kC3ServePrefillChunk = 512` (`c3_main.cpp`
  L2366): prefill crosses 16,384 and 32,768 mid-prompt; each crossing fires a growth.
- **The pool sizing.** `compute_resident_slots` (`c3_main.cpp` L4114) measures free VRAM with
  `cudaMemGetInfo` **after the trunk is up**, then sizes the pool against the FIRST tier only:
  `kv_bytes_ = c3_kv_bytes_per_token(kv_dtype) * 16384 * slots` (96 MiB at BF16, 1 slot).
  Pool = free − (kv_16K + states + `kGpuScratchBytes` 240 MiB + `kGpuVramReserveBytes` 512 MiB),
  capped by 2,944 experts and `--vram-experts-mb`. Because the pool eats everything up to the
  accounting, post-startup free slack is card-size-independent where the pool is room-limited:
  ≈ 657 MiB (the 512 MiB reserve + ~145 MiB scratch slack minus actual scratch allocs). On the
  20 GB sandbox Ada the 2,944-expert cap binds first, leaving ~1 GiB extra slack — the reason a
  naive sandbox run does not reproduce the 16 GB field card.
- **The growth.** `ensure_kv_capacity_` (`gpu/c3_gpu_engine.cu` L2842–2970) runs at every
  KV-writing entry point (decode_step, prefill_chunk, restore_slot_kv_prefix):
  1. allocate the NEW tier's buffers **while the old KV and the whole pool are live** — the
     only step that can fail; on failure nothing is torn down, the request errors;
  2. copy every slot's written prefix plane-by-plane D2D, sync;
  3. relabel every pool resident (the pinned store keeps every expert's bytes), free the old
     pool and the old KV;
  4. realloc the pool at "the freed VRAM affords" = old pool − tier delta, with a
     decrement-by-one-slot retry loop; `lru_.reset` — the pool comes back **cold** on every
     growth;
  5. swap pointers, `invalidate_graphs_()`, log the rung.
- **The error.** `prefill_chunk_` (`c3_main.cpp` L4595) wraps the bridge rc as
  `"gpu prefill_chunk: " + cudaGetErrorString(rc)` — the field's line. No token count, no
  bytes, no flag. The 3 s retry: `stash_host_snaps_` saved the 32,768-token prefix during the
  failed request; the retry's prefix-cache hit restored it D2D in seconds and re-hit the same
  wall at the next chunk.
- **Relevant constant rates** (BF16 KV, 1 slot): 6,144 B/token; 16K = 96 MiB, 32K = 192 MiB,
  64K = 384 MiB. One Q4G32 routed expert ≈ 5.6 MiB.

## The arithmetic at the failing step (to be confirmed by measurement)

At the 32K→64K crossing, step 1 asks for 384 MiB while live = trunk (1.15 GiB) + pool
(~14 GiB) + old KV (192 MiB) + states/scratch. Free ≈ the 657 MiB slack. The plan's constants
say it fits — the field says it did not. Suspects the plan does not model: cuBLASLt runtime
workspaces growing during prefill GEMMs, CUDA graph capture memory, the prefill cpu-miss
gather stage (`d_moe_xg_cpu_`, allocated after the pool sizing), VA fragmentation from the
first growth's free/realloc dance, driver context overhead. **The fix does not depend on
settling this**: whatever is live, releasing the pool makes ~14 GiB available. The
reproduction instrument reports the measured free bytes at the failed alloc, and the new
error line carries them — the measurement ships with the fix.

## Upstream precedents (read, v0.2.39 — not yet in the fork)

- `92c0ac50f` "preserve VRAM reserve on elastic KV growth" (NemoChonk `nc_engine.cu`): during
  runtime growth, check free VRAM inside the allocation callback and **borrow from the expert
  pool before draining free VRAM to zero**, so the reserve stays intact for cuBLAS/runtime.
  Lesson: the expert pool is the shock absorber; grow KV out of the pool, not out of the
  reserve.
- `22d2c44fc` "per-region elastic KV growth, pool shrink sync" (ncx `ncx_kvarena.hpp`): per
  region `bytes_needed()` so the growth ask cannot be skipped when one region covers it and
  another does not. Lesson: compute the exact needed bytes, don't infer from the tier alone.
- `3d8ea1927` "non-fatal elastic KV OOM" (`program/generate.cpp`): a decode-time elastic
  expansion OOM ends only the failing slot cleanly ("ending slot N cleanly so the engine keeps
  serving"), shrinks that slot's KV back, and serving continues; plus reserve elastic-growth
  headroom in the expert-cache auto sizing. Lesson: the process must survive; the failure
  surface is the request, with a clear line.

The fork's own NemoChonk (`engine/src/nemochonk/nc_elastic.hpp`) implements the same class with
CUDA VMM 2 MiB granules (`borrow_expert_chunk` unmaps tail expert chunks, remaps to KV).
Cascade-3 has no VMM; its analog of "borrow from the pool" is releasing pool slots before
failing the growth.

### Copied from upstream vs did not fit (this table goes into the PR body)

| Upstream choice (commit) | Copied into this fix? |
|---|---|
| The expert pool is the shock absorber: grow KV out of the pool, not out of the reserve; check free VRAM and borrow from the pool BEFORE draining free VRAM to zero (`92c0ac50f`) | **Copied in spirit, inverted in mechanism.** Cascade-3 has no VMM and cannot borrow a granule: the pool is one flat cudaMalloc block, so the analog is releasing the pool (relabel to empty) when the growth alloc fails, then retrying. The reserve stays untouched for cuBLAS/runtime, same as upstream's intent. |
| Measured free bytes at the growth attempt, not inferred from the tier (`92c0ac50f`'s in-callback `cudaMemGetInfo`) | **Copied.** The fallback measures free bytes at the failed alloc and the error/log lines carry them. |
| Runtime growth OOM must be non-fatal to the process; only the failing request ends, serving continues (`3d8ea1927`) | **Copied.** The request errors with the clear line; the engine keeps serving at the old tier; the slot is left reusable. Cascade-3's single-request-per-slot serve already gives the per-request shape upstream had to build for batch slots. |
| Drop the failing slot's KV back to the init tier on OOM (`3d8ea1927`'s `shrink_slot_kv`) | **Not copied — does not fit.** Upstream drops the slot so the next request can start over inside the same batch loop. Cascade-3's failed request already leaves the slot untouched and reusable (the gate returns before any state change); shrinking would destroy a prefix the snap cache can replay. |
| Reserve elastic-growth headroom in the expert-cache auto sizing (`3d8ea1927`'s `late_mib += batch * 128`) | **Not copied — sizing alone is not the fix.** Cascade-3 already reserves 512 MiB + 240 MiB scratch at pool sizing, and the field card failed anyway with ~657 MiB slack — something unaccounted was live. The fix must not lean on slack arithmetic; it releases the pool when the ask fails. The startup largest-holdable print (step 4) covers the visibility upstream's headroom bought. |
| Per-region `bytes_needed()` so one covered region cannot mask another's growth (`22d2c44fc`) | **Not copied — no regions.** Cascade-3's KV is one tier of planes, not per-region arenas; `plan_kv_growth` computes the whole step's bytes exactly, which is the same discipline at Cascade-3's shape. |
| VMM 2 MiB granule borrow/return (fork's NemoChonk `nc_elastic.hpp`) | **Not copied — wrong allocator model.** Porting VMM to Cascade-3 is a new subsystem, not a fix shape; the flat-pool release lands the same user-visible outcome. |

## Chosen design

### 1. The fallback branch inside `ensure_kv_capacity_` (the fix, step 2)

Happy path unchanged: step 1 first tries the new-tier alloc exactly as today (pool live). On
`cudaErrorMemoryAllocation` **only**:

1. Release the pool exactly as step 3 does: `lru_.reset(0, total_experts_)` (relabel — the
   pinned store keeps every expert's bytes), `free_dev_(&d_expert_pool_, old_pool_bytes)`,
   `resident_slots_ = 0`. Log one line: the deficit, the free bytes measured at the attempt
   (`cudaMemGetInfo`), the slots released and their bytes.
2. Retry the alloc **once**. On success, continue the existing pipeline; step 3's pool free
   becomes a no-op (track a local `pool_freed_early`); step 4 reallocs the pool at the freed
   VRAM's afford unchanged (the pool comes back cold, exactly like every successful growth
   today), swap, rung log gains the release note.
3. On a second failure: unwind any partial new buffers, **rebuild the pool at its old byte
   size** (the same decrement-by-one-slot retry loop step 4 uses, targeting the old size; if
   that yields 0 slots, log it — the accepted post-growth endgame when the card is truly
   full), reset the LRU, and return the OOM so the request fails with the new clear line. The
   slot's state (kv_pos, tier, buffers) is untouched — reusable.

No new pointer-lifetime class: today's step 3/4 already frees and reallocates the pool at a
new address mid-growth, and graphs are invalidated for exactly that; the fallback only moves
the free earlier on one path.

**Why release-all and not literal coldest-first partial release** (see requirements Open
Question 1): the pool is one flat cudaMalloc block — releasing k coldest slots requires a
compaction copy of every survivor (≈ 13.6 GiB ≈ tens of seconds on a 16 GB pool), while
re-streaming the hot set from the pinned store on demand costs ~50–100 ms per 512-token chunk
(≈ 184 experts ≈ 1 GiB per chunk at the measured H2D rates). And step 3 evicts every resident
on every successful growth anyway, so preserving hot experts through the OOM moment buys
nothing. Release-all is smaller, faster, and lands the same end state the growth already
produces. The LRU's coldest-first ordering still shows up in the log: the release line reports
how many slots the deficit *needed* vs how many were released.

### 2. Consume the sticky CUDA last-error on the failure path (found in the reproduction)

The reproduction added a requirement the design did not have: after the failed
cudaMalloc, `cudaErrorMemoryAllocation` stays as the CUDA **last error** until something
reads it — the very next request's first `cudaGetLastError`-style check returns the stale
error and fails instantly (run B: the 3 s retry errored in under 1 s with no new gate line
and no PP lines — it never re-attempted the growth). Without consuming it, the
"slot reusable / next request works" contract breaks exactly as the field saw. The fix:
on every failure exit of `ensure_kv_capacity_`'s growth attempt (both the first alloc and
the post-release retry), call `cudaGetLastError()` once to consume the stale error before
returning the real rc.

### 3. The planning arithmetic in the CPU-testable plan header

New pure helpers in `plan/c3_memory_plan.hpp` (std-only, no GPU), used by the .cu fallback and
the startup print, pinned by `plan/c3_memory_plan_test.cpp`:

- `kv_tier_bytes(rate, slots, tier)` — the active dtype's bytes for a tier (BF16 formula and
  the q8/fp8 `c3_kvq_*_bytes` rates share one entry point).
- `plan_kv_growth(free_bytes, expert_bytes, resident_slots, old_tier, ceiling, rate, slots)` →
  `{to_tier, new_kv_bytes, deficit_bytes, slots_to_release, fits_after_release}`:
  `deficit = max(0, new_kv_bytes − free_bytes)`; `slots_to_release = ceil(deficit /
  expert_bytes)` clamped to `resident_slots`; `fits_after_release = free_bytes +
  resident_slots × expert_bytes ≥ new_kv_bytes`. The implementation releases ALL residents
  when `slots_to_release > 0`; the helper's number is what the log reports as "needed".
- `largest_holdable_tokens(free_bytes, states_bytes, scratch_bytes, reserve_bytes, rate,
  slots, ceiling)` — walk the ladder from `kv_initial_tier`; the largest tier T ≤ ceiling with
  `rate × T × slots ≤ free_bytes − states − scratch − reserve` (the steady-state bound; the
  growth transient is strictly looser because the released pool covers it — see requirements
  Open Question 2).

Tests pin: the 16 GB field scenario (free 14,900 MiB after trunk, BF16, 1 slot — deficit 0 at
16K→32K, the 32K→64K numbers, largest holdable = 131,072), a constrained scenario where
`fits_after_release` is false, and the quantized-dtype rates.

### 4. The clear error line (step 3)

The engine gains a `growth_note_` string (set on the growth's failure/release paths) exposed
through a new bridge getter `c3_gpu_bridge_last_note()`; `prefill_chunk_` composes
`"gpu prefill_chunk: " + cudaGetErrorString(rc) + " (" + note + ")"` when a note is present.
Note shape (one line, measured numbers):

```
KV tier 32768->65536 needs 384 MiB free, card has 41 MiB; released 2500 pool slots
(13.88 GiB) and retried, still short; prompt reached 32768 tokens; lower --ctx (131072)
or free VRAM and retry
```

Same treatment for `restore_slot_kv_prefix`'s growth failure (the note is engine-level, so it
flows out of both callers). The slot stays reusable (no state change on the failure path);
the next request resets the slot and works — verified in the constrained repro.

### 5. The startup print (step 4)

In the cuda serve startup, right after `compute_resident_slots` (which already holds the
measured `free_b`), compute `largest_holdable_tokens(...)` with the same accounting constants
and log, only when it is below `--ctx`:

```
[c3] gpu: this plan holds prompts to 65536 tokens (--ctx 131072; the KV ladder stops at
64K: past it the pool would go to 0 and requests fail)
```

No line when the plan holds the whole `--ctx`.

## Reproduction protocol (step 1, on the sandbox Ada)

All under `.scratch/`, every GPU command `timeout`-wrapped, `nvidia-smi` checked first (shared
GPU; if another process holds memory, wait 5 min and re-check, up to 6 times; never kill what
you did not start). Record everything in `.scratch/evidence-001117.md` as it lands.

1. Build the baseline binary from the rebase point's `main` in Docker
   (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DCMAKE_CUDA_ARCHITECTURES=89`, `-Wall -Wextra`),
   copy binary + `lib{cudart,cublas,cublasLt}.so.13*` + `libstdc++.so.6*` into
   `.scratch/cudalibs/` (no `docker run --gpus` under rootless Docker; run on the host via
   `LD_LIBRARY_PATH`). Also build a ~20-line `vram_hog` CUDA binary the same way: takes MB,
   `cudaMalloc`s and sleeps.
2. Get the pack if absent: HF `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`,
   `cascade3-q4g32-bf16trunk.c3q`, 20,948,321,024 bytes, sha256
   `7078e81d…d6b09` (prior tasks' recipe).
3. Tile the prompt: `prose-02.ids` (~300 ids) tiled ceil(44000/len) times, truncated to
   ≥ 44,000 ids, written to `.scratch/prose-02-44k.ids` (one-off repro input, not committed;
   the same tiling `prose-02-4608.ids` documents).
4. **Why not `--vram-experts-mb`:** it only shrinks the pool, which *raises* post-startup free
   VRAM (on the Ada: pool 8 GiB → ~10 GiB free) — the wrong direction. The mechanism that
   matches the field card is a second process holding VRAM: any holder > ~1.3 GiB pushes the
   Ada's pool below the 2,944 cap so it becomes room-limited like the field card
   (post-startup slack ≈ 657 MiB regardless of holder size past that point). Start the holder
   at 2 GiB, verify the engine's PLAN line and `nvidia-smi`, then measure.
5. Run `strata-cascade3 --serve --pack <pack> --backend cuda --ctx 131072 --slots 1` with the
   holder up, send the 44,000-token prompt (one GEN line, greedy, a few tokens), capture:
   the rung log lines, `pp:` progress, the failing token count, the failing allocation (name +
   bytes — the baseline binary logs `cudaMemGetInfo` free bytes at each growth attempt via the
   same instrumentation the fix keeps), `nvidia-smi` at the failure, the immediate-retry
   behaviour (expect the snap-cache restore story: the retry reaches 32,768 in seconds —
   confirm from the error line's token count and timestamps), and a post-failure short request
   (slot reusable).
6. If it does not fail at the field's slack, raise the holder in 1 GiB steps until post-startup
   free < ~400 MiB, and report the exact holder size and free bytes. If even that will not
   fail, report the measurements and say so (requirements Open Question 3).
7. Sanity: a 19.7K-token prompt must pass (it did in the field) — it crosses only 16K→32K.

## Validation recipe (per project guidelines section 6)

Release context: the fix ships in the fork's next release, cut from upstream v0.2.40; the
upstream sync ticket does not touch `engine/src/cascade3`, so no conflicts are expected —
rebase onto the latest `main` right before the PR anyway (the sync may have landed by then).

- Standalone CPU build + ctest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3
  -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir
  .scratch/build-c3 --output-on-failure` (expect the suite green, `c3_memory_plan_test` with
  the new cases). Skip `tools/check --only py-tests` and full `tools/check`.
- Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems.
- Docker CUDA compile: sm_89 and sm_120, `-Wall -Wextra`, no new warnings.
- `--path-parity` with `--parity-tokens-file tools/cascade3_prompts/prose-02-short.ids`
  against the baseline `main` binary (built in step 1 of the repro): output must be unchanged.
- The one-shot GPU run: the constrained 44,000-token prompt completes; record prefill ms and
  decode tok/s before the 32K→64K rung and after it (perf stats across the rung; the pool is
  cold after the growth — the decode slowdown is the expected shape, report the number); then
  a forced failure if reachable (holder sized so the *next* rung still can't fit) → clear
  error line → slot reusable → second long request works.
- Rebase onto `main` before the PR; say which commit. Fork check steps run before pushing.
- PR body: what was run / what was not, exact commands, machine, counts (`ctest 15/15` style);
  "Not run": RTX 5060 Ti, Metal, the real 30B pack beyond the one smoke run.

## Files touched (line budget ≈ 250–300, under the 600 cap)

| File | Change |
|---|---|
| `plan/c3_memory_plan.hpp` | `kv_tier_bytes`, `plan_kv_growth`, `largest_holdable_tokens` (pure, std-only) |
| `plan/c3_memory_plan_test.cpp` | the growth-arithmetic cases |
| `gpu/c3_gpu_engine.{hpp,cu}` | the OOM fallback branch in `ensure_kv_capacity_`, `growth_note_` + setter, release/rebuild logs |
| `c3_gpu_bridge.{hpp,cu}` | `c3_gpu_bridge_last_note()` |
| `c3_main.cpp` | `prefill_chunk_` error composition; the startup largest-prompt line (after `compute_resident_slots`) |
| `docs/CASCADE3.md` | the growth/OOM behaviour, the new log lines, the flag advice |

If the fix grows past 600 lines: stop after steps 1, 3 and 4 (repro + clear error + startup
print, all green), push, and say in the task that the pool-release fallback needs its own
ticket.

## Implementation notes (found while building it)

- The fallback's trigger is exactly `alloc_rc == cudaErrorMemoryAllocation` from step 1's
  alloc (with `pool_before > 0`); `plan_kv_growth`'s numbers appear only in the release log
  line and the OOM note, never in a condition. Measured on the runs: the release/retry
  succeeded at ask 768 (pool 10.41 GiB), 1,536 (pool 10.09 and 5.25 GiB), and failed
  honestly at 1,536 with pool 0.37 GiB (C6B) — the trigger-on-the-alloc rule held in every
  case.
- The sticky last-error must be consumed **after the retry too**, not only on the failure
  exits: a successful cudaMalloc does NOT clear the last error, so a growth that failed once
  then succeeded would otherwise poison the request's next error check. One
  `cudaGetLastError()` right after the retry, plus one on every failure exit (including the
  pool-rebuild road), covers it — proven by C6B's short request DONE right after the failed
  one.
- The growth also fires from **decode** (a request whose prompt ends exactly on a rung: the
  first generated token crosses). C2 exercised it; the fallback behaves identically.
- The host snap cache is **per-slot**: at `--slots 2` consecutive requests alternate slots,
  so a same-prompt resend MISSES (lcp=0, run B) while at 1 slot it hits (RESUME, run A).
  The restore-road test (C2C) therefore runs at 1 slot, prefill-only first so the tier is
  still 32,768 when the restored request's decode crosses.
- CUDA graph recapture after each growth eats ~94 MiB (measured: free 490 → 396 across two
  rungs) — the biggest named slice of the "unplanned consumer" bucket.
- The C6 holder arithmetic, measured: free_at_measure = 20,475 − holder − ~6.5 GiB (the
  BF16 trunk + embed/lm_head the plan line understates at 4.5 bpw); pool = (free_at −
  accounting 1,050 MiB)/5.6 MiB. The post-release failure condition is free + pool < ask:
  holder 12,000 MiB (pool 143→71 slots) is where the 1,536 MiB ask stops fitting; holder
  7,000 MiB still covers every rung.
- The C-matrix results live in `.scratch/evidence-001117.md` (this sandbox's scratch, not
  committed); the PR body carries the numbers that matter.

## Learnings for the next agent (codebase notes)

- Cascade-3's growth pipeline already cold-starts the expert pool on EVERY successful rung
  (step 3 relabel + `lru_.reset`); any "keep the hot experts" ambition inside a growth needs a
  separate pool-compaction feature and is out of scope here.
- `resident_slots_` in the engine is the pool CAPACITY (slots), not the live-resident count —
  the LRU (`C3GpuExpertLru`) tracks residency; `old_pool_bytes = resident_slots_ *
  expert_bytes_` is the pool's allocation size.
- Post-startup free slack is ~657 MiB on any room-limited card (the 512 MiB reserve + scratch
  slack); the 2,944-expert cap leaves extra slack on ≥ 20 GB cards — that is why 20 GB hides
  this bug class and why `--vram-experts-mb` (a shrink-only knob) cannot reproduce it.
- The host snap cache (`stash_host_snaps_` / prefix-cache restore) is why a retry "fails in
  3 s": it replays a 32K prefix D2D in seconds and re-hits the same growth wall. Error lines
  that carry the token count reached make this visible.
- Upstream v0.2.39 elastic-KV commits are reachable via
  `git fetch https://github.com/Niko1221/Strata.git --tags main` (upstream is NOT a configured
  remote in this sandbox; the fork's `origin` is the Helix mirror). Read them; do not merge
  them into the fork here.
- The fork's NemoChonk already solves this class with CUDA VMM granules
  (`engine/src/nemochonk/nc_elastic.hpp`); Cascade-3 stays on cudaMalloc pools — the fix is a
  fallback branch, not a VMM port.
- Validation recipe shared by every recent Cascade-3 ticket: Docker devel image compile (no
  host nvcc), binary + libs into `.scratch/cudalibs/`, host-run with `LD_LIBRARY_PATH`,
  `timeout` on every GPU command, `nvidia-smi` occupancy check first, evidence appended to
  `.scratch/` as it lands (turns are short).
