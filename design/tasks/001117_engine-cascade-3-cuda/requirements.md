# Requirements: Cascade-3 CUDA KV Tier Growth OOM — Expert-Pool Release and Clear Failure

## Background

Seen in the field (2026-12-23, RTX 5060 Ti 16 GB, engine 0.1.90.1,
`strata-cascade3 --serve --backend cuda --ctx 131072 --slots 1`, default Q4G32 pack, no other flags):

- A 44,303-token prompt prefilled normally to `pp: 32768/44303` (91.9 s), then
  `native ERR gpu prefill_chunk: out of memory`. A retry 3 s later failed at once with the
  same error. Four full attempts by the client all died at exactly 32,768 tokens.
- The card showed 15,546 of 16,311 MiB used by the engine. The engine process stayed up;
  shorter prompts (19.7K) had worked before.

Root cause (code reading, confirmed against `engine/src/cascade3/`): with `--ctx 131072` the
elastic KV ladder is on (auto from `kElasticAutoCtx = 65536`, `c3_main.cpp` L231). The ladder
starts at a 16K tier and doubles (`plan/c3_memory_plan.hpp`, `KV_TIER_START = 16384`). The
expert pool is sized at startup against the 16K rung only (`compute_resident_slots`,
`c3_main.cpp` L4114 — "elastic plans the 16K rung and lets the ladder buy more later"). When a
run must grow (`ensure_kv_capacity_`, `gpu/c3_gpu_engine.cu` L2842), step 1 allocates the NEW
tier's KV buffers **while the old KV buffers and the whole expert pool are still live** — on a
full card only the plan's reserve/scratch slack (~657 MiB) is free, and the 32K→64K step asks
for 384 MiB more than the steady state holds. Nothing gives VRAM back from the expert pool
before the attempt, so the allocation fails and the request errors as
`gpu prefill_chunk: out of memory` (the raw `cudaGetErrorString`).

The failure is deterministic, not transient: the gate returns before any state change, so a
retry meets the identical free-bytes/ask. The 3-second retry is explained by the host-RAM
snapshot cache: the failed request's 32,768-token prefix was stashed, the retry restored it
D2D in seconds (skipping the 90 s re-prefill), landed at exactly 32,768, and the next chunk
re-triggered the same failed growth. To be verified in the reproduction, not assumed.

## User stories

1. As a serve operator on a 16 GB card, I send a prompt longer than 32,768 tokens with
   `--ctx 131072` and it completes: the KV ladder grows by releasing expert-pool slots (the
   pinned store keeps every expert's bytes; hot experts re-stream on demand), so prefill never
   fails at a rung crossing on a card the plan fits.
2. As a serve operator, when a rung genuinely cannot fit (card full, other processes), the
   request fails with one clear line that names the token count reached and the flag to change,
   the engine keeps serving, the slot is reusable, and the next request works.
3. As an engine maintainer, I read at startup the largest prompt the plan can hold on this
   card when it is below `--ctx`, so the field failure mode is visible before the first long
   prompt arrives.
4. As an engine maintainer, the growth's release/retry arithmetic (which slots to release, how
   many bytes, does the step fit after release) is covered by a CPU ctest that runs without a
   GPU.

## Acceptance criteria (the ticket's Done-when, the contract)

- [ ] The 44,000-token prompt completes on the constrained sandbox setup; report prefill ms and
      decode tok/s before the growth step and after it (experts were evicted, so decode may be
      slower: say by how much).
- [ ] A second long request after a forced failure works.
- [ ] A CPU ctest covers the planning arithmetic (which slots to release, how many bytes).
- [ ] `--path-parity` output unchanged against `main` on `prose-02-short.ids`; ctest green;
      Docker CUDA builds sm_89 and sm_120.
- [ ] Not run list: RTX 5060 Ti, Metal.

Plus the task's four steps, which the checklist in `tasks.md` expands:

- [ ] Step 1 — reproduce on the sandbox Ada with a measured VRAM constraint that matches a
      16 GB card's post-startup free memory; report the token count where it fails, the
      allocation that fails (name and bytes), the free bytes at the attempt, and the exact
      constraint recipe. Also report why the immediate 3 s retry failed.
- [ ] Step 2 — fix: when a KV tier step cannot be allocated, release expert-pool slots until it
      fits, then retry the step once (the release mechanism's shape is decided in `design.md`).
- [ ] Step 3 — if the step still cannot fit: a clear one-line error naming the token count
      reached and the flag to change; the slot left reusable; the next request works.
- [ ] Step 4 — at startup, print the largest prompt the plan can hold on this card, if it is
      below `--ctx`.
- [ ] **Order of work (owner directive):** the reproduction is a hard gate — the failing
      allocation (name, bytes, token count) is posted to the task thread in a short turn as
      soon as it is captured, BEFORE any fix work begins.
- [ ] **Upstream shape (owner directive):** the NemoChonk elastic-KV commits named in the
      ticket are read before the fix is written, and the PR body states which of their choices
      were copied and which did not fit (the mapping lives in `design.md`).
- [ ] Under 600 changed lines. If step 2 needs more, stop after steps 1, 3 and 4 and say so in
      the task.

## Release context

This fix must ship in the fork's next release, which will be cut from upstream v0.2.40. The
upstream sync ticket (`spt_01mahp7pbdpb2k6ct4hfzsknf6`) has started and does not touch
`engine/src/cascade3`, so this ticket lands independently with no expected file conflicts —
but `main` moves with the sync, so rebase onto the latest `main` right before opening the PR
and name the commit.

## Scope and non-goals

- Repository: `kingdonb/Strata` fork only; PR title starts with `[Engine]`; cleanroom
  (`python3 tools/check_no_ggml.py --sources` must report 0 problems).
- No edits under `engine/src/cascade3/metal/` (the sandbox cannot build Metal).
- No CUDA VMM port of NemoChonk's granule borrowing; Cascade-3 keeps its cudaMalloc pool and
  tier ladder. The fix is a fallback inside the existing growth pipeline.
- No change to the startup pool sizing (the pool keeps being sized against the 16K rung; the
  ladder keeps buying more at rung time) and no change to the happy-path growth order.
- No new CLI flags.

## Open Questions

1. **Release-all vs literal coldest-first partial release.** The task says "release
   expert-pool slots (coldest first) until it fits". In Cascade-3 the pool is one flat
   cudaMalloc block, so releasing only the coldest k slots requires a compaction copy of every
   surviving expert (~13.6 GiB ≈ tens of seconds on a 16 GB pool), and the growth pipeline
   evicts **every** resident at step 3 on every successful growth anyway — a partial release
   buys nothing. The design therefore releases the whole pool (LRU relabel to empty, exactly
   what step 3 does) on the OOM path. Please confirm this reading, or ask for true partial
   compaction (adds a copy and roughly doubles the diff).
2. **The startup bound's semantics.** "The largest prompt the plan can hold" is implemented as
   the largest ladder tier whose *steady state* fits the measured budget (KV at that tier +
   trunk + states + scratch + reserve ≤ free bytes measured where the pool is sized). The
   growth transient always fits whenever the steady state fits, because the released pool's
   bytes cover the difference — so one bound suffices. Confirm, or ask for the transient bound
   printed as well.
3. **Repro fidelity risk.** The static arithmetic says the field card's ~657 MiB slack should
   have covered the 384 MiB ask, yet the field failed — something the plan's constants do not
   model was live (candidates: cuBLASLt runtime workspaces, CUDA graph capture, the prefill
   cpu-miss gather stage, driver context overhead, VA fragmentation after the first growth's
   free/realloc dance). The sandbox Ada (20 GB) reproduces the field's *shape* by holding VRAM
   in a second process; if the failure does not reproduce at the field's exact slack, the
   repro widens the constraint until the step-1 alloc fails, reports the measured free bytes at
   the failed alloc (the new error line carries them), and the field evidence stands on its
   own. Acceptable, or should the repro stop and report instead?
