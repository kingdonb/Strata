# Requirements: Cascade-3 CUDA: End on a Fatal GPU Error, No Half State

When the GPU context is lost (illegal address, launch failure, hardware error), CUDA
answers every later call with the same error. The other fork engines print
`ERR fatal GPU error: <reason>` and end, and the server restarts them
(`_raise_if_fatal_gpu` in `terminal/serve/server.py`). Cascade-3's CUDA backend prints an
ordinary `ERR` and lives on, so every later request fails until a person restarts it.
This ticket ports the fatal-error rule to Cascade-3 and closes the half-state holes a
failed step leaves behind.

Base: main `8c5f01d65` (the recovery PRs 180 and 205 are merged). Fork only
(`kingdonb/Strata`); PR title starts `[Engine]`.

## User stories

1. **As the server, when the GPU context dies, I want the Cascade-3 engine to end on its
   own** so the next request restarts it cleanly instead of failing forever.
2. **As the server, when a request fails with a recoverable error (out of memory), I want
   the engine to stay alive** so the OOM-recovery road from PR 205 keeps working.
3. **As a user of a shared GPU, when my prompt was read to the end, I want my request
   answered** even if the engine cannot afford the prompt-prefix checkpoint it saves
   afterwards (a missed cache entry is slower next turn, not an error).
4. **As a user, when a request fails mid-step, I do not want the half-advanced state
   handed to a later conversation** through the host-snapshot stash, a failed restore, or
   the checkpoint ring.
5. **As a user, when the weights produce a NaN, I want the CUDA backend to say
   `non_finite_logits` like the CPU and Metal roads do**, not answer a silent wrong token.

## Requirements

### R1 — End on a fatal error, in the server's words
- Port the rule from `engine/src/dsv41/ds4_main.cpp` (`gpu_fatal_text` ~L505,
  `die_gpu_fatal` ~L513): the same fatal-keyword list, the stderr line, the stdout line
  `ERR fatal GPU error: <reason>`, exit code 3, `_Exit` without unwind.
- Applies at every CUDA-failure site on the request path: `decode_tok_`, `prefill_chunk_`,
  `sample_next_` (all in `engine/src/cascade3/c3_main.cpp`), the ring-hit restore,
  `reset_slot_`, and the checkpoint and snapshot calls
  (`save_slot_checkpoint_`, `take_ckpt_pair_`, `save_interior_checkpoint_`,
  `restore_host_snap_`, `fill_live_snap_`, `fill_pair_snap_`).
- An out-of-memory error is NOT fatal: that road recovers (PR 205).
- No `server.py` change: the server already handles the line and restarts the engine.

### R2 — An error return leaves worker threads on dead memory
- In `c3_gpu_engine.cu` `run_expert_section_` (decode road), the CPU-miss workers start
  with a job array on the stack (`start_async` ~L3350) and are joined only at ~L3434.
  Every `C3_GPU_CUDA_CHECK` between them returns early while workers still read the array
  and write their output.
- Every way out after a dispatch is armed must join the workers (a small scope guard).
- Stress-tested 10x back-to-back (project rule on thread-pool barriers).

### R3 — A half-advanced slot must not be stashed
- A decode step that fails after some segments leaves the Mamba-2 state moved forward
  while `kv_pos_` and `live_tokens_` are unchanged. The live-stash guard
  (`stash_host_snaps_`, ~L4568) compares only lengths, so it saves that state and a later
  request restores garbage.
- Mark the slot not clean when a step fails; refuse to stash its live state (one log
  line, same shape as the other stash skips). A successful `reset_slot_` clears the flag.

### R4 — A restore that fails half-way must not poison the request
- `restore_host_snap_` (~L4672) writes the Mamba-2 pools first, then the KV. If the KV
  part fails, the caller (~L2886) starts a full prefill from position 0 on top of the
  restored Mamba-2 state — silently wrong output for the whole request.
- After a failed restore the slot must be back at the reset state before the full prefill.

### R5 — Not-a-number results are reported, not answered
- The CPU road reports `non_finite_logits` (`CpuEngine::run_token` ~L1677); Metal reports
  `non_finite_logits` / `non_finite_router_scores`. The CUDA road answers the best finite
  token (or a degenerate one) with no error.
- Check once per step where the value already comes back to the host (no new synchronize
  on the default path). If it cannot be done without one, leave it out and say so in the PR.

### R6 — Saving a finished prompt's state may not fail the request
- `save_slot_checkpoint_` runs after the prompt was read to its end (step() ~L3006). If
  `take_ckpt_pair_` cannot allocate its ~47.6 MiB pair, `gen_impl_` returns false and the
  client gets an error for a prompt that was read well. Seen in PR 205's run with 200 MiB
  held by another program; reachable by arithmetic with 3+ slots on a 16 GB card.
- On an out-of-memory error there: reuse the oldest saved state of the same slot (evict
  the ring's LRU entry and reuse its pair), or, if the ring has no entry, skip the save
  with one log line. The request is answered. Next turn re-reads more, but correctly.
- Every other error keeps its road: fatal → R1 dies; non-OOM CUDA errors → the request
  still fails as today.
- Before changing it, find out what depends on the "final save stays fatal" contract
  (the comment at `save_interior_checkpoint_` ~L4497) and write the finding down.

## Acceptance criteria

- [ ] A fatal error (e.g. injected) makes the engine print `ERR fatal GPU error: ...` on
      stdout, the human line on stderr, and exit 3; the server restarts it (no server
      change needed — verified by reading `_raise_if_fatal_gpu`).
- [ ] OOM stays non-fatal: the PR 205 OOM road still recovers; the fatal classifier
      tested on the CPU shows OOM is not in the fatal list.
- [ ] An error return between `start_async` and `wait` in `run_expert_section_` joins the
      workers before returning; 10x back-to-back stress passes on the card.
- [ ] A failed step refuses the slot's live stash; the slot recovers on its next request.
- [ ] A failed half-way restore leaves the slot at the reset state; the following full
      prefill is correct.
- [ ] A NaN row answers `ERR non_finite_logits` (the CPU road's text), not a token.
- [ ] A checkpoint-pair OOM after a well-read prompt answers the request (DONE), logging
      the skip (or the oldest-state reuse) once; other errors keep their roads.
- [ ] Tests: red without the fix, green with it, for each fix at the level available
      (see design.md's test table); CPU ctest passes; both CUDA compiles pass (sm_89,
      sm_120); the on-card test programs pass on the sandbox RTX 4000 SFF Ada.
- [ ] Nothing under `engine/src/cascade3/metal/`; no `server.py` change; no
      `settings-register.json`; no workflow edits.
- [ ] `.scratch/` build folders and CUDA libraries deleted at the end; said in the PR.
- [ ] PR body lists what was run (command, machine, count) and a "Not run" list (the real
      pack: equal tokens before/after, decode and prefill speed before/after, 3 runs each
      — reviewer runs these on `chudmax`).

## Open Questions

1. **R4 placement**: the ticket words it as "reset the slot again when it returns false"
   (a caller-side fix in `c3_main.cpp`). The design proposes instead an engine-level
   guarantee: on any restore failure the engine re-zeroes the slot's Mamba-2 pools itself,
   which is testable red/green in the on-card test (the caller-side line is not testable
   on this sandbox). Same observable behavior. Engine-level, or caller-side as written?
2. **R5 scope**: the flag rides every readback that exists today (greedy decode, sampled
   decode, the prefill's last-token tail) plus a free host-side check on the staged-row
   fallback road. Confirm that breadth is wanted, or decode-only.
3. **R1 stderr prefix**: `strata-cascade3: fatal GPU error (...): ...` (matching this
   engine's `die()` prefix) rather than dsv41's verbatim `ds4:` prefix — OK?
