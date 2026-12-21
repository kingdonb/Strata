# Requirements: Cascade-3 Host-RAM Conversation Snapshot Cache (KV + Mamba-2 Swap, 0 VRAM)

## Background

Observed on live chudmax production (`strata-cascade3 --serve`, 2026-12-21): the main Hermes
chat prefilled 14,634 tokens (38.3 s). A 333-token side request (Web UI title prompt) then ran
on slot 0 (`n_slots = 1` is the Cascade-3 default), its prefill overwrote slot 0's KV planes
`[0..332)`, and `c3_ring_prune()` dropped the 14,634-token VRAM checkpoint (its tokens are not a
prefix of the side prompt — the KV-plane provenance rule). The next Hermes turn (14,928 tokens)
was therefore a full cache miss and re-prefilled for another 38.3 s.

Cascade-3 makes a host-RAM escape uniquely cheap: 6 attention layers × 2 KV heads (BF16) =
6,144 B/token of KV (`c3plan::KV_BYTES_PER_TOKEN`) plus a fixed 49,930,240 B (~47.6 MiB,
`c3plan::MAMBA2_STATE_BYTES_PER_SLOT`) Mamba-2 conv+SSM state per slot. At 16K context a full
snapshot is ~144 MiB; at 128K it is ~816 MiB. Copying that over PCIe Gen3 x8 (~6.5 GB/s
effective, arithmetic estimate) is ~22 ms at 16K and ~125 ms at 128K — versus 38.3 s observed
to re-prefill 14.6K tokens (~382 tok/s on the RTX 5060 Ti pack).

## Goals

- When a request would reset a slot that holds a live conversation state, stash that state
  (tokens, kv_pos, KV `[0..kv_pos)`, Mamba-2 conv+SSM) into a bounded host-RAM LRU cache
  **before** the reset destroys it.
- On a later prompt, reuse the longest stashed strict-prefix boundary: restore KV + Mamba-2
  H2D, rewind `kv_pos`, prefill only the new suffix.
- Zero extra VRAM: host-side copies only; `vram_bytes` and the memory-plan check unchanged.
- Keep the existing VRAM ring (`c3_prefix_cache.hpp`) untouched as the 0-ms same-slot path.

## Non-goals

- No CPU-engine (`CpuEngine`) changes — the agreed design scopes this to `GpuEngine`.
- No pinned-memory staging, no background copy thread, no cross-restart persistence.
- No change to the served protocol, sampling, or the expert cache.

## User stories

1. **Chat user:** my long conversation survives a title/sub-prompt interruption — the next turn
   prefills only the new suffix instead of the whole history again.
2. **Operator:** I can cap the feature's host RAM (`STRATA_C3_HOST_SNAP_MB`, default 2048) or
   turn it off (`=0`) and get exactly today's behavior.
3. **Engine maintainer:** the change adds no VRAM, no new dependency, and its decision logic is
   testable without a GPU.

## Acceptance criteria

- **AC1 — interruption restore:** with the serve session `long GEN A → side GEN B → extended
  GEN A'` on one slot, GEN A' logs `[c3] prefix_cache: host_snap hit <reuse>/<total> (<ms>)`,
  prefills only `total − reuse` tokens, and its continuation output is **bitwise identical** to
  an uninterrupted `GEN A'` run (same seed, greedy).
- **AC2 — consecutive turns unchanged:** back-to-back turns of one conversation still ring-hit
  (0 ms, existing `prefix_cache: hit` log); the host cache is consulted only on ring miss.
- **AC3 — zero VRAM:** no new device allocation; `c3_gpu_bridge_vram_bytes` and
  `c3_gpu_bridge_pinned_bytes` report the same values as before the change.
- **AC4 — bounded RAM:** at most 4 snapshots and at most `STRATA_C3_HOST_SNAP_MB` (default
  2048) MiB of host bytes; LRU eviction; `=0` disables stash and lookup entirely (no new log
  lines, no copies).
- **AC5 — soundness:** a restore never reads stale KV past `reuse` (the engine writes the
  suffix from `kv_pos = reuse` onward; attention only sees `[0..pos)`), and a snapshot is only
  reused when the new prompt **strictly extends** the snapshot's full token list.
- **AC6 — validation:** new CPU unit test passes (`cmake-cpu` / standalone g++ run);
  `python tools/check_no_ggml.py --sources` reports 0 problems; `python tools/check --only
  cuda-compile` builds with 0 warnings; the GPU parity check of AC1 passes on real hardware.

## Open Questions

1. **Boundary safety net:** besides stashing the slot's live state on a ring miss, also stash
   each VRAM-ring checkpoint that `c3_ring_prune` is about to drop (its device-pair Mamba-2 D2H
   + plane KV slice). This covers the case where the next turn's prompt re-tokenizes the
   previous reply differently (the live snapshot then diverges inside the reply region and the
   14,634-token *prompt* boundary is the only sound fallback). Keep this net, or ship
   live-state-only as literally agreed?
2. **CPU engine:** the `CpuEngine` miss path has the same structural hole (its KV is host RAM,
   so a snapshot there is a plain memcpy). Leave it out of this task as agreed?
3. **Default budget:** is 2048 MiB (≤ 4 snapshots) the right default for the serving boxes
   (chudmax: 76 GB RAM, ~53 GB free while serving)? Any wish for a per-snapshot count env var?
4. **GPU parity form:** is a small scripted stdio-serve check (`GEN` lines against
   `strata-cascade3 --serve` with the real Q4G32 pack, run manually on chudmax) the accepted
   form, or should it extend the existing `--prefill-parity` mode?
