# Design: Cascade-3 Parallel Pread Pack Loader With Overlapped Trunk Upload

## Current shape (what the 35 s is)

`GpuEngine::load_pack()` (`c3_main.cpp:2084`) runs, in order:

```
pack_.open()            -> strict header/table/pad parse (~1 MB, negligible)
validate_experts()      -> table-only checks per expert tensor
load_trunk_pack()       -> per trunk tensor: ifstream-read whole tensor into an UNPINNED
                           vector, convert (bf16_bytes/f32_vec), cudaMalloc, then
                           GpuUploader::h2d(): memcpy into a 16 MiB pinned stage,
                           cudaMemcpyAsync + cudaStreamSynchronize per 16 MiB chunk
compute_resident_slots()// cudaMemGetInfo AFTER the trunk allocs (must stay after)
init_engine()           -> bridge init: cudaHostAlloc of the 15.4 GiB pinned expert store
fill_pinned_experts_pack() -> 5,888 ifstream reads (up+down per gid) into the pinned store
```

Everything is one thread; `h2d()`'s per-chunk sync serializes DMA against the next read.

## New shape

```
pack_.open()            -> POSIX: ::open() once, fd-based pread everywhere
                           (Windows: today's ifstream path unchanged)
validate_experts()      // unchanged
alloc_trunk_pack()      -> NEW pass 1: the exact tensor list of load_trunk_pack, but
                           alloc-only (cudaMalloc sizes derived from the table entry's
                           dtype/rows/cols; shape checks here, no data read)
compute_resident_slots()// unchanged (still sees the full trunk alloc)
init_engine()           // unchanged (pinned store now exists)
load tail (NEW, concurrent):
  main thread : trunk upload, in the plan's order - read + convert per tensor exactly as
                bf16_bytes/f32_vec always did (bf16_bytes_entry/f32_vec_entry), then the
                GpuUploader's chunked pinned-stage copy (cudaMemcpyAsync + one
                cudaStreamSynchronize per 16 MiB chunk on stream_, the same per-chunk sync
                as before)
  filler thread : pack_.read_segments() - the pool of min(hw, 8) pread workers fills
                h_expert_store_ from the segment list built off the table in gid order
                (up then down, the exact fill_pinned_experts_pack layout), chunks
                dispatched by an atomic index; read_segments spawns and joins its own
                workers inside
  join filler -> sync stream -> first error of either side fails the load
```

Trunk DMA (copy engine, pinned ring) and the expert pool's CPU `pread`s into a different
pinned region are disjoint; nothing reads `h_expert_store_` until the first decode, after
`load_pack()` returns — matching the bridge contract ("the caller fills it byte by byte
before the first decode, a plain CPU memcpy, no CUDA call").

## The new loader module

`engine/src/cascade3/loader/c3_parallel_read.hpp` — std-only, CPU-only, in the loader/
folder beside `c3_safetensors.hpp` (its sibling header + test pattern):

- `struct C3ReadSegment { uint64_t file_off; uint8_t* dst; uint64_t bytes; };`
- `c3_split_segments(segs, max_chunk)` — splits any segment larger than `max_chunk`
  (default 32 MiB, inside the agreed 16-64 MiB window) into sub-chunks; file and dst
  offsets advance together, so no file contiguity is ever assumed. Smaller segments stay
  whole (a Q4G32 expert matrix is ~2.68 MiB — near-optimal as one `pread`).
- `c3_parallel_pread(fd, chunks, max_threads, err)` — per chunk a `pread()` loop until
  filled; a short read (EOF mid-chunk) is an error naming the offset and wanted/got bytes.
  No barriers, no shared mutable state beyond one atomic chunk index and one atomic error
  slot; every thread is joined before return. `hardware_concurrency() == 0` clamps to 1
  (the `c3_gpu_engine.hpp` guard's shape).
- `c3_sequential_pread(fd, segs, err)` — the fallback road (Windows build, or any caller
  that wants it).

`PackSource` gains `fd()` (POSIX) and routes `bytes()`/`read_into()`/header-table reads
through `pread` with explicit offsets (thread-safe under concurrent readers — the trunk
upload thread and the pool share the fd). The pack table's per-entry `data_offset`/
`data_bytes` drive every segment; no offset is hardcoded, which is what keeps the loader
format-agnostic for v2 packs: a new trunk dtype only changes the conversion step, and a
new expert dtype only changes the byte sizes the engine already owns.

`c3_gpu_engine.{hpp,cu}`: untouched (Wave 4's dependency holds — only its stable contracts
are consumed).

## Decisions

- **cudaHostAlloc stays** for the expert store (the engine already does it; the aligned-
  alloc + `cudaHostRegister` alternative is unnecessary work for the same PCIe result).
- **Segments, not merged runs.** The writer pads tensors to 16-byte alignment, so adjacent
  tensors are file-adjacent only up to a 15-byte pad; per-tensor segments with chunk
  splitting avoids a merge pass entirely and stays correct for any table order. The reader
  sorts segments by file offset itself (expert segments come out of the table in gid order
  while the file stores down before up within a pair), so the sweep cannot be degraded by
  the caller's build order.
- **No event ring; the existing GpuUploader stage.** The implemented trunk upload reuses
  today's 16 MiB pinned stage with its per-chunk sync on the main thread, overlapped with
  the expert pool via one helper thread. The planned 2-slot event ring would shave the
  upload's memcpy/sync serialization, but the expert fill (15.4 GiB of the 19.5 GiB read)
  saturates the disk either way, so the ring's marginal gain did not justify a new
  event-discipline bug class next to a greenfield parallel reader. Revisit only if the
  chudmax measurement shows the trunk upload straggling past the fill window.
- **No barriers.** The pool is atomic-index work stealing + join — the `C3CpuMoePool`
  barrier class of bugs (the PR #145 fix) does not apply; still stress-tested 10×
  back-to-back per project policy.
- **Plan/convert split inside PackSource.** `bf16_plan`/`f32_plan` are the table-only
  gates + converted byte counts (the alloc pass; same gates, same messages, no reads),
  `bf16_bytes_entry`/`f32_vec_entry` are the read + convert bodies keyed on the entry
  (the upload pass). The public `bf16_bytes`/`f32_vec` wrappers call plan + entry, so
  every existing call site keeps byte-for-byte behavior with the conversion math in one
  place. The upload pass cross-checks its converted size against the plan's allocation
  (belt and braces; both derive from the same entry).
- **alloc/upload split** in the pack trunk road is what lets `init_engine()` (and thus the
  pinned store) exist before the upload starts — the only ordering change; the plan math
  (`cudaMemGetInfo` after the trunk allocs) is identical.

## Implementation Notes

- Build pattern that works in this sandbox: `CC=gcc CXX=g++ .venv/bin/cmake -S ...
  -B .scratch/build-c3 -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja` (ninja is in
  .venv/bin, not on PATH; cmake 4.4.3 + gcc 15.2).
- The pack table's natural-sort order means within one expert the file stores
  `down_proj` before `up_proj` (d < u), while the pinned store wants up first — the
  segment list is built in gid order (up, down) and the reader sorts by file offset.
- c3_gpu_engine.{hpp,cu}: confirmed untouched — the loader consumes only
  `pinned_expert_bytes(gid)` and the Q4G32 byte-size contracts.
- The old `load_trunk_pack` + `pack_bf16_dev`/`pack_f32_dev`/`gpu_upload_dev` helpers were
  removed (their logic lives in alloc_trunk_pack/upload_trunk_pack); the checkpoint path's
  `gpu_load_bf16_dev`/`gpu_load_f32_dev` are separate and untouched.
- Windows road: `load_tail_pack` falls back to the old sequential order (upload, then the
  per-tensor `fill_pinned_experts_pack`); `PackSource` keeps its ifstream path under
  `#if defined(_WIN32)`.

## Expected numbers

- Today: 19.51 GiB at single-stream `ifstream` speed (~600 MB/s-class observed → ~30-35 s).
- After: 8 parallel pread streams on NVMe (2-4 GB/s-class) → the expert bytes land in
  ~4-10 s depending on the disk, with the 4.11 GiB trunk DMA hidden inside that window.
  The acceptance is the measured before/after pair (A4), not a hard 4 s claim.

## Measured (A4, RTX 4000 SFF Ada sandbox, 2026-12-22)

The 19.5 GB pack is NOT on this sandbox, so the A/B ran on a structurally-identical
synthetic pack (`gen_c3q.cpp`, throwaway under `.scratch/`, since deleted): 6,243 tensors,
19.49 GiB, the engine's exact tensor list/shapes/dtypes, deterministically filled with
small finite values so the warmup decode is finite and comparable. Both binaries built in
docker (nvidia/cuda:13.0.2-devel-ubuntu24.04, `-DSTRATA_CASCADE3_CUDA=ON`,
`-DCMAKE_CUDA_ARCHITECTURES=89`); before = origin/main (92e9a8a14), after = this branch.
Both runs page-cache-warm for the pack (drop_caches not permitted in the sandbox; each
faced the same storage), single-stream read ceiling measured ~1.0 GB/s on the block device.

| | load (the `gpu: trunk uploaded` line) | warmup token |
|---|---|---|
| before (origin/main) | 23.7 s | 0 |
| after (this branch) | 12.4 s — the 15.39 GiB expert fill 9.1 s (8 readers), trunk overlapped | 0 |

2× on a ~1 GB/s storage. The startup logs diff to ONLY the timing lines and the expected
progress-line swap (3 "pinned experts" lines → the one "pack fill" line) — every other
line byte-identical, including the warmup token. The official number comes from chudmax
(real pack, its NVMe) per the project policy; the PR reports this sandbox measurement with
the synthetic-pack caveat, named machine and pack, and stays honest about the cache state.

### Docker gotcha (learned the hard way)

`.venv/bin/cmake` is a Python launcher whose shebang (`#!/…/.venv/bin/python3`) does not
exist inside the container, so `docker run … sh -c ".venv/bin/cmake …"` fails with "not
found" while a `| grep -iE 'error'` filter hides it (the word never appears). Use the real
binary: `/w/.venv/lib/python3.13/site-packages/cmake/data/bin/cmake` (+ `.venv/bin/ninja`
is a real ELF and works). Capture build output unfiltered; grep only AFTER saving it.
