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
  main thread : trunk slice-stream upload
                - per tensor, whole-row ~32 MiB slices pread into a 2-slot pinned ring
                  (raw slice + converted slice; BF16-stored = zero-copy, FP32 -> BF16 RNE
                  in-place compaction per slice, Q-stored trunk = row-wise dequant into
                  the slot's converted buffer, same math as bf16_bytes today)
                - cudaMemcpyAsync per slice on stream_, cudaEvent guards slot reuse
                - final cudaStreamSynchronize + cudaGetLastError
  reader pool : N = min(hardware_concurrency, 8) std::threads fill h_expert_store_
                from a segment list built off the table in gid order (up then down per
                gid, the exact fill_pinned_experts_pack layout), chunks dispatched by an
                atomic index (list kept sorted by file offset, so each thread sweeps a
                mostly-contiguous region)
  join pool -> sync stream -> report first error through the existing err-string path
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
  splitting avoids a merge pass entirely and stays correct for any table order.
- **No barriers.** The pool is atomic-index work stealing + join — the `C3CpuMoePool`
  barrier class of bugs (the PR #145 fix) does not apply; still stress-tested 10×
  back-to-back per project policy.
- **Pinned ring, not per-tensor pinned buffers.** Two slots × ~32 MiB (plus a converted
  companion slice where a conversion applies) bounds the extra pinning at ~100 MiB instead
  of pinning a 512 MiB embed/lm_head tensor twice.
- **alloc/upload split** in `load_trunk_pack` is what lets `init_engine()` (and thus the
  pinned store) exist before the upload starts — the only ordering change; the plan math
  (`cudaMemGetInfo` after the trunk allocs) is identical.

## Expected numbers

- Today: 19.51 GiB at single-stream `ifstream` speed (~600 MB/s-class observed → ~30-35 s).
- After: 8 parallel pread streams on NVMe (2-4 GB/s-class) → the expert bytes land in
  ~4-10 s depending on the disk, with the 4.11 GiB trunk DMA hidden inside that window.
  The acceptance is the measured before/after pair (A4), not a hard 4 s claim.
