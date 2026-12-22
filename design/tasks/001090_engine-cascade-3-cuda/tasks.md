# Implementation Tasks: Cascade-3 CUDA Graph Capture for Decode Dense Subgraphs

## Engine: scalars, env, kernels

- [x] `gpu/c3_gpu_engine.hpp`: add `C3StepScalars { int tok_id; int pos; int cache_pos; int n_splits; }`,
      `c3_graphs_env_parse()` (contract: unset/''/garbage → on, `0/off/false/no` → off,
      `1/on` → on), `uint64_t graph_launches` in `C3GpuPerfStats`, and the private graph
      members (`C3GraphSet graphs_[]`, `tail_exec_[4]`, `d_step_scalars_`/`h_step_stage_`,
      `graphs_wanted_`/`graphs_live_`)
- [x] `gpu/c3_gpu_engine.cu` `init()`: allocate the 16-B-aligned device scalar block +
      pinned twin, parse `STRATA_C3_CUDA_GRAPHS`, `cublasSetWorkspace` with a ≤4 MiB
      device scratch; `destroy()`: free scalars + `invalidate_graphs_()`
- [x] `gpu/c3_gpu_engine.cu`: step-scalar adapter pair (`C3StepArg`/`C3StepDev`, one kernel
      body per kernel, two scalar sources) for the KV append (BF16 dev twin + templated Q
      append), small decode (BF16 via the attn header entry + quant), split (BF16 + quant,
      max grid 32 + early exit) and reduce (device `n_splits`); originals' signatures kept
- [x] `attn/c3_attn_cuda.cuh`: add `c3_attn_decode_launch_dev(args, const int* cache_pos_dev, stream)`
      reusing the same kernel template (original entry unchanged)

## Engine: segment walker + graph capture

- [~] Refactor `decode_step_impl_` into `enqueue_segment_()` (walker over
      `cfg_.block_kinds` for a segment's range: mixers verbatim + MoE pre-part or
      combine) and `run_expert_section_()` (the dynamic post-sync body, moved verbatim);
      verify with graphs off the emitted launch sequence is unchanged (code review +
      parity run)
- [ ] Add `launch_or_capture_()`: lazy `cudaStreamBeginCapture(ThreadLocal)` → walker →
      `cudaStreamEndCapture` → `cudaGraphInstantiate` → `cudaGraphLaunch` on first use of
      (slot, segment, small/split variant), plain `cudaGraphLaunch` after; split variant
      captured with grid `dim3(kNKVHeads, 32)`
- [ ] Add `invalidate_graphs_()` and call it on KV tier growth (in `ensure_kv_capacity_`)
      and after any capture failure; on failure log once (`[c3] graphs: ...`), set
      `graphs_live_ = false`, run the segment uncaptured, keep serving
- [ ] Wire `decode_step_impl_` roads: per-step scalar H2D + segment loop
      (launch → sync → expert section) + 4 tail variants (`NoLogits`, `Argmax`,
      `LogitsHost`, `SampleGpu` with the 3 sampler kernels launched uncaptured after the
      tail graph); prefill_chunk and all other entry points untouched

## Serve + parity tooling

- [ ] `c3_main.cpp`: extend the GPU-serve startup line with the graphs on/off note
      (pattern of the host-snapshot line); extend the DONE perf line with
      `graph_launches` when trivial
- [ ] `c3_main.cpp`: add `--graphs-parity N` (same N-token greedy decode with graphs
      forced on then off; diff token stream, final hidden, logits, Mamba-2 states;
      print max ulp per check; exit non-zero on mismatch), listed in `usage()`

## Validation (sandbox RTX 4000 SFF Ada)

- [ ] Docker CUDA compile `sm_89` and `sm_120` (`nvidia/cuda:13.0.2-devel-ubuntu24.04`,
      `-Wall -Wextra` clean); CPU-checkable ctest targets green in the sandbox
- [ ] Run the cascade3 GPU ctest set on the host via the `.scratch/cudalibs/`
      LD_LIBRARY_PATH pattern, every command under `timeout`
- [ ] `python3 tools/check_no_ggml.py --sources` → 0 problems
- [ ] `--graphs-parity 64` bitwise pass (paste output in the PR); ONE smoke tok/s run
      graphs on vs off, measured numbers reported in the PR

## Docs + PR

- [ ] `docs/CASCADE3.md`: short "Serving it: CUDA Graphs on the decode loop" section —
      what is captured, what stays outside, `STRATA_C3_CUDA_GRAPHS`, `--graphs-parity`,
      measured numbers with their hardware
- [ ] Open the PR against `kingdonb/Strata` only (never upstream `Niko1221/Strata`),
      title `[Engine] Cascade-3: CUDA Graph capture for the decode loop's dense
      segments`, template filled verbatim, parity + smoke numbers included
