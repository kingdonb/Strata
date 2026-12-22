# Design: Fuse Sampled Prefill Tail into prefill_chunk and Report cascade-3 Family in /health

## Current State (code walk, fork `b9a3d00ab`)

### Engine — the wasted trailing step

`GpuEngine::step()` in `engine/src/cascade3/c3_main.cpp`:

- L2115: `const bool sampled = req.temperature > 0.0f;` (greedy rides the argmax road).
- L2124: `rng_ = gpu::c3_gpu_splitmix_seed(req.seed);` — the request's draw stream.
- L2219: `const size_t batch_end = sampled ? (n_prompt - 1) : n_prompt;` — sampled prompts stop one
  token short.
- L2221-2255: chunked road (`prefill_chunk_` over `[start, batch_end)`, chunks of
  `min(kC3ServePrefillChunk=512, prefill_chunk_cap_)`) or sequential road (`decode_tok_` per token).
  On the chunked road `need_logits = (!sampled && (i + take == n_prompt))` — sampled chunks never
  compute logits.
- L2256-2258: `if (sampled) sample_next_(cur_slot_, req.prompt.back(), req, tok, err);` — **the
  60-79 ms single-token `decode_step`** for the last prompt token.
- `sample_next_()` (L2284-2316): draws `u = gpu::c3_gpu_draw01(rng_)` (one draw), calls
  `gpu::bridge::c3_gpu_bridge_decode_step_sample_gpu(...)`; on `tok >= 0` done, on `tok < 0` samples
  exactly on the host with the **same u** from `c3_gpu_bridge_host_logits(eng_)`
  (`gpu::c3_gpu_sample_token_u`, the `prob_`/`order_` scratch).

`C3GpuEngine::prefill_chunk` in `engine/src/cascade3/gpu/c3_gpu_engine.cu` (L2509-3004): runs the
whole trunk over the chunk; advances `kv_pos_[slot] = pos + C` **before** the tail (L2982); with
`need_logits` the tail (L2986-3003) moves the last token's residual row into `d_x_`, final-norms,
bf16-converts, lm_head-GEMVs into `d_logits_`, then the greedy argmax + 4-byte D2H + sync.

`decode_step_impl_`'s `C3DecodeTail::SampleGpu` branch (L2430-2451) is exactly the tail to reuse:
`c3_gpu_run_sample_kernels(d_logits_, kC3GpuVocab, *params, u, d_argmax_partials_, argmax_blocks_,
d_sample_state_, d_sample_cand_, d_argmax_out_, stream)` → 4-byte D2H into `h_stage_[E::kTopK]` →
sync → on `-1` stage the full row into `h_logits_` (pinned) + sync. All buffers
(`d_sample_state_`, `d_sample_cand_`, `d_argmax_out_`, `h_stage_`, `h_logits_`) already exist on the
engine class (`c3_gpu_engine.hpp` L935-992) and are shared with decode — no new allocations.

Note the symmetry: the **CPU engine's** `step()` already answers the first token from the last prompt
token's own logits row ("prefills the whole prompt and samples the first token", c3_main.cpp L679+).
This task gives the GPU engine the same shape.

### Server — the missing family

- `terminal/serve/server.py:11641-11643` (`_main`): `svc.model_arch = cfg.get("arch") or "qwen4exp"`;
  then `svc.set_family("hy4" if svc.hy4 else "inkling2" ... else "nemochonk" if svc.nemochonk else
  "hy4-flash" if svc.model_arch == "hy4-flash" else "qwen4" if ... else None)` — **no cascade3
  branch**, so `svc.family` stays `None` and `/health` (L9264-9265) reports `"family": null`.
- `Service.__init__` L5245: `self.cascade3 = getattr(engine, "cascade3_engine", False) is True` —
  the flag the chain needs already exists on `svc`.
- Canonical family string: `"cascade-3"` (`terminal/strata_control/cascade3_family.py: FAMILY`;
  same string used by `strata_cli/launch/catalog.py`, `modelstate.py`, `runner.py`, wolf policy).
- `set_family("cascade-3")` side effects are safe: `wrap_up` stays `None` (not `"qwen4"`), no
  hy4-flash/qwen4 branch taken, and `frontend.use_family("cascade-3")` falls through to the same
  generic path (`_OFF_KWARGS = {"enable_thinking": False}`, EFFORT cleared) that `ling32` /
  `nemochonk` families already get — behavior otherwise unchanged.
- `/health`'s remote branch (L9250-9263) delegates to the remote engine and is out of scope.

## Changes

### 1. `engine/src/cascade3/gpu/c3_gpu_engine.hpp` — optional sampled tail on prefill_chunk

```cpp
cudaError_t prefill_chunk(int slot, const int* tokens, int n_tokens, int* out_last_token,
                          bool need_logits, cudaStream_t stream,
                          const C3SampleParams* sample = nullptr, float u = 0.0f);
```

Doc comment update (mirrors `decode_step_sample_gpu`'s, L777-789): when `sample != nullptr` the
lm_head tail is implied; after the GEMV the three sampled-decode kernels answer from `d_logits_` and
only 4 bytes come back; `*out_last_token` is the picked id, or `-1` — the row is then staged into
`host_logits()` and the caller samples exactly on the host with the SAME `u`
(`c3_gpu_sample_token_u`), no second draw. A `sample->temperature <= 0` is a caller bug (greedy rides
`need_logits`). The KV position advances exactly as before (it already advances before the tail).

Default arguments keep every existing call site compiling unchanged (`prefill_parity` L2441-2449,
the bridge, tests).

### 2. `engine/src/cascade3/gpu/c3_gpu_engine.cu` — the tail branch

Validation addition after the `need_logits` check (L2517):

```cpp
if (sample != nullptr && sample->temperature <= 0.0f) return cudaErrorInvalidValue;
```

Tail change: keep the common norm + bf16 + GEMV lines (L2989-2996), then before the argmax:

```cpp
if (sample != nullptr) {
    // The 001081 sampled tail on the chunk's last token (decode_step's SampleGpu lines):
    // three small kernels answer from d_logits_ and 4 bytes come back; a -1 stages the row
    // and the caller samples exactly on the host with the same u.
    C3_GPU_CUDA_CHECK(c3_gpu_run_sample_kernels(d_logits_, kC3GpuVocab, *sample, u,
                                                d_argmax_partials_, argmax_blocks_,
                                                d_sample_state_, d_sample_cand_, d_argmax_out_,
                                                stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK, d_argmax_out_, sizeof(int),
                                      cudaMemcpyDeviceToHost, stream));
    C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
    *out_last_token = h_stage_[E::kTopK];
    if (*out_last_token < 0) {
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_logits_, d_logits_,
                                          sizeof(float) * (size_t)kC3GpuVocab,
                                          cudaMemcpyDeviceToHost, stream));
        C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return cudaSuccess;
}
```

then the existing greedy argmax lines continue unchanged. Update the file-top overview comment
(L44-48) and the `prefill_chunk` comment (L2479-2508) to name the third tail.

### 3. `engine/src/cascade3/c3_gpu_bridge.{hpp,cu}` — a sibling bridge entry

Follows the existing `decode_step` / `decode_step_sample_gpu` pattern (the bridge's entries are its
stable facade; the sampled form gets its own entry rather than widening the existing one):

```cpp
int c3_gpu_bridge_prefill_chunk_sample(C3GpuBridge engine, int slot, const int* tokens,
                                       int n_tokens, int* out_last_token,
                                       const C3SampleParams& params, float u, void* stream);
```

`.cu` body (mirrors `c3_gpu_bridge_prefill_chunk`, L201-206): forward to
`impl(engine).prefill_chunk(slot, tokens, n_tokens, out_last_token, true, stream, &params, u)`.
Header comment carries the `-1` sentinel contract verbatim from `decode_step_sample_gpu`'s entry.

### 4. `engine/src/cascade3/c3_main.cpp` — serve wrapper and step()

`prefill_chunk_` (L3305-3328) gains defaulted sample args and dispatches:

```cpp
bool prefill_chunk_(int slot, const int* tokens, int n_tokens, int& out, std::string& err,
                    bool need_logits, const gpu::C3SampleParams* sample = nullptr, float u = 0.0f) {
    // ... existing token / KV checks unchanged ...
    const int rc = sample != nullptr
        ? gpu::bridge::c3_gpu_bridge_prefill_chunk_sample(eng_, slot, tokens, n_tokens, &out,
                                                          *sample, u, stream_)
        : gpu::bridge::c3_gpu_bridge_prefill_chunk(eng_, slot, tokens, n_tokens,
                                                   need_logits ? &out : nullptr, stream_, need_logits);
    // ... existing error shapes unchanged ...
}
```

`step()`'s prefill section (L2218-2258) becomes:

```cpp
size_t pp_done = start;
// Sampled prompts prefill all n_prompt tokens in chunks: the last chunk's tail runs the
// on-GPU sampler on the final token's lm_head row (the 001081 sampled tail), so the old
// trailing single-token decode_step (sample_next_) disappears from the chunked road.  The
// sequential road (<= 1 token to prefill, or an engine without chunk scratch) keeps it.
const size_t batch_end = sampled ? (n_prompt - 1) : n_prompt;   // the sequential road's end
const size_t rem = n_prompt > start ? (n_prompt - start) : 0;   // the chunked road always covers the prompt
bool sampled_in_tail = false;
if (rem > 1 && prefill_chunk_cap_ > 1) {
    const int chunk = kC3ServePrefillChunk < prefill_chunk_cap_
                          ? kC3ServePrefillChunk : prefill_chunk_cap_;
    size_t i = start;
    while (i < n_prompt) {
        if (prefill_stop_ && prefill_stop_()) { /* unchanged: sync, kC3StoppedErr, false */ }
        const size_t take = std::min<size_t>(static_cast<size_t>(chunk), n_prompt - i);
        const bool last = (i + take == n_prompt);
        const bool tail_sampled = sampled && last;
        const gpu::C3SampleParams p{req.temperature, req.top_p, req.top_k};
        // The one draw this step spends (the sampled road only; greedy never draws).
        const double u = tail_sampled ? gpu::c3_gpu_draw01(rng_) : 0.0;
        if (!prefill_chunk_(cur_slot_, req.prompt.data() + i, static_cast<int>(take), tok, err,
                            last, tail_sampled ? &p : nullptr, static_cast<float>(u)))
            return false;
        if (tail_sampled) {
            sampled_in_tail = true;
            if (tok < 0) {   // exact host fallback: the row is staged; the same u answers it
                if (prob_.size() < static_cast<size_t>(cfg_.vocab_size))
                    prob_.resize(static_cast<size_t>(cfg_.vocab_size));
                tok = gpu::c3_gpu_sample_token_u(gpu::bridge::c3_gpu_bridge_host_logits(eng_),
                                                 cfg_.vocab_size, p, u, prob_, order_);
            }
        }
        i += take;
        pp_fire(i);
        pp_done = i;
    }
} else {
    for (size_t i = start; i < batch_end; ++i) { /* unchanged decode_tok_ loop */ }
}
if (sampled && !sampled_in_tail) {
    if (!sample_next_(cur_slot_, req.prompt.back(), req, tok, err)) return false;
}
```

Invariants kept:

- **One draw per generated token.** The draw moves from `sample_next_` into the last chunk's call
  site; greedy never draws; a stopped/failed request that aborts before the last chunk spends no
  draw. The fallback reuses the same `u` (no second draw) — identical to `sample_next_`'s contract.
- **Greedy identical.** `!sampled` ⇒ `batch_end == n_prompt == rem end`, `need_logits = last` —
  byte-for-byte today's behavior.
- **Sequential road identical.** `batch_end` keeps the `sampled ? n_prompt - 1 : n_prompt` shape;
  the trailing `sample_next_` still runs there (rem <= 1: at most one single-token step either way —
  e.g. a cache/snapshot hit that restored `[0, n_prompt-1)`).
- **Progress reporting.** `pp_fire` still reports `done/n_prompt`; on the chunked sampled road
  `pp_done` now reaches `n_prompt` in the loop, so the trailing `pp_fire(n_prompt)` self-skips as
  today. The ~60-79 ms that used to land after the last `PP` line now lands inside the prefill
  phase's numbers — an observable, intended shift in the DONE/perf line, no shape change.
- **Checkpointing.** `save_slot_checkpoint_(req.prompt, ...)` and `live_tokens_` are unchanged; the
  slot's KV holds exactly the prompt in both roads.

### 5. Server — family

- `terminal/serve/cascade3_kind.py`: add `FAMILY = "cascade-3"` beside `MODEL_IDS` (same string as
  `strata_control/cascade3_family.py`).
- `terminal/serve/server.py` `set_family` chain (L11642-11643): insert `"cascade-3" if svc.cascade3`
  after the `nemochonk` term, before the `hy4-flash` term.
- `terminal/serve/test_cascade3_kind.py`: add

```python
def test_family_string():
    assert c3k.FAMILY == "cascade-3"
    assert c3k.FAMILY in c3k.MODEL_IDS   # a client asking for the family name stays accepted (check_model)
```

The chain itself is inline in `_main` (not unit-testable without a full server harness), so the unit
test pins the constant; the /health behavior is verified on the live serve.

## Edge Cases

| Case | Behavior |
| --- | --- |
| Sampled, `n_prompt % chunk == 1` (last chunk is 1 token) | One `C=1` chunk + sampled tail; same GPU work as today's trailing `decode_step_sample_gpu`, no regression. |
| Sampled, cache/snapshot hit restores `[0, n_prompt-1)` | `rem == 1` → sequential road → `sample_next_` as today. |
| Sampled, `rem == 2` | Moves from two single-token steps (decode_tok_ + sample_next_) to one 2-token chunk + tail — strictly fewer steps. |
| Greedy | Byte-identical to today (argmax tail on the last chunk). |
| `prefill_stop_` fires mid-chunked-loop | Aborts before the tail; no draw spent unless the last chunk ran. |
| `-1` sentinel (hot row overflows the 1024-candidate scratch / nucleus past the cutoff) | Row staged by the tail; `step()` samples on host with the same `u`; `tok >= 0` afterwards. |
| `temperature <= 0` passed as sample params | Engine rejects (`cudaErrorInvalidValue`) — caller bug, same as `decode_step_sample_gpu`. |
| `--prefill-parity` / other `prefill_chunk` callers | Default args keep them compiling and behaving identically. |

## Rejected Alternatives

- **Widen `c3_gpu_bridge_prefill_chunk`'s signature** with two extra args: touches the bridge's
  stable entry for one caller; the sibling `_sample` entry matches the bridge's established
  `decode_step*` pattern.
- **Route the sequential road's sampled last token through a `C=1` chunk too**: more churn for zero
  gain (`sample_next_` is already one fused GPU step); rejected.
- **Factor the tail into a free function + a new `.cu` unit test**: the tail is ~12 lines of memcpy
  around `c3_gpu_run_sample_kernels`, which `c3_gpu_sample_cuda_test` already covers on a card; a
  full-engine test needs real weights the sandbox does not have. Compile check + live verification
  is the proportionate validation. No new CTest binary (count stays 10/10).
- **Docs perf claims in this PR**: repo rule — no claim without a measurement; the measured delta
  lands on chudmax later.

## Validation Plan (per Helix guidelines §2/§3 — pure C++/CUDA engine change)

1. Standalone CMake + CTest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja &&
   .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3
   --output-on-failure` — all green (10/10 as on main).
2. `.venv/bin/python -m pytest terminal/serve/test_cascade3_kind.py -q`.
3. `python3 tools/check_no_ggml.py --sources` — 0 problems.
4. Docker CUDA compile: `docker run --rm -v /home/retro/work/Strata:/w -w /w
   nvidia/cuda:13.0.2-devel-ubuntu24.04 ...` with `-DCMAKE_CUDA_ARCHITECTURES=89` and `-Wall
   -Wextra` — **0 warnings** (`sm_120` optional follow-up for Blackwell release builds).
5. 1-shot GPU smoke on the sandbox RTX 4000 SFF Ada (no `docker run --gpus all` — rootless):
   build `c3_gpu_sample_cuda_test` inside the devel image, copy the binary plus
   `libcudart.so.13*`/`libcublas*.so.13*`/`libstdc++.so.6*` into `.scratch/cudalibs/`, run on the
   host with `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 30 ...`. Regression check that the
   sampling kernels the fused tail calls still answer.
6. Skip `tools/check --only py-tests` and full `tools/check` (unrelated 10-13 min Python suite).
7. Follow-up (out of this PR's gate): live verify on chudmax — the trailing 60-79 ms step gone from
   the logs, sampled-token parity vs the old road from the same seed, `GET /health` shows the family.

## Implementation Notes (added during implementation)

- The CPU ctest baseline on `b9a3d00ab` is **13/13**, not the 10/10 the request text said (the tree
  grew past that count between the request being written and the branch point). No test was added
  or removed; 13/13 pass after the change.
- The `nvidia/cuda:13.0.2-devel-ubuntu24.04` image ships nvcc/g++/make but **no cmake or ninja**:
  use the venv's pip-cmake real ELF (`.venv/lib/python3.13/site-packages/cmake/data/bin/cmake`)
  inside the container with `-G "Unix Makefiles"` and `-j 16`. The Ninja-style `-G Ninja` build dir
  from the CPU check is a separate directory (`.scratch/build-c3`), keep both.
- Object paths in the Makefiles CUDA build: `gpu/CMakeFiles/c3_gpu_engine.dir/c3_gpu_engine.cu.o`,
  `CMakeFiles/strata-cascade3.dir/{c3_main.cpp.o,c3_gpu_bridge.cu.o}`. To re-check warnings for
  just the touched TUs, delete those `.o` files and rebuild — full rebuilds re-emit unrelated
  noise.
- **Pre-existing warning** (not this PR's): `gpu/c3_gpu_sample_cuda_test.cu:87` (`run_device`,
  `-Wall -Wextra` host-side) warns on main (from the 001081 merge). The touched TUs compile with
  0 warnings.
- The GPU smoke test binaries land in `.scratch/build-c3-cuda/gpu/`, not the build root; the
  cudalibs copy step's `so.13*` globs take both the symlink name and the real file (9 files).
- `-Wall -Wextra` for nvcc: pass `-DCMAKE_CUDA_FLAGS="-Xcompiler=-Wall,-Wextra"` plus
  `-DCMAKE_CXX_FLAGS="-Wall -Wextra"` for the plain C++ TUs.
- `C3SampleParams` field order is `{temperature, top_p, int top_k}` (`gpu/c3_gpu_sampling.hpp:45`);
  the fused tail's aggregate init mirrors `sample_next_`'s line verbatim.

## Learnings for Future Agents

- The bridge (`c3_gpu_bridge`) is a thin C++-linkable facade over the nvcc-only `C3GpuEngine`; new
  entries follow the `decode_step` / `decode_step_sample_gpu` sibling pattern and forward to the
  engine class in one line.
- The sampled-tail contract lives in one shape: sample kernels → 4-byte D2H through
  `h_stage_[E::kTopK]` → sync → on `-1` stage `d_logits_` into pinned `h_logits_` + sync; the host
  fallback samples with the SAME `u` (`c3_gpu_sample_token_u`). Reuse it verbatim; the
  one-draw-per-step splitmix64 replay contract depends on it.
- `prefill_chunk` advances `kv_pos_` before its tail; tails (argmax / logits-host / sample) never
  touch KV again. Any new tail must keep that order.
- Prefix-cache and host-snapshot boundaries are strict (`prompt.size() > ck.tokens.size()`), so
  `start <= n_prompt - 1` always — `rem >= 1` in `step()`, and `rem == 0` never happens.
- `kC3ServePrefillChunk` is 512 (`c3_main.cpp:1530`); the chunk cap is `prefill_chunk_max()` from
  init's scratch sizing; `n_tokens=1` chunks are legal.
- The CPU engine already fuses first-token sampling into its prefill; any "GPU engine should match"
  symmetry arguments can lean on that precedent.
- Server family strings: short forms live in the `set_family` chain (`hy4`, `inkling2`, `ling32`,
  `nemochonk`, `qwen4`, `hy4-flash`); catalog/family modules use the hyphenated full names
  (`hy4-flash`, `inkling-2-mini`, `ling-3.2-air`, `nemochonk`, `cascade-3`). `/health` reports
  `svc.family` verbatim, so the chain's string is the API surface.
- Tests for serve kind modules are plain pytest files beside the module (`test_cascade3_kind.py`);
  the `set_family` chain is inline in `_main` and not unit-testable without a server harness.
