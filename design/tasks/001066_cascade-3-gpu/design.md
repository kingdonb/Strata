# Design: Cascade-3 GPU Sampling (temperature, top-k, top-p, seed)

## Approach: host-side sampling over a D2H-copied logits row

After the lm_head GEMV, `d_logits_` already holds the full 131,072-float logits row on the card (`kC3GpuVocab * sizeof(float)` = 512 KiB). The chosen design copies that row once per generated token into a new engine-owned pinned host buffer and samples on the host with the exact algorithm the CPU engine already uses.

- **Cost**: one 512 KiB pinned async D2H per generated token — well under 0.1 ms on PCIe, noise against a decode step through 52 blocks with cuBLAS GEMVs and (on misses) expert streaming.
- **Complexity**: near zero. Sampling reuses the extracted CPU sampler; no new kernels.
- **Determinism**: the RNG is the in-tree splitmix64 (`splitmix_seed`/`splitmix64`/`draw01`, already used by `CpuEngine::sample`), seeded per request from `req.seed`. Same logits + same seed → same tokens, CPU and GPU alike. (The request's proposal mentioned xoshiro/mt19937 as examples; splitmix64 is already in-tree, adds no code, and keeps the draw sequence identical across backends.)
- **Rejected alternative**: device-side sampling kernels in a `c3_gpu_sampling.cuh` (device top-k/top-p sort/scan + device RNG). More code, subtler determinism, no measurable win at 131k floats. The user's own sizing ("512 KiB D2H is <0.1 ms, zero complexity") points the same way.
- **Greedy stays on the card**: the two-kernel argmax + 4-byte readback path is untouched, so `temperature <= 0` (and any `top_k`/`top_p` beside it) keeps today's tokens and speed.

## Key Decisions

### D1 — One shared host sampler, extracted from `CpuEngine::sample`

New header `engine/src/cascade3/gpu/c3_gpu_sampling.hpp` (host-only C++; named `.hpp`, not `.cuh`, because nothing in it is device code and `c3_main.cpp`'s g++ TU includes it):

```cpp
namespace strata::cascade3::gpu {
struct C3SampleParams { float temperature; float top_p; int top_k; };
// One sample from a full logits row. temperature <= 0 = argmax (ties to the lower
// index, c3_argmax's rule). Otherwise: temperature scaling, optional top_k, optional
// top_p (nucleus, keeps at least one), one draw off the splitmix64 stream.
int      c3_gpu_sample_token(const float* logits, int n, const C3SampleParams& p,
                             uint64_t& rng, std::vector<float>& prob, std::vector<int>& order);
uint64_t c3_gpu_splitmix_seed(uint64_t seed);
uint64_t c3_gpu_splitmix64(uint64_t& s);
inline double c3_gpu_draw01(uint64_t& s);   // splitmix64 >> 11 / 2^53, as CpuEngine::draw01
}
```

- `CpuEngine::sample()` becomes a thin wrapper that fills `C3SampleParams` from the request and calls the free function with its existing `prob_`/`order_`/`rng_` members. **Move the body verbatim** (same float ops, same sort, same comparator, same CDF walk) so the CPU path's sampled tokens are unchanged; `std::sort`'s tie order is identical because inputs, comparator and implementation are unchanged.
- The header includes `../runtime/c3_forward.hpp` for `c3_argmax` (header-only, std-only). It takes plain parameters, not `C3GenRequest`, so `gpu/` keeps no dependency on `serve/` and the header compiles standalone.
- `GpuEngine` gains `rng_`, `prob_`, `order_` members and calls the same function on the copied row, seeded at the request's prefill (`rng_ = c3_gpu_splitmix_seed(req.seed)`, mirroring the CPU engine).

### D2 — Engine API: one optional `want_logits_host` flag on `decode_step`

`C3GpuEngine::decode_step(int slot, int token, int* out_token, cudaStream_t stream, bool need_logits = true, bool want_logits_host = false)` in `gpu/c3_gpu_engine.{hpp,cu}`:

- `want_logits_host=false` (default): exactly today's behavior, greedy included.
- `want_logits_host=true`: implies `need_logits=true`; after the final norm + lm_head GEMV, **skip the argmax kernels**, `cudaMemcpyAsync(h_logits_, d_logits_, kC3GpuVocab * sizeof(float), D2H, stream)`, sync, advance `kv_pos_`, return with `*out_token = 0` (the caller samples).
- `init()` adds `cudaHostAlloc` for `h_logits_` (512 KiB, tracked into `pinned_bytes_`); `destroy()` frees it. Engine-owned like `h_stage_` — the serve session is strictly one request at a time, so one buffer is safe.
- New accessor `const float* host_logits() const`.

### D3 — Bridge: one new decode entry + a logits getter

`c3_gpu_bridge.{hpp,cu}` (the void* facade; signatures follow the existing forwarders):

```cpp
// decode_step with want_logits_host=true: stages the full logits row into the engine's
// pinned host buffer, skipping the argmax (the caller samples from host_logits()).
int c3_gpu_bridge_decode_step_sample(C3GpuBridge engine, int slot, int token, void* stream);
const float* c3_gpu_bridge_host_logits(C3GpuBridge engine);
```

`c3_gpu_bridge_decode_step_ex` keeps its signature — no churn at its existing call site (`decode_tok_`).

### D4 — `GpuEngine::step()` shape in `c3_main.cpp`

The `gpu_greedy_only` rejection is removed. New shape:

- `const bool sampled = req.temperature > 0.0f;`
- New request: slot round-robin, `reset_slot_`, `reset_perf_stats()` unchanged; **`rng_ = c3_gpu_splitmix_seed(req.seed)`** added; prefill tokens `0..N-2` keep `decode_tok_(..., need_logits=false)`; the **last prompt token** goes through a new private `sample_next_(slot, token, req, next_id, err)` when sampled, else `decode_tok_` (unchanged greedy).
- Continuation step: `sample_next_(cur_slot_, generated.back(), ...)` when sampled, else today's `decode_tok_` + argmax readback.
- `sample_next_` calls `c3_gpu_bridge_decode_step_sample` (error path like `decode_tok_`'s), then `c3_gpu_sample_token(c3_gpu_bridge_host_logits(eng_), cfg_.vocab_size, ...)` from the request's params.
- Startup log line `gpu: decode_step samples greedy (argmax); a GEN with temperature > 0 answers ERR gpu_greedy_only` → describes the two paths (greedy argmax on the card; `temperature > 0` samples on the host from the copied logits row). Header comment (L59-64 area) and `usage()`'s `--backend cuda` text updated the same way.

### D5 — Serve wiring: dispatch to `cascade3_kind.sampling_keys`

`cascade3_kind.sampling_keys(sampling)` emits exactly what `c3_parse_gen` reads, with the sibling kinds' type/range guards:

| key | condition | emitted |
| --- | --- | --- |
| `temperature` | `isinstance(t, (int, float))`, not bool, `float(t) > 0` | ` temperature={float(t)!r}` |
| `top_p` | number, not bool, `float(tp) < 1.0` | ` top_p={float(tp)!r}` |
| `top_k` | int, not bool, `tk >= 1` (no 64 cap — cascade3 clamps internally) | ` top_k={tk}` |
| `seed` | int, not bool, `seed > 0` | ` seed={seed}` |

Anything else (`min_p`, penalties, `logprobs`, `logit_bias`, `pin`, loop keys, images, `predict`) → not emitted; `None`/absent/empty → `""`. A request without any of the four keeps today's engine defaults (temperature 0 = greedy, seed 42).

`server.py`:
- `StrataEngine.__init__`: `self.cascade3_engine = cascade3_kind.is_cascade3_exe(exe)` beside the other kinds.
- `StrataEngine.sampling_keys(...)`: add `cascade3: bool = False` and an early `if cascade3: return cascade3_kind.sampling_keys(sampling)` branch (as nemochonk/ling32 do).
- `generate()` and `generate_batched()`: pass `cascade3=getattr(self, "cascade3_engine", False)` at both call sites.
- `pen_from_key()`: add cascade3 to the engines that don't get the key (one line; today it's sent and silently ignored).

No new `refuse()`: cascade3's parser ignores unknown keys, and penalties/min_p were already silently ignored via the generic branch — no behavior change for them. Both API routes (OpenAI and Anthropic) funnel into the same `sampling` dict, so one dispatch covers both.

### D6 — Tests and build registration

- `engine/src/cascade3/gpu/c3_gpu_sampling_test.cpp` (NEW, host-only): greedy → `c3_argmax`; determinism (same seed → same token sequence over a fixed synthetic logits stream, different seed → different); `top_k=1, temperature>0` == argmax per step; top_p cutoff (two-peak synthetic row, small top_p → token always in the leading nucleus); full-vocab path (`top_p=1.0, top_k=0`) structure; RNG replay across steps.
- Registered in `engine/src/cascade3/CMakeLists.txt` next to `c3_config_test`/`c3_e2e_test` so it runs in the always-on CPU-only build **and** the CUDA build (the `gpu/` subdir only folds in under `STRATA_CASCADE3_CUDA`, so parent-level registration is what makes it run everywhere; no standalone-gpu registration to avoid a target-name collision).
- Python: extend `terminal/serve/test_cascade3_kind.py` with the `sampling_keys` matrix; update `terminal/tests/terminal/test_cascade3_control.py` L62 (and assert the server dispatch, importing `StrataEngine` as other serve tests do).

### D7 — Numerics / parity posture

- Greedy: untouched kernels and D2H — the existing parity posture (Mamba-2 bitwise, trunk by tolerance) is unchanged; `c3_e2e_test` (greedy) still passes.
- Sampled: new code, no parity gate to add — sampling is not parity-checked by design (GPU logits already differ from CPU FP32 by BF16/cuBLAS reduction order). Determinism is the contract, and AC4/AC5 tests pin it.
- No quantization or shared-engine numeric change: the Golden-36 KLD / greedy-parity gates do not apply.

## Learnings (for the implementing agent)

- `c3_parse_gen` (`serve/c3_serve_proto.hpp` L166-226) already parses `temperature`/`top_p`/`top_k`/`seed`/`prefill` and **ignores unknown keys without error** — the serve-side fix is purely "send the right keys", not a parser change.
- `CpuEngine::sample` (`c3_main.cpp` L967-1025) + `splitmix_seed`/`splitmix64`/`draw01` is the algorithm to extract verbatim; its RNG is seeded per request at the prefill (`rng_ = splitmix_seed(req.seed)`).
- `C3GpuEngine::decode_step`'s tail (`c3_gpu_engine.cu` L765-785): `need_logits=false` skips norm/lm_head entirely; the logits row `d_logits_` exists only between the lm_head GEMV and the argmax readback — the sampling copy slots right there.
- The cascade3 cmake tree builds standalone CPU-only (`cmake -S engine/src/cascade3 -B ... && ctest`); `tools/check`'s cmake steps build the *main* engine, not this tree — validate cascade3 with its own cmake invocation, and compile the CUDA side with `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120` as `tools/fork/cascade3_release.sh` does.
- `gpu/` folds into the parent build only under `STRATA_CASCADE3_CUDA`; a host-only test for gpu/ code must therefore be registered in the parent `CMakeLists.txt` to run in the plain CPU-only build.
- Serve-kind flags follow one pattern: `self.<kind>_engine = <kind>_kind.is_<kind>_exe(exe)` in `StrataEngine.__init__`, a keyword flag on `sampling_keys`, and `getattr(self, "<kind>_engine", False)` at both `generate`/`generate_batched` call sites.
- `cascade3_kind.sampling_keys()` currently returns `""` and is pinned only by `terminal/tests/terminal/test_cascade3_control.py` L62; server.py never called it — wiring it in is part of this change.
- Validation commands (per the task): cascade3 cmake + ctest; CUDA compile when a toolkit exists; `python -m pytest terminal/serve/test_cascade3_kind.py terminal/tests/terminal/test_cascade3_control.py` (run from `terminal/`); then the whole `python tools/check` before the merge run, per AGENTS.md.

## File Change Set (complete list)

1. `engine/src/cascade3/gpu/c3_gpu_sampling.hpp` — NEW shared host sampler.
2. `engine/src/cascade3/gpu/c3_gpu_sampling_test.cpp` — NEW unit tests.
3. `engine/src/cascade3/gpu/c3_gpu_engine.hpp` — `decode_step` param, `h_logits_`, `host_logits()`.
4. `engine/src/cascade3/gpu/c3_gpu_engine.cu` — init/destroy/decode_step changes.
5. `engine/src/cascade3/c3_gpu_bridge.hpp` — two new forwarders.
6. `engine/src/cascade3/c3_gpu_bridge.cu` — their definitions.
7. `engine/src/cascade3/c3_main.cpp` — rejection removed, `step()`/`sample_next_`, `CpuEngine::sample` refactor, comments/log/usage.
8. `engine/src/cascade3/CMakeLists.txt` — register `c3_gpu_sampling_test`.
9. `terminal/serve/cascade3_kind.py` — `sampling_keys()`.
10. `terminal/serve/server.py` — cascade3 dispatch (4 spots).
11. `terminal/serve/test_cascade3_kind.py` — new tests.
12. `terminal/tests/terminal/test_cascade3_control.py` — updated assertion + dispatch test.
13. `docs/CASCADE3.md` — one-line status note (optional, last).
