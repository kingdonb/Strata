# Requirements: Cascade-3 GPU Sampling (temperature, top-k, top-p, seed)

## Background

`strata-cascade3 --backend cuda` today rejects every GEN request that carries `temperature > 0`, `top_k`, or `top_p < 1.0` with `ERR gpu_greedy_only` (`GpuEngine::step()` in `engine/src/cascade3/c3_main.cpp`). `terminal/serve/cascade3_kind.py:sampling_keys()` returns `""` (strips all sampling keys) and is pinned by a test. Real chat/coding clients (OpenAI/Anthropic APIs) expect normal sampling — e.g. `temperature=0.6-0.7`, `top_p=0.95`, `seed` — instead of forced greedy decode.

The engine's line protocol already parses `temperature`, `top_p`, `top_k` and `seed` (`c3_parse_gen` in `serve/c3_serve_proto.hpp`; unknown keys are ignored), and the CPU backend already samples with them. Only the GPU path rejects.

## User Stories

1. As a chat/coding user on the CUDA backend, when I send `temperature=0.7, top_p=0.95, seed=42`, I get sampled output (tokens, then DONE) instead of `ERR gpu_greedy_only`.
2. As a user, when I send a greedy request (`temperature` absent or `<= 0`), decoding stays exactly as today: the on-card argmax path, byte-identical tokens, no logits copy to the host.
3. As a user, when I send the same prompt + same `seed` + same sampling twice, I get the same token sequence (replayable requests).
4. As a user, when I send `top_k=1` with `temperature > 0`, I get the greedy pick (the argmax token at every step).
5. As the serve layer, for a cascade3 engine I emit only the GEN keys the engine parses — `temperature` (when > 0), `top_p` (when < 1.0), `top_k` (when ≥ 1), `seed` (when > 0) — and nothing else (no `min_p`, penalties, `logprobs`, `pin`, loop keys, `logit_bias`).
6. As a developer, both engines (CPU and GPU) sample with one shared, unit-tested algorithm.

## Acceptance Criteria

- **AC1** — `GpuEngine::step()` accepts `temperature`/`top_k`/`top_p`/`seed`; the string `gpu_greedy_only` no longer appears in `c3_main.cpp` (rejection, startup log line, header comment, usage text all updated).
- **AC2** — Greedy is unchanged: `temperature <= 0` runs the existing `decode_step` argmax path (no 512 KiB D2H; same kernels; same tokens). `top_k`/`top_p` with `temperature <= 0` also decode greedy, matching the CPU engine's contract.
- **AC3** — Non-greedy: after the last prompt token's lm_head GEMV, the full 131,072-float logits row is copied once to a pinned host buffer; temperature scaling, optional `top_k`, optional `top_p` (nucleus), softmax and one draw from the `seed`-seeded RNG produce the token (same algorithm as `CpuEngine::sample`).
- **AC4** — Determinism: same (logits, seed, temperature, top_k, top_p) → same tokens, run to run; a whole request replays with the same seed.
- **AC5** — `top_k=1` with `temperature > 0` returns the argmax token at every step.
- **AC6** — C++ unit tests cover: greedy-unchanged, deterministic seeded sampling (same seed same result, different seed differs), `top_k=1 == greedy`, and top_p cutoff. They run in the plain CPU-only cascade3 build and in the CUDA build.
- **AC7** — `cascade3_kind.sampling_keys()` emits exactly the four keys per the type/range guards used by the sibling kinds; `None`/empty → `""`. Unit tests pin the matrix, and the stale `sampling_keys({"temperature": 0.7}) == ""` assertion in `test_cascade3_control.py` is updated.
- **AC8** — `StrataEngine.sampling_keys()` dispatches to `cascade3_kind.sampling_keys()` when the engine is a cascade3 exe; both `generate()` and `generate_batched()` pass the flag. OpenAI and Anthropic requests (both funnel into the same `sampling` dict) reach the engine with those keys.
- **AC9** — Validation: `cmake -S engine/src/cascade3 ... && ctest` green (CPU-only); `strata-cascade3` CUDA build compiles when a toolkit is present; `python -m pytest terminal/serve/test_cascade3_kind.py terminal/tests/terminal/test_cascade3_control.py` green; `python tools/check` green; `python tools/check_no_ggml.py --sources` clean.

## Scope

**In:** the files listed in design.md's change set (engine `gpu/` + bridge + `c3_main.cpp` + one CMakeLists; serve `cascade3_kind.py` + `server.py` + two test files). One focused PR.

**Out:** device-side sampling kernels; `min_p` in the cascade3 sampler; penalties/logprobs/logit_bias for cascade3; changes to `c3_serve_proto.hpp` (the GEN parser already accepts the keys); batching; docs beyond a short CASCADE3.md status note.

## Constraints

- Zero ggml/MMQ; no copied codebooks; `engine/src/<family>` single-engine layout respected.
- The default (greedy) path must stay byte-identical — this is a new, opt-in-by-request code path.
- Repo style: plain-words comments, measured numbers only with a measurement.

## Open Questions

1. **min_p**: cascade3's sampler (CPU and new GPU path) has no `min_p` support today; requests asking for it decode without it (as they already do on the CPU backend). Confirm it stays out of scope for this PR?
2. **top_k cap**: the generic serve branch caps `top_k` at 64 for the main engine ("its sampled path keeps at most 64 candidates"). Cascade-3's sampler takes any k up to the vocab (clamped internally). Confirm cascade3 forwards the client's `top_k` uncapped?
3. **Penalties / min_p refusal**: ling32/nemochonk return 400 for penalties because their engines ERR on unknown keys; cascade3's parser silently ignores them (and they were already silently ignored via the generic branch). Confirm silent-ignore (no new `refuse()`) is the wanted contract?
4. **Hardware validation**: this sandbox has no NVIDIA card, so on-card behavior (real sampled run, replay, D2H overhead measurement) cannot be verified here — only compile + unit tests. Acceptable to leave the real-card run as the reviewer's/post-merge validation step?
