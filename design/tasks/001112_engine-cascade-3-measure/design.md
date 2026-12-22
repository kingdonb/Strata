# Design: Cascade-3 --path-parity: measure prefill-vs-decode top-1 divergence

## What exists today, and what it lacks

`--prefill-parity N` (`engine/src/cascade3/c3_main.cpp`, `GpuEngine::prefill_parity`, ~L2829)
already runs the two paths side by side from a reset slot: token-by-token `decode_tok_` (path A)
and chunked `prefill_chunk_` (path B). But it compares **state snapshots and the last position
only**: the post-prefill first argmax (the final token's `need_logits` row), the last token's
pre-final-norm hidden state, the whole Mamba-2 conv/SSM pools, and an 8-token greedy
continuation off each end state. It has cos gates (hidden/ssm >= 0.999, conv >= 0.998) and a
PASS/FAIL verdict. On its own inputs the argmax gate matched (docs/CASCADE3.md, "The
`--prefill-parity` conv gate").

It **lacks** everything this ticket measures:

1. Per-position logits rows on either path (it keeps one row — the last position's).
2. A per-position lm_head on the chunked path (`need_logits` only ever applies to the chunk's
   last token).
3. Per-position top-1 comparison, the top-2 gap per path, and per-row max-abs vs the other path.
4. A file-length-driven prompt (it demands exactly N ids in the file).
5. The flip/gap report format (it prints pool cos rows and a verdict).

So reuse is partial: the two-pass reset-slot shape, `decode_tok_`/`prefill_chunk_` wrappers,
`reset_perf_stats` and the `[c3] parity:` printf style carry over; the rows plumbing is new.

## What PR #166's branch shows (read-only)

`origin/feature/001104-cascade-3-lossless` adds `C3GpuEngine::verify_chunk`
(`gpu/c3_gpu_engine.cu` ~L4378) + `c3_gpu_bridge_verify_chunk`: it runs
`prefill_chunk(slot, tokens, n, nullptr, /*need_logits=*/false, stream)` — the chunked trunk
road, which leaves per-position residuals in `d_x_chunk_` — then per position j: copies
`d_x_chunk_ + j*d_model` into `d_x_`, and runs the decode-shaped tail
(`rmsnorm` -> `f32_to_bf16` -> cublas `gemv_bf16` lm_head -> argmax), staging full rows into
pinned buffers when asked. Two constraints make it unusable as-is:

- `kC3SuffixVerifyMax = 16` caps the chunk (the drafter's round size; pins sized 8 MiB). Serving
  chunks at `min(kC3ServePrefillChunk = 512, engine cap <= 256)` — measuring at chunk 16 would
  not measure the serving shape (GEMM row count differs).
- It belongs to the drafter feature; merging it is out of scope.

The pattern is re-derived in this tree, uncapped and rows-out, as measurement-only machinery.

## Design decisions

### D1 — new engine method `C3GpuEngine::prefill_chunk_rows` (+ bridge)

`gpu/c3_gpu_engine.hpp/.cu` + `c3_gpu_bridge.hpp/.cu`, ~70 lines total. Signature shape:

```cpp
cudaError_t prefill_chunk(int slot, const int* tokens, int n_tokens,
                          float* out_rows /* [n_tokens x kC3GpuVocab], pinned host */,
                          cudaStream_t stream);
// bridge: c3_gpu_bridge_prefill_chunk_rows(engine, slot, tokens, n_tokens, out_rows, stream)
```

Body: the same trunk call `verify_chunk` makes (`prefill_chunk(..., nullptr, false, stream)`),
then the per-position decode-shaped tail loop (copy row into `d_x_`, `rmsnorm` + bf16 convert,
`gemv_bf16` lm_head, `cudaMemcpyAsync` D2H straight into the caller's pinned rows), one
`cudaStreamSynchronize` at the end. No argmax kernels — the caller computes top-1/top-2
host-side (D3), symmetric with the decode path. No new pinned scratch inside the engine: the
caller owns the rows buffer. `metal/` untouched; the method is CUDA-only, behind
`STRATA_CASCADE3_HAS_GPU_ENGINE` like the other parity machinery.

### D2 — decode-path rows: no engine change

Per token: `c3_gpu_bridge_decode_step_sample(eng_, slot, token, stream)` (the existing
host-logits tail, tail 2: full row staged, argmax skipped, `*out_token = 0`), then read
`c3_gpu_bridge_host_logits(eng_)` and copy the row into the tool's host buffer. It samples
nothing; it is just the row readback the sampled path already uses.

### D3 — report arithmetic: pure header + CPU ctest

New `engine/src/cascade3/c3_path_parity.hpp` (~120 lines), namespace `strata::cascade3`:

```cpp
struct C3PathParityTop { int top1; float top1_val; float gap; };   // gap = top1 - top2 >= 0
C3PathParityTop c3_path_parity_top2(const float* row, size_t n);   // ties -> lower id wins
struct C3PathParityFlip { size_t pos; int decode_id, prefill_id;
                          float decode_gap, prefill_gap, row_max_abs; };
class C3PathParityReport {                                        // per-file accumulator
    void add(const float* decode_row, const float* prefill_row);  // one position
    // counters: positions, flips, overall max_abs, sum_abs; flips vector (capped storage)
};
```

Tie-break: lower id wins on exact ties — the engine's documented greedy tie-break (same rule
`tools/cascade3_pack_compare.py` applies to top-1 agreement). Host-side top-1 on both paths from
the staged rows keeps the two paths symmetric and makes the arithmetic testable; exact-float
ties are measure-zero and the near-ties analysis lives in the gaps, which are host-computed
either way.

Test `c3_path_parity_test.cpp` (~130 lines), registered in `engine/src/cascade3/CMakeLists.txt`
beside `c3_logits_dump_test` (CPU only, `-Wall -Wextra`, TIMEOUT property): hand-checkable
synthetic rows — clear winner, exact tie (lower id), near-tie ordering of gap, max/mean abs of a
known delta pattern, a two-row report's counters and flip record.

### D4 — CLI shape

In `c3_main.cpp`, mirroring the newest mode (`--logits-dump`):

- `--path-parity` is a flag, no N. Validation: its own mode (dies with
  `--serve/--plan-only/--prefill-parity/--graphs-parity/--logits-dump`); needs a weight source
  (`--pack` or `--model-dir`) and `--parity-tokens-file`; GPU-only (dies with the
  "needs the GPU engine" message when compiled without CUDA, like `--prefill-parity`); pins
  bf16 (dies on `--kv-dtype q8/fp8`). `--parity-detail` stays `--prefill-parity`'s knob.
- Token reader: file consumed verbatim, whitespace-agnostic (the `--logits-dump`/prompt-README
  convention; no exact-count check). Empty file dies.
- Exit codes: 0 when the run completes (report-only, R4); `die()` = 2 on operational errors.
- Dispatch: beside `run_parity_gpu` under `STRATA_CASCADE3_HAS_GPU_ENGINE`.

### D5 — run shape and memory

Per invocation, one slot, one file:

1. Pass A: `reset_slot_(0)`; for each token, decode + stage row + copy into a
   `std::vector<float> rows_a` (n x 131072 x 4 B ~= 170 MB for 330 positions — host RAM, fine).
   Also record each row's top-2 (`c3_path_parity_top2`) immediately, so pass A's row buffer is
   the only big one.
2. Pass B: `reset_slot_(0)`; loop chunks of `min(kC3ServePrefillChunk, prefill_chunk_cap())` —
   the serving size; print the chunk used. Per chunk: one pinned staging buffer
   (`cudaMallocHost`, chunk x vocab x 4 B <= 134 MB at cap 256, freed at exit),
   `c3_gpu_bridge_prefill_chunk_rows`, then per position: top-2 host-side, compare against
   `rows_a[i]` (per-row max_abs; accumulate overall sum/max), record flips.
3. Print the report (below) and `std::fflush(stdout)`.

No full prefill-path rows are stored (they are compared as they stream); no disk dump.

### D6 — report format (stdout, the `[c3]` style)

```
[c3] path-parity: prose-01.ids: n=331 tokens, chunk=256 (2 chunks), vocab=131072
[c3] path-parity: positions 331, top-1 flips 2 (0.6%)
[c3] path-parity:   pos 118: decode 4021 prefill 217 | gap decode 0.0132 prefill 0.0091 | row max_abs 0.0321
[c3] path-parity:   pos 240: ...
[c3] path-parity: overall max_abs 0.0432 mean_abs 0.0009
```

Per-flip rows print capped at 32 with a `... N more` line (a pathological prompt must not flood
stdout); the counters and overall numbers always print in full. `gap decode/prefill` is that
path's own top1-minus-top2. The docs table takes: file, positions, flips, flip positions'
min gap, overall max_abs, overall mean_abs.

### D7 — the two chat-template prompts

Two short fixed conversations (message lists recorded verbatim in the prompt README): one
system + 2-turn prose chat (the shape that diverged in the drafter's test), one tool-call
request asking for JSON. Captured the way the server builds a prompt:

1. Fetch the pack's two HF files to `.scratch/` (same two files the prompt README's recipe
   already fetches: `tokenizer.json` + `chat_template.jinja`).
2. Render each message list with the pack's `chat_template.jinja` the way
   `terminal/serve/frontend.py`'s `ChatTemplate.render` does (`add_generation_prompt=True`).
3. Encode the rendered text with the README's recipe (`nemochonk_tokenizer.load_dir` over
   `cascade3_tokenizer.convert()` output), prepend BOS 1, wrap 16 ids/line.
4. Commit `tools/cascade3_prompts/chat-01.ids`, `chat-02.ids` (target ~150-300 ids each, the
   six files' range) + a README subsection ("the two chat-template prompts": the message
   lists, the render+encode commands). No `.txt` companions — the rendered text is
   reproducible from the message lists, and a `.txt` of templated text would mislead the
   round-trip story.

### D8 — measurement protocol (the Ada run)

- Build: `docker run --rm -v /home/retro/work/Strata:/w -w /w
  nvidia/cuda:13.0.2-devel-ubuntu24.04` with
  `-DCMAKE_CUDA_ARCHITECTURES=89` (and a separate `-DCMAKE_CUDA_ARCHITECTURES=120`
  compile-only pass to verify the Blackwell release shape; hardware not run — Not-run list).
- Execute on the sandbox host (rootless Docker has no `--gpus all`): copy the binary +
  `libcudart/cublas/cublasLt.so.13*` + `libstdc++.so.6*` into `.scratch/cudalibs/`, run
  `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 120 ./.scratch/cudalibs/strata-cascade3 ...`.
- Pack: fetch `https://huggingface.co/kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata/resolve/main/cascade3-q4g32-bf16trunk.c3q`
  (19.51 GiB) into `.scratch/`, sha256 against the value in docs/CASCADE3.md if recorded there.
- Shared GPU: check `nvidia-smi` before each real-pack run; if another process holds the
  memory, wait 5 min and re-check (up to 6 times); never kill a foreign process. The engine
  loads once per invocation (8 invocations, ~1 min load each) — keep runs back-to-back.
- Budget: ~15 s measure per input (decode path ~330 steps at ~30 tok/s dominates; the prefill
  pass is < 1 s + 330 row copies). Whole sweep well under 20 min including loads.

## Size vs the 600-line bar

| piece | est. lines |
| --- | --- |
| `c3_path_parity.hpp` + test + CMake | ~260 |
| engine method + bridge glue | ~95 |
| `c3_main.cpp` (args, validation, run mode, printer) | ~200 |
| docs/CASCADE3.md + prompt README | ~70 |
| 2 committed `.ids` data files | ~70 (mostly ids) |
| **total** | **~695** |

Over the bar if every line lands. The escape hatch (guideline §6) applies: if the diff grows
past ~600 changed lines when implementing, stop at green, push, and name what a follow-up
holds (the likeliest cut: the two chat `.ids` files move to a follow-up ticket and the first PR
measures the 6 files; the chat rows land in the docs section afterwards). Report progress in
`.scratch/` notes each turn.

## Validation plan (per guideline §3/§6, what the PR body lists)

- `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja` + build + `ctest`:
  CPU tests including the new one (expect all green; count reported).
- `python3 tools/check_no_ggml.py --sources` (0 problems).
- Docker CUDA compile (`-Wall -Wextra`), sm_89 and a sm_120 compile-only pass.
- 1-shot GPU: the tool itself on the Ada over the 8 inputs — that run is the ticket's output.
- Not run: RTX 5060 Ti, sm_120 hardware, Metal build, `tools/check` full sweep (skipped per
  the sandbox policy; the fork-check's own steps are covered above).

## Implementation notes (added while implementing)

- **The diff measured 632 lines with everything in one branch** (the chat ids + README + docs
  rows are ~96 of them), so the reviewer's pre-approved split applies: slice 1 = the mode +
  the six `.ids` results (551 lines, PR from `feature/001112-cascade-3-path-parity`); slice 2
  = the two chat prompts + README subsection + the docs table's 8-row extension (PR from
  `feature/001112-cascade-3-chat-prompts`, stacked on slice 1).
- **Run-to-run finding (measured, carrier unidentified):** the decode path's staged rows
  reproduced exactly across all 7 reruns (prose-02 twice, chat-02 five times). The chunked
  prefill's rows repeated within stretches and differed across others: prose-02's two runs
  (one build) differed (flips 9->8, top-2 gaps moved 0.002-0.03, max_abs 3.213 -> 3.532,
  mean_abs unchanged); chat-02's first two runs (same build) were identical end to end;
  after the tree picked up PRs #167/#168 and a rebuild, chat-02's three further runs were
  identical to each other and different from the first two (5 flips, max_abs 3.841,
  mean_abs 0.135). Pool (15.39 GiB) and plan lines identical in every run, so the carrier is
  not the pool size. The earlier "cuBLAS algorithm choice" theory was RETRACTED — three
  identical post-merge runs disproved it. Both runs' flips always sat in the near-tie band.
- Gotcha: `git reset --hard` during branch surgery wiped the uncommitted README + docs edits
  (the chat `.ids` files were safe — they were committed). Commit before restructuring
  branches.
- Gotcha: pushing a NEW branch before proposing it gets the pre-receive hook rejection
  (`pre-receive hook declined`) — propose first; the approval grants the push.
- `tools/test_cascade3_pack_compare.py`'s `PROMPT_NAMES` is a fixed six-item list, so the
  chat files (75/180 ids, outside the 250-350 band) need no test change — the README notes
  why they sit outside it.
- The chat capture used the repo's own renderer (`terminal/serve/frontend.py`'s
  `ChatTemplate.render`, the class `server.py` constructs) — not a hand-written template —
  per the design review.
- Build recipe that worked: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G
  Ninja -DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja` (a stale cache from another task breaks
  the default configure; wipe and pass the venv's ninja explicitly). Docker: the engine dir's
  own `docker/Dockerfile` shows the exact flags (`-DSTRATA_CASCADE3_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=89`); the devel image needs `apt-get install cmake ninja-build`
  at run time.

## Notes for the implementing agent (things the research established)

- The decode path's row readback already exists (`decode_step` with the host-logits tail /
  `c3_gpu_bridge_decode_step_sample` + `c3_gpu_bridge_host_logits`) — do not invent a new one.
- The trunk leaves per-position residuals in `d_x_chunk_` after
  `prefill_chunk(..., need_logits=false)`; the per-position tail must run on-device (there is
  no debug readback for `d_x_chunk_`), which is why D1 exists.
- `prefill_chunk_` (the c3_main wrapper) adds token-range and KV-headroom checks — reuse the
  same guards for the new mode's calls.
- The `.ids` files are whitespace-separated, 16 ids/line, BOS first; the reader is
  whitespace-agnostic. Six full files ~250-350 ids; `-short` variants are the first 64.
- The prompt README documents the tokenizer chain (`nemochonk_tokenizer.py` +
  `cascade3_tokenizer.py`) and the sha256 of the tokenizer.json — the two chat files must
  follow it exactly, including the BOS-1 prepend.
- The branch's docs section (drafter, six server prompts, the divergence table) is the
  narrative source for the docs section this ticket adds; cite it as the motivation, keep the
  new table's numbers strictly from this ticket's runs.
