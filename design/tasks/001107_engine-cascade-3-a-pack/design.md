# Design: Cascade-3 Pack-vs-Pack Quality Harness (Logits Dump + KL / Top-1 Compare)

## What exists today (codebase findings)

- `strata-cascade3` (`engine/src/cascade3/c3_main.cpp`, ~4.7k lines) serves on two backends. The CPU backend
  (`CpuEngine`, L787+) reads only a `--model-dir` BF16/F32 safetensors checkpoint through `WeightSource`
  (`info()/f32()/bytes()`, L511-553). `--pack` is CUDA-only today: `PackSource` (L1907-2303) already opens a
  `.c3q` pack and dequantizes Q4G32 per tensor (`f32_vec_entry`, `bf16_bytes_entry` via
  `quant::c3_q4g32_dequant_row`), and `main()` dies on `--pack` + `--backend cpu` for serve (L4667-4681).
- The CPU per-token path is `CpuEngine::run_token` (L927): embedding row -> `c3_forward_step` -> `logits_`
  ([131072] FP32) plus a non-finite gate. Routed experts stream through `ExpertCache::ensure` (L590-617), which
  reads each pair via `WeightSource::f32` — so a pack branch in `WeightSource` feeds the expert reads
  automatically, with the existing LRU cache doing its usual job.
- Parity tokens files are whitespace-separated ids, read with `in >> v` (L2703-2707, L4333-4343). A token id file
  from any text works as-is.
- The synthetic test model the other ctests use: `c3_e2e_test.cpp` builds the real config in code (52 blocks,
  width 2688, seeded weights), with the one synthetic width vocab=256 (L395-415); fresh-state reruns are bitwise
  identical (L452-457). That is the model the dump-writer ctest must use.
- `.github/workflows/fork-check.yml` runs cleanroom, pytest over 8 named files, and a CPU cmake build + ctest of
  `engine/src/cascade3` (timeout 600). numpy is in `terminal/requirements.txt`, so CI has it.
- The repo tokenizer is `terminal/tools/nemochonk_tokenizer.py` (`load_hf(tokenizer.json)`); the same tokenizer
  `terminal/tools/cascade3_tokenizer.py` targets (PRE="nemochonk", 131072-vocab byte-level BPE). It needs the HF
  `tokenizer.json` only at authoring time.

## Decision 1 — dump payload: full FP16 rows (not top-256 + LSE)

Each position writes the whole 131072-wide logits row as IEEE FP16 little-endian: 256 KiB/row, so 2,000 positions
≈ 500 MiB + a 256-byte header < 1 GiB (2x margin). Chosen over "top 256 ids and values plus the log-sum-exp of
the rest":

- KL and top-1 come out exact, with no tail-lumping approximation to define and defend. With top-256 the two
  packs' top-k sets differ, so the metric needs union-of-tops bookkeeping and a lumped-bucket convention every
  reviewer would have to re-derive.
- Any later metric (entropy, a specific token's rank, per-position export) computes from the same dump without
  re-running a 30B model on the CPU.
- The determinism check (KL == 0) is byte-identical rows — the strongest possible form of "KL exactly 0".
- FP16 precision is enough: both dumps quantize on the same grid, so a pack-quality KL (typically >> 1e-3) sits
  far above FP16 rounding noise; near-ties can only quantize to equal values, which slightly understates KL —
  documented, not hidden.

The writer converts FP32 -> FP16 round-to-nearest-even and refuses a row whose FP16 encoding is non-finite (real
logits sit near ±30; FP16 overflows at 65504, so this is a guard, not a real case). `run_token`'s existing
non-finite gate already stops the run before a NaN row reaches the writer.

## Decision 2 — dump file format (`.c3logits`)

A 256-byte little-endian header, then `rows * vocab * 2` bytes of FP16 rows in token-file order:

| offset | size | field |
| --- | --- | --- |
| 0 | 4 | magic `C3LD` |
| 4 | 2 | format version (= 1) |
| 6 | 2 | header size (= 256) |
| 8 | 4 | vocab size (uint32) |
| 12 | 4 | dtype code (1 = IEEE FP16 LE rows) |
| 16 | 8 | row count (uint64) |
| 24 | 8 | row bytes (= vocab * 2) |
| 32 | 32 | sha256 of the token file's raw bytes |
| 64 | 8 | backend tag, NUL-padded ("cpu" / "cuda" / "metal") |
| 72 | 8 | engine version string, NUL-padded (what `--version` prints) |
| 80 | 8 | reserved (0) — no timestamp: two runs of the same weights and token file must come out byte-identical files, which is what a comparison's `cmp` / `sha256sum` pass wants |
| 88 | 8 | reserved (0) |
| 96 | 160 | provenance ASCII, NUL-padded, truncated: `source=<weight source>;tokens=<token file>` |

The row count is known before compute (the token file is read first), so the header is complete up front.
Readers validate magic, version, dtype, and `file size == 256 + rows*row_bytes`, and refuse short/truncated files
with a one-line reason. The sha256 gates exactly what the ticket asks: dumps whose token files differ are
refused, and byte-identical token files are required (a reformatted copy of the same ids counts as different —
conservative and deliberate).

## Decision 3 — the mode and teacher forcing

`--logits-dump FILE` is its own mode, mutually exclusive with `--serve`, `--plan-only`, `--prefill-parity` and
`--graphs-parity`; it requires a weight source (`--pack` or `--model-dir`) and `--parity-tokens-file`. It reads
all ids from the token file (no count argument; positions = the file's id count), then feeds them one at a time:
row i is the logits row produced by feeding tokens[i] (the distribution for tokens[i+1]). The engine never
injects a BOS and never feeds its own pick — the token file is consumed verbatim.

The dump run is a fresh, stateless path: slot 0, fresh Mamba-2/attention state, no prefix-cache restore, no
sampling. A new public `CpuEngine::run_dump_tokens(tokens, row_sink, err)` drives `run_token` directly and calls
the sink per row; a `run_dump_cpu(a, cfg)` in `c3_main.cpp` wires parse -> load -> run -> close. Serve paths stay
untouched (no flag -> no change; `main()` keeps refusing `--pack` + `--backend cpu` for serve). It logs one line
to stderr: `[c3] dump: N tokens in S s (T tok/s)` (plus the usual load-time line).

## Decision 4 — the CPU backend reads the .c3q pack (dump mode only)

`WeightSource` gains a pack branch — `open_pack(path)` (wrapping the existing `PackSource`), with
`info()/f32()/bytes()` dispatching on it:

- `info()`: a fabricated shape/dtype view from the pack entry (`rows x cols`; FP32/BF16 map to the reader's
  types). Single-threaded load, so a scratch member is fine.
- `f32()`: `PackSource::f32_vec_entry` (exists; dequantizes Q4G32 rows on the fly). This is exactly what
  `ExpertCache::ensure` calls per expert pair, so the streamed experts just work with the existing LRU.
- `bytes()`: the tensor's raw stored bytes — the embedding table stays as bits, exactly as on the checkpoint road.

Gates: trunk tensors must be FP32/BF16 stored (a Q4G32-stored trunk is refused on CPU with a clear line; the real
pack is `--keep-bf16-trunk`), routed experts may be Q4G32 (that is the point of the pack). The up-front expert
validation loop (header-only, no reads) runs against the pack's table. Estimated ~60-80 lines in `c3_main.cpp`.

## Decision 5 — CUDA road: deliberately left out

`GpuEngine::decode_step(slot, token, out, stream, need_logits, want_logits_host=true)` already stages the full
logits row to `host_logits()`, so a CUDA dump is ~60-80 lines. It stays out of this ticket: the budget goes to
the CPU contract (the required backend), and a second backend's dump should earn trust with its own real-card
determinism smoke before it is used. A follow-up ticket adds it; the format already carries the backend tag, and
the compare tool refuses mixed-backend pairs either way. This is the ticket's "if not, leave it and say so".

## Decision 6 — the compare tool (`tools/cascade3_pack_compare.py`)

`python3 tools/cascade3_pack_compare.py BASE.c3logits CAND.c3logits [--json]`, numpy, all math in float64, rows
streamed one at a time (memory stays flat even at 2,000 x 131072):

- Refusals (exit 1): magic/version/dtype mismatch, different vocab, different row counts, different token-file
  sha256, different backend tag, truncated file (size check). Usage/IO errors exit 2; a clean compare exits 0
  whatever the KL is.
- Per position: p = softmax(BASE row), q = softmax(CAND row) via stable log-softmax in float64;
  KL_i = Σ p·(log p − log q) — KL(baseline -> candidate). Widening to float64 on read (never subtracting in
  FP16) keeps log-softmax finite, so there is no 0·(−inf) hazard.
- Reported: positions compared, mean KL, p99 KL (`np.percentile(..., 99)`, linear interpolation), max KL and its
  position, top-1 agreement in percent (argmax, ties to the lower id — the engine's own greedy tie-break), and
  the 5 worst positions (position, KL, both top-1 ids).
- Default output is a fixed-width table; `--json` prints one JSON object with the same fields plus both headers'
  metadata, for piping into the quant tickets' notes.

## Decision 7 — the prompt set (`tools/cascade3_prompts/`)

Six pairs: `prose-01/02`, `code-01/02`, `json-01/02`, each a `.txt` (the text) and an `.ids` (whitespace-
separated ids, wrapped 16 per line — the parity reader is whitespace-agnostic, and wrapping keeps the data diff
small), ~300 ids per file (250-350) with BOS (id 1) prepended at authoring time. The text is written fresh for
this repo (two original expository passages; two original code snippets with a few sentences of prose around
them; two original tool-call / JSON transcripts) — no copied benchmark text.

Authoring: ids come from `terminal/tools/nemochonk_tokenizer.py` (`load_hf(<HF tokenizer.json>)` + encode, BOS 1
prepended), with a decode round-trip check (decode(ids) == the text) enforced while authoring. The directory's
README records the exact commands and the tokenizer.json's sha256, so the ids are reproducible without a
committed generator script (house rule: sample data is written directly, not generated).

## Tests

- `tools/test_cascade3_pack_compare.py` (pytest, no GPU, no model, no network): builds synthetic dumps with a
  small vocab (the header carries vocab, so 16-wide rows are legal) whose logits are FP16-exact values chosen so
  the KL is analytically known; asserts the tool reproduces that KL to 1e-5, identical dumps give KL 0 and 100%
  top-1, a pair with a different token-file sha256 is refused (exit 1 + message), and the table and JSON agree.
  Plus a cheap sanity block on the committed prompt files: parse as ints, 250-350 ids, in [0, 131072), the
  `.txt` exists.
- `engine/src/cascade3/c3_logits_dump_test.cpp` (ctest, CPU, the e2e's synthetic model — real 52-block config,
  width 2688, vocab 256, seeded weights): SHA-256 known vectors; FP16 RNE known values; writes a dump of ~6
  tokens through `c3_forward_step` and checks the header fields, row round-trip against the live FP32 logits at
  FP16 precision, byte-identical reruns (determinism), and the reader's truncated-file refusal. Registered in
  `engine/src/cascade3/CMakeLists.txt` with a timeout, following the file's standalone-test pattern.

## Size and slicing (guideline §6)

Estimated code+test diff: dump header ~280, `c3_main.cpp` ~200, ctest ~240, CMakeLists ~12, compare tool ~220,
pytest ~170, fork-check 1 ≈ ~1,100 lines — over the 600-line guideline even lean (the prompt data files add
~150 more). Implementation proceeds in green slices (engine side first, tool side second); before opening the
PR, measure `git diff --stat` and decide: one PR with the deviation said plainly in its body, or two PRs from
this ticket (slice 1 engine+ctest ≈ 540; slice 2 tool+tests+prompts+docs+CI ≈ 450). The choice is surfaced at
spec review (requirements.md, Open Questions) rather than decided mid-flight.

## Implementation notes (slice 1, written during the work)

- **`PackSource` lived inside `#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)`** — a CPU-only build had no
  pack reader at all. Hoisted it (plus the `quant/c3_q4g32.hpp` include) out of the guard, right after
  `WeightSource`, so every build compiles the pack road and fork-check's CPU build covers it. The moved text
  is byte-identical to the original (~411 lines of pure motion; git's --stat double-counts it — the honest
  c3_main number is ~245 net new lines + the move).
- **The pack stores exact tensors flat**: the checkpoint's `[6144, 1, 4]` conv1d weight is the pack's flat
  `[24576]`. `PackSource::shape_ok` already documented the rule (a flat entry matches any layout with the
  same element count — same bytes, same order); `want_shape` now carries the same fallback so the CPU load
  path takes the pack's flat form. Without it the first real-pack load died on conv1d.
- **No timestamp in the header** (field 80 became reserved 0): the first ctest rerun crossed a second
  boundary and the byte-identical check failed on the header alone. The rows were always identical; the
  timestamp was the only non-deterministic byte in the file.
- **SHA-256 gotchas, for the next person**: message words, digest words and the 64-bit length field are
  all big-endian (FIPS 180-4) — the header's LE helpers must not be reused there. The empty-string vector
  passes with a wrong length encoding (length 0 is LE/BE-identical), so the multi-byte vectors are what
  actually pin the padding; they caught the bug.
- **Cache-size measurement surprised**: `--expert-cache-mb 32768` was SLOWER than the default 4096 on the
  20-token dump (0.07 vs 0.11 tok/s, i5-13500, same sandbox, run second so its page cache was warmer).
  A teacher-forced dump of spread ids barely reuses experts within 20 tokens, so the bigger LRU buys
  nothing while its 32 GB of anon memory fights the 20 GB pack's page cache. Keep the default; re-measure
  on longer dumps if slice 2's prompt set changes the reuse picture.

## Validation results (slice 1, the Helix sandbox, i5-13500, CPU backend)

- Build + full ctest 15/15 (including the new `c3_logits_dump_test`); `tools/check_no_ggml.py --sources`
  0 problems; Docker CUDA compile (sm_89, Release, `-Wall -Wextra`) exit 0 — the one warning is pre-existing
  in untouched `runtime/c3_forward.hpp:168`.
- The real pack `cascade3-q4g32-bf16trunk.c3q` (20,948,321,024 bytes) verified against
  `7078e81d…d6b09`; weights load in ~19 s.
- Determinism: two independent 64-token dumps (`--parity-tokens-file .scratch/dump-toks-64.ids`,
  `--backend cpu`, default cache) are byte-identical — `cmp` clean, both files sha256
  `1029ea61a53d3ad5ee30e4fc8cd14a5884fdc4a372cfedf6ed9c9c251c8078f3`.
- tok/s over the first 20 tokens: **0.11** at `--expert-cache-mb 4096` (176.5 s), **0.07** at 32768
  (293.4 s); the 64-token pair at 4096: 0.12 tok/s (550.5 s / 546.4 s). At 0.12 tok/s a 300-token prompt
  dump is ~42 min — slice 2's prompt set should expect that per pack on this sandbox.
- "The capital of France is" top-1 id: not run — its ids are not in this fresh sandbox (no tokenizer
  checkout, no earlier parity run to reuse).

## Risks

- **CPU tok/s on the real pack is unknown** (the lm_head alone is a 1.4 GB GEMV per token; the trunk is ~6 GB
  resident + streamed experts). A 300-token dump may take minutes to ~an hour. `timeout`-wrap every run, record
  tok/s, and if a 300-token dump is impractical, report the number and size down — the ticket asks for tok/s
  exactly so the next tickets can pick prompt lengths.
- **RAM** ≈ 12-13 GiB on the real pack (trunk ~6 + embed 0.7 + lm_head 1.4 + expert LRU 4, default
  `--expert-cache-mb 4096`); the sandbox has 62 GiB, so no change is needed.
- **The 19.51 GiB pack** must be re-fetched into this fresh sandbox (Helix filestore, or HF
  `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`; sha256 `7078e81d…d6b09` from docs/CASCADE3.md) and
  kept under `.scratch/`, never committed.
- **The HF tokenizer.json** needs network or the filestore at authoring time only; tests never need it.
- **Shared engine code changes** must still compile in the CUDA build (Docker
  `nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-Wall -Wextra`, `-DCMAKE_CUDA_ARCHITECTURES=89`) — compile only, no
  run on hardware. The Metal build is the reviewer's Mac job; nothing under `metal/` is touched.
