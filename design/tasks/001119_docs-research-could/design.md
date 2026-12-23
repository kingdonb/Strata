# Design: Could Cascade-3 take an n-gram memory table (PLE / Engram)

## Deliverable

One new file, `docs/CASCADE3_ENGRAM.md` in the Strata fork, target ~250 lines (hard cap 300).
Section plan:

1. **What this asks** (3 lines: the owner's question, the label convention used).
2. **Part 1 — how upstream does it**: 1a PLE (main engine), 1b DeepSeek Engram (`dsv41`),
   1c the ten-line "minimum an engine must do at inference".
3. **Part 2 — Cascade-3 as it is**: what is in the pack (tensor prefixes, config keys checked), the
   shared expert, candidate injection points, residual width 2688.
4. **Part 3 — what bolting one on would take**: inference side (with the size/traffic table),
   training side (honest), what it can/cannot learn, carrying it to a newer model.
5. **Table: upstream PLE vs DeepSeek Engram vs what Cascade-3 would need.**
6. **First experiment** (cheapest, most informative; needs + stop condition).
7. **Open questions.**

Label convention used throughout: `(code: path:Lnn)`, `(card: URL)`, `(paper: URL)`,
`(inference)`. Nothing unlabeled.

## Findings from planning-time reading (use these; verify before writing)

### The PLE path (main engine, Qwen3.8-Flash-Next / Qwen4) — Part 1a sources

- `engine/include/strata/kernels/ngram.hpp` L1-11: "the PLE n-gram hash and the per-layer token
  table". `ngram_rows` is the **host** hash: **16 row indices per token from the last three token
  ids**, 64-bit multiply/xor, no tensor op; the comment cites the source `qwen4exp.cpp` L1092-1124
  ("host-side because ggml has no int64 and no xor"). This answers: n-gram length 3, host-side
  hash, 16 rows/token.
- `engine/include/strata/ngram/ple_reader.hpp` L1-16, L27: the table is **320,001,536 rows of
  90 bytes (IQ4_NL, 26.8 GiB) or 160 bytes (FP8 E4M3, 51.2 GB)**, never held in RAM in the default
  mode; every row comes from an unbuffered 4 KiB read (`platform::DirectFile`); a token needs 16
  rows on 16 different pages; split `issue`/`collect` API so the reads overlap embedding + layer 0.
- `engine/include/strata/core/layer.hpp` L626-630: "THE TABLE IS NOT IN THE PACK —
  `per_layer_token_embd.weight` is 51.2e9 elements (28.8 GB) of IQ4_NL in the ORIGINAL second GGUF
  shard … sixteen 90-byte rows per token is 1440 bytes of traffic". 320M rows / 16 = ~20.0M keys,
  which strongly suggests **one row per (key, injection layer) with 16 injection layers** — the
  implementer must confirm the second axis (and whether a gate/scale/projection sits between the
  row and the residual) from `ngram.hpp`/`ple_table` code and the engine call sites, and mark the
  confirmation in the doc.
- `engine/src/ngram/ple_reader.cpp` L32-38: bounded 8-way set-associative LRU **row cache**
  (~95 MB per 1M rows), plus `engine/include/strata/core/ple_residency.hpp` L65-69 for the
  `--ple-io ram` hand-set policy.
- IO modes: `--ple-io direct` (default) | `ram` (lock whole mapped table) | `mmap` —
  `docs/DETAILS.md` L1319-1323 (probe warns on slow direct reads, `STRATA_PLE_AUTO_MMAP`), setup
  auto-`ram` on rotational disks / when RAM fits (`docs/DETAILS.md` L1658-1660, troubleshooting
  L1720-1724).
- Formats on disk: IQ4_NL (default), Q4_0, Q5_0, Q5_1, Q8_0, FP8 E4M3 (with a scale), BF16
  (`docs/DETAILS.md` L1740-1743; `PleTable::gather_raw_*` variants in
  `engine/include/strata/kernels/ngram.hpp` L208-220). Device-side dequant of raw rows is
  `STRATA_PLE_COMPACT` / `STRATA_PLE_COPY_STREAM` (`docs/DETAILS.md` L2001-2009).
- Table size on disk per model: 28.8 GB IQ4_NL (or 51.2 GB FP8) for the Qwen3.8 shape
  (320,001,536 rows); Qwen4-35B's trunk pack carries `per_layer_token_embd.weight` 11.5 GB IQ4_NL
  read with `--ple-gguf` (`docs/QWEN4_35B.md` L48-52). Table-only GGUF files are accepted
  (`ple_gguf_table_only`, `engine/include/strata/kernels/ngram.hpp` L85-89).

### The Engram path (Hy4-Flash) — the closest local analogue for Part 1b

- `engine/src/ngram/hy4_engram_reader.cpp` L1: "4-Module Native 8-Bit Engram (PLE) Reader for
  Hy4-Flash" — Q8/FP8 rows (FP8 E4M3 LUT at L20-45), a **seed index** + seed rows and an LRU
  (`seed_index_`, `seed_rows_`, `lru_*`, L47-59), plus `engram_token_map_load` (a token map, not a
  pure hash) in `engine/metal/src/hy4flash_gguf/engram.cpp` L45-55.
- `engine/include/strata/hy4flash_gguf/engram_io.hpp` L15-19: `EngramIo::Mmap | Direct` (Direct =
  the same `strata::ngram::PleReader` O_DIRECT path).
- `engine/include/strata/hy4flash_gguf/geometry.hpp` L29-33: `EngramTable` = "one layer's view into
  the merged `per_layer_token_embd.weight` table" with `block_id` and `engram_heads` columns —
  i.e. per-layer rows, multiple heads per layer.
- Size: **67.6 GB `Hy4-Flash-Engram-Q8.strata` streamed from SSD** (`docs/MODELS.md` L283-293;
  `--engram` flag, page-cached on demand — `docs/hy4-flash/README.md` L20-21).

### The DeepSeek Engram path — Part 1b's named target

- The request names `engine/src/dsv41/ds4_engram_io.hpp` and its callers, at **tag v0.2.40**, with
  some files being the third-party "Project Maya" port.
- **This checkout cannot see it today**: the fork is at 0.2.38 (base merged 2026-12-22,
  `docs/FORK.md` L9-19); `git fetch origin --tags` at planning time brought no new tags (newest
  `v0.2.38-wolf.1`); `git ls-remote` on the Helix git proxy hangs — do not use it.
- Plan: at implementation, `git fetch origin --tags` again (the fork may have synced); if `v0.2.40`
  is still absent, read the named files from upstream's GitHub at the tag (raw URLs via web fetch),
  name that source in the doc, and label those statements accordingly. Do not invent file contents.

### Cascade-3 as it is — Part 2 sources (all read; re-verify before publishing)

- Architecture facts: `docs/CASCADE3.md` L52-83 — `nemotron_h`, `NemotronHForCausalLM`; **52
  blocks**, `hybrid_override_pattern` `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`
  (23 Mamba-2, 23 MoE, 6 attention); hidden size **2688**; vocab 131072, untied `lm_head`; MoE:
  128 routed experts, 6/token, **one shared expert, routed 2688→1856→2688, shared 2688→3712→2688**;
  weights BF16 safetensors, 13 shards, 6,243 tensors. The early "M" blocks confirm the user's
  `MEMEM*` start.
- **Tensor name prefixes in the pack** (confirmed in code):
  `engine/src/cascade3/loader/c3_safetensors.hpp` L6-8 — `backbone.layers.N.mixer.*`,
  `backbone.layers.N.norm`, `backbone.embeddings`, `backbone.norm_f`, `lm_head`. No
  `per_layer_token_embd`, no `shortcut`.
- **No engram/ngram/shortcut names in the engine**: grep over `engine/src/cascade3/**` finds no
  `ple_`/`engram`/`shortcut`/`PleTable` identifier (planning-time grep, 2026-12-23; re-run to cite
  fresh). Config keys to enumerate for the doc come from `engine/src/cascade3/c3_config.hpp`.
- Shared expert ≠ a lookup table: it is a per-token FFN (2688→3712→2688, squared-ReLU) applied to
  **every** token's current hidden state — keyed by nothing, holds no per-n-gram memory. That is
  the doc's "why it is not the same thing" argument (inference from the code reading above).
- Injection points for Part 2/3: after `backbone.embeddings`, and before one early and one middle
  block — pick from the pattern string, name the kinds (e.g. an early `E` and a middle `M`/`E`),
  and give the block index; residual width 2688 at every point (one residual stream,
  `docs/CASCADE3.md` L60-61).

### Part 3 sketches (the doc finishes these; numbers are planning-time inference)

- On-disk size table (rows × width 2688):
  - BF16 row = 5,376 B → 1M rows 5.4 GB; 16M rows 85.9 GB; 256M rows 1,374 GB.
  - FP8 (1 B/elem + scale) row ≈ 2,688 B → 1M rows 2.7 GB; 16M rows 42.9 GB; 256M rows 687 GB.
  - Context point: Hy4-Flash's published Engram is 67.6 GB Q8; the Qwen PLE is 28.8 GB IQ4_NL.
- Traffic per token = (rows read per token) × (row bytes), page-rounded to 4 KiB per row with
  O_DIRECT. A few rows/token at 2688-width BF16 is ~10-20 KB/token — a few hundred KB/s at decode
  speed; cheap. This is the doc's "the SSD traffic is not the problem" point (inference from the
  PLE numbers above).
- Engine files that would change (opt-in, off by default): `c3_config.hpp` (a flag +
  config key), `c3_main.cpp` (open the table, plumb rows into the forward), the CPU runtime block
  loop (the add), `gpu/c3_gpu_engine.cu` (a small device add kernel), and the safetensors reader
  is reused as-is for the table file (a table is just another safetensors tensor — `c3_safetensors.hpp`
  already reads BF16/F32 with bounds checks). Rough line estimate to state in the doc:
  ~400-800 lines, gateable to bit-identical when no table is loaded (add is skipped; parity via
  `c3_path_parity`).
- Training side, honestly: rows are learned by backprop through the frozen model from the injection
  layer to the loss. BF16 30B weights ≈ 60 GB — does not fit a 16/20 GB card even for forward-only
  in full precision (the serving engine gets there by quantizing, which training cannot assume);
  `strata-cascade3` has no backward pass. No weight grads and no optimizer states are needed for
  the frozen backbone, but activations from the earliest injection to the loss must be stored;
  smallest realistic setup is a single 80 GB GPU (or 2×48 GB) for a few hours per run, or a
  CPU-RAM trainer at impractical speed (the engine measured 0.11 tok/s CPU on this pack — PR #164 —
  which bounds what CPU training costs). The LoRA difference to state: each example's gradient
  touches only the few rows its n-grams hash to, so the table is sparse — it can be grown, merged
  and swapped while the engine serves.
- Can/cannot learn + carrying: cite what exists (Qwen PLE and Hy4 Engram are **trained with the
  model by their makers** — model cards; Meta "Memory Layers at Scale" trains memory layers;
  kNN-LM is the no-training lookup analogue) and mark post-hoc-training-on-a-frozen-model and
  cross-model row mapping as unproven unless a citation is found. Keys (tokenizer + hash recipe)
  carry to a newer model; rows live in one model's residual space at one layer and do not.

## Decisions

- **One file, no code**: the PR adds only `docs/CASCADE3_ENGRAM.md`; nothing else in the tree moves.
- **Label everything**; label scheme fixed above; "not measured" is the phrase for anything without
  a number.
- **DeepSeek section depends on tag availability** — the fallback (upstream GitHub at the tag) is
  planned, not improvised; if neither is reachable, the doc says so and Part 1.2 is written from
  the Hy4 Engram code (which is present locally) with the gap named. This is a scope fallback, not
  a silent substitution.
- **No GPU, no downloads**: the size table is arithmetic from row width, not from any model file;
  traffic numbers derive from the PLE reader's documented constants.
- **Validation is cheap**: line count < 300, label audit (grep for the markers), link checks for
  cited URLs, `check_no_ggml --sources` (green, no code), docs checks if the repo's check step
  covers new docs; the PR body lists exactly these as run, and "not run: any build, any GPU,
  any model download".

## Learnings for the implementing agent

- `origin` is a Helix git proxy (`http://helix-api.internal:18080/git/…`); it serves the fork.
  `git ls-remote` against it hangs — never use it; `git fetch origin --tags` works.
- `docs/CASCADE3.md` is the authority for Cascade-3 architecture facts (L52-83) and for "what the
  agent who picks this up" needs (L855-881); `docs/FORK.md` L123-142 is the cross-engine rule this
  ticket follows (read upstream's shape, rewrite for Cascade-3 — here: write, don't port).
- The PLE hash's authoritative pointer is inside a code comment (`ngram.hpp` cites
  `qwen4exp.cpp` L1092-1124) — grep comments, not just identifiers.
- The Hy4 "Engram" is *also* stored as `per_layer_token_embd.weight` internally — the two upstream
  features share the table-file shape more than their names suggest; the doc's "in common" section
  almost writes itself from `geometry.hpp` + `layer.hpp`.
- Fork check runs on every PR; docs-only changes still trigger it — run the same cheap steps first.
