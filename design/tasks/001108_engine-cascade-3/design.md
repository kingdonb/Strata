# Design: Cascade-3 --align-experts: drop the header record and prove the old reader

## Where the work goes

Continue branch `c3-quantize-align-experts` (tip `b3a4ef796`), rebase onto main before the PR. The seven existing commits stay; this ticket edits them forward (no history rewrite — the branch is unmerged work; add new commits on top). Files touched: `engine/src/cascade3/quant/c3_q4g32.hpp`, `engine/src/cascade3/quant/c3_q4g32_test.cpp`, `engine/src/cascade3/quant/c3_quantize_align_test.cpp`, `engine/src/cascade3/quant/c3_quantize.cpp`, `docs/CASCADE3.md`. Nothing under `engine/src/cascade3/metal/`.

## Format facts the design rests on

- `.c3q` v1 layout (main, `c3_q4g32.hpp`): 24-byte header — magic `'C3Q4'`, version 1, n_tensors, group_size 32, **8 reserved zero bytes**; then 160-byte entries (name[128], rows, cols, `data_offset` u64, `data_bytes` u64, dtype u8, 7 pad zeros); then tensor bytes back to back, every tensor start 16-byte aligned.
- Every reader takes every offset from the table: `c3_main.cpp` `PackSource::open()` and `metal/c3_metal_engine.cpp` both call `c3_q4g32_pack_header_parse` and then trust `data_offset`/`data_bytes`. The header's reserved bytes carry no information a reader needs.
- Main's parser refuses non-zero reserved bytes ("the 8 reserved header bytes are not zero (a file from a newer writer?)"). That is why the branch's `expert_align` in bytes 16..19 makes an aligned pack unloadable on every released engine.
- The alignment is derivable per expert from the table itself (`data_offset % N`), so the record was redundant as well as breaking.

## Key decisions

### 1. Drop the header record (reviewer's ruling, 2026-12-23)

Chosen shape: **keep the two helpers in the shared header, revert everything else to main's bytes.**

- In `c3_q4g32.hpp`: remove `expert_align` from `C3Q4PackHeader`, restore the two-argument `c3_q4g32_pack_header_append` (bytes 16..23 zero), restore the parser's `load_u64_le(data + 16)` reserved check and main's error text, and restore main's format-comment wording. Keep `kC3Q4ExpertAlignMax`, `c3_q4g32_expert_align_ok`, `c3_q4g32_align_up` as additive inline functions (the flag parser in `c3_quantize.cpp` and the align test use them). Additive inline free functions are safe for the Metal and CUDA translation units that include this header; the *parse* is what must go back, and it goes back exactly.
- Accepted alternative if this leaves the header awkward: move both helpers into `c3_quantize.cpp` (header diff vs main becomes empty; the align test hardcodes its expected offsets). Pick one shape, say which in the PR.
- `c3_q4g32_test.cpp`: restore main's version wholesale (`git checkout main -- engine/src/cascade3/quant/c3_q4g32_test.cpp`).
- `c3_quantize.cpp`: only the header-append call loses its second argument. The layout loop (expert key = `name.substr(0, rfind('.', rfind("_proj.weight")))` → `...experts.N`; the first tensor of each expert, its `up_proj`, is aligned; `down_proj` follows on the usual 16 bytes), the 4 KiB-chunk zero-pad writer, the flag parsing, and the summary printf (alignment / aligned experts / padding bytes) all stay as the branch has them.

### 2. Align test

Replace the header-record checks with one: the first 24 bytes of the aligned pack equal the plain pack's (memcmp). Everything else the branch's test checks stays. The test's optional second argument (`<strata-cascade3>`) is kept — see decision 4's optional leg.

### 3. Old-reader proof (manual, not ctest)

Build `strata-cascade3` from tag `v0.2.38-mbp.rtx.1` (= `5edcdb0b6`; its reader is the strict 8-reserved-bytes one) CPU-only on the host:

```
git worktree add .scratch/old-tree v0.2.38-mbp.rtx.1
.venv/bin/cmake -S .scratch/old-tree/engine/src/cascade3 -B .scratch/build-old -G Ninja -DCMAKE_BUILD_TYPE=Release
.venv/bin/cmake --build .scratch/build-old --target strata-cascade3 -j
```

Then two bounded runs against the aligned real pack (built in decision 4):

- `LD_LIBRARY_PATH=... timeout 600 .scratch/build-old/strata-cascade3/strata-cascade3 --logits-dump .scratch/old.c3logits --pack .scratch/pack-align.c3q --parity-tokens-file <2-ids file> --backend cpu`
- fallback/equivalent: `--serve --pack .scratch/pack-align.c3q --backend cpu` + stdin `GEN 2 temperature=0 <2 ids>`, then QUIT.

Both load the pack through the tag's strict parser and compute. Record exit status and the load lines. Optional bonus leg: `c3_quantize_align_test <new c3_quantize> <tag strata-cascade3>` — the test's own "engine binary's reader" section then exercises the tag reader on the synthetic aligned pack; if the older binary misses a newer expectation, record why and drop the leg (the real-pack leg is the requirement).

### 4. Real pack, both ways (sandbox, GPU shared)

Prerequisites, in order: `df -h` (need ≈ 41 GiB free for two ~19.5–19.55 GiB packs; the BF16 shards ~54.71 GiB must already be on disk — locate them first, e.g. from the 2026-12-23 smaller-experts session's leftovers; if absent, stop and ask); `nvidia-smi` empty before GPU steps (if held, wait 5 min × 6, never kill).

```
c3_quantize <model-dir> --keep-bf16-trunk --out .scratch/pack-plain.c3q
c3_quantize <model-dir> --keep-bf16-trunk --align-experts 16384 --out .scratch/pack-align.c3q
```

Run both with output logged under `.scratch/` (they are long; start them in the background and poll the log). Expected: plain = 20,948,321,024 B (the shipped pack's exact size, sha256 `7078e81d…d6b09` is the reference — a fresh plain quantize is expected to match it byte for byte; record the sha, don't gate on it), align = plain + printed padding. The tool prints `expert alignment: 16384 B: 2944 routed experts …, X B of zero padding added`; check `size(align) − size(plain) == X`.

Offset audit (read-only Python, stdlib only): parse the 24-byte header and the 160-byte-entry table; for every entry whose name matches `.mixer.experts.<N>.up_proj.weight`, assert `data_offset % 16384 == 0` (2,944 such entries); also report the total count of routed-expert tensors (5,888) and the max padding gap. Keep the script under `.scratch/`.

Delete afterwards: only `.scratch/pack-plain.c3q` and `.scratch/pack-align.c3q` (after step 5).

### 5. GPU token parity

Build the current tree with CUDA (sm_89) per the ENVIRONMENT.md Docker recipe, copy the binary plus `libcudart.so.13*`, `libcublas.so.13*`, `libcublasLt.so.13*`, `libstdc++.so.6*` into `.scratch/cudalibs/`, and run it directly on the host (rootless Docker has no `--gpus`):

```
LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 1200 .scratch/build-c3cuda/strata-cascade3/strata-cascade3 \
  --serve --pack <pack> --backend cuda --ctx 4096
```

stdin per pack: `GEN 64 temperature=0 seed=77 <ids from tools/cascade3_prompts/prose-01-short.ids>`, then `QUIT`. Greedy (`temperature <= 0`) is the on-card argmax with no RNG, so layout-only byte moves must not change it. Capture the generated token ids from the response lines, sha256 the 64-id list per pack, compare. Any mismatch: stop, report, no explanation. Keep each model loaded only while measuring; free VRAM after.

### 6. CUDA compiles

The ENVIRONMENT.md recipe twice, identical but for the architecture flag — `-DCMAKE_CUDA_ARCHITECTURES=89` (local parity card) and `=120` (Blackwell release builds). The shared header is included by the CUDA sources (`c3_q4g32_cuda.cu`/`.cuh`), and no CUDA compile has run on this branch yet, so this is the check that the post-revert header still builds on the GPU side.

### 7. Docs

`docs/CASCADE3.md`'s "Page-aligned routed experts" section (2026-12-23): replace the "the header records the alignment, so an engine built before the flag refuses such a pack" sentence with the truth (header stays 8 zero reserved bytes; an engine from before the flag loads the pack — cite the proof's command and machine); replace the arithmetic-only cost line with the measured sizes and padding plus the machine; keep "The Metal reader does not use the alignment yet."

## Expected numbers (arithmetic; measure and replace)

- One Q4G32 expert = 5,612,544 B = 342 × 16 KiB + 9,216 B, so an expert following another pads 7,168 B; 2,944 experts → ≈ 20 MiB padding (hard cap 2,944 × 16 KiB < 46 MiB).
- Plain pack 20,948,321,024 B; aligned pack ≈ +20 MiB.

## Notes for the implementer (learned from the code)

- The GEN line: `GEN <max_new> [key=value …] <ids…>` (`serve/c3_serve_proto.hpp`, `c3_parse_gen`); greedy is `temperature <= 0` (no RNG draw); EOS ids are 2 and 11 — if the run stops early on EOS, compare the lists actually produced and record the count.
- The writer pads in ≤ 4 KiB chunks of zeros; nothing follows the last tensor.
- The align test pins the default-layout sha256s against the pre-flag quantizer — after the header revert the default layout is again byte-identical to main's writer, so those pins stay green.
- `expert_align` must not survive anywhere outside `c3_quantize.cpp` (and the kept helpers): `grep -rn expert_align engine/src/cascade3` is the Done-check.
- Validation scope for this ticket (per project policy): standalone CMake + CTest, `python3 tools/check_no_ggml.py --sources`, Docker CUDA compiles, the bounded GPU runs. Skip `tools/check --only py-tests` locally (the fork check runs it on CI).
- Discipline: `/bin/sh` (no bashisms), `timeout` on every binary/GPU run, scratch under `.scratch/` only, delete only files this ticket made, never regenerate `terminal/data/settings-register.json`.

## Risks

- **Disk room** for two ~19.5 GiB packs (open question).
- **GPU contention** on the shared RTX 4000 — wait-and-recheck policy, never kill.
- **Old-binary version skew** in the align test's optional tag-binary leg — drop the leg, keep the real-pack leg.
- **A sha256 mismatch in step 5** — by design that halts the ticket and reports; it would mean layout affects numerics, which nothing in the design predicts.

## Implementation notes (2026-12-24, written during the run)

- **The old-reader proof could not use the tag binary on CPU.** `5edcdb0b6`'s CPU binary predates `--logits-dump` (verbatim: `unknown argument '--logits-dump'`; `--serve --pack … --backend cpu` → `--pack needs the GPU engine (cmake -DSTRATA_CASCADE3_CUDA=ON)…`) — at v0.2.38 a pack is only servable by a CUDA/Metal build. The spec's allowed alternative, **main before the branch (`f0a607099`)**, carries the same strict 8-reserved-bytes parser AND the CPU pack road; the proof ran there: align test with that binary as argv[2] → 258 checks / 0 failures, direct `--logits-dump` runs on both snatched packs stop at the first tensor's wrong shape with no header/table complaint. Evidence: `.scratch/old-reader-proof.txt`.
- **Snatching the align test's packs:** the test deletes its temp dir at exit, so a background watcher loop (`while … cp …/bf16-trunk-aligned.c3q …; sleep 0.1`) with `TMPDIR=.scratch/oldproof` captures both packs mid-run for direct engine runs. Zero test changes needed.
- **`.venv/bin` is not on PATH**: plain `cmake -G Ninja` fails (`CMAKE_MAKE_PROGRAM is not set`); always pass `-DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja` (venv ships ninja 1.13.2, cmake 4.3/4.4).
- **The Strata code repo's commit-msg hook demands conventional commits** (`type(scope): …`) — the branch's historical `[Engine] …` subjects are rejected going forward. PR titles still need the `[Engine]` area prefix (that is a fork-check rule, not the hook).
- **Docker images are not cached** on this sandbox; the first `nvidia/cuda:13.0.2-devel-ubuntu24.04` build includes the pull plus an in-container apt install (cmake, ninja-build) — budget ~10 min for the first build, less after.
- **Sandbox disk**: 98 GiB free (95% used), no model weights anywhere; this is why the real-pack steps were ruled "Not run" and pass to the reviewer.
- The align test's engine-open check drives the engine's `--logits-dump` road and asserts the failure names the first wrong-shaped tensor with **no** "header"/"tensor entry" wording — that design is what makes the same test double as the old-reader proof when argv[2] is an older engine that has the flag.
