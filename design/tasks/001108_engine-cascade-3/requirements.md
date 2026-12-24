# Requirements: Cascade-3 --align-experts: drop the header record and prove the old reader

## Background

Branch `c3-quantize-align-experts` (tip `b3a4ef796`, seven commits on main `f0a607099`) already carries the CPU half of `c3_quantize --align-experts N`: the option (default 0 = today's layout, byte for byte), its validation, a ctest that quantizes a small synthetic pack both ways and compares every tensor's bytes and the logits, a 1 GiB dry run that takes the layout loop past 4 GiB, and the docs section. It was reviewed by a second engineer and passes 22/22 ctest on an Apple M2 (Release, Metal on).

The branch writes the alignment N into 4 of the 8 reserved header bytes (`expert_align`, `engine/src/cascade3/quant/c3_q4g32.hpp`). Every engine released so far parses the header strictly and refuses a pack whose reserved bytes are not zero, so an aligned pack would not load on them — although they read every offset from the entry table and need nothing else from the header. The reviewer ruled (2026-12-23): **drop the header record**. That changes the branch, and the rest of the ticket proves the result: the old reader loads an aligned pack, the real 19.51 GiB pack quantizes both ways with the expected padding, one 64-token greedy GPU run from each pack produces identical token lists, both CUDA targets compile, and the docs say what is now true.

Repo: **kingdonb/Strata fork only** (`origin` inside Helix). Never push or open a PR against upstream Niko1221/Strata. PR title starts with `[Engine]`. Cleanroom: zero ggml / llama.cpp / copied codebooks (`python3 tools/check_no_ggml.py --sources`). One feature, under 600 changed lines. **No edits under `engine/src/cascade3/metal/`.**

## User stories

1. As the pack publisher, I can build a `--align-experts 16384` pack that every engine released so far still loads, so page alignment costs nothing in compatibility.
2. As the Metal engine follow-up (not this ticket), I get routed experts whose first tensor starts on a 16 KiB page boundary, so the no-copy per-expert buffers can map cleanly.
3. As the reviewer, I see exact commands, machines and results in the PR body — old-reader load, real-pack sizes and padding, the offset audit, the greedy sha256 parity, both CUDA compiles — with everything not run listed under "Not run".

## Acceptance criteria

1. **Header record dropped.** `git diff main -- engine/src/cascade3/quant/c3_q4g32.hpp` shows at most the round-up helper and the validity rule (plus `kC3Q4ExpertAlignMax`), or nothing if they moved into `c3_quantize.cpp`. The struct field `expert_align`, the `c3_q4g32_pack_header_append` second argument, the parser's expert_align check and error text, and the format-comment block are back to main's bytes (8 reserved zero bytes, message "the 8 reserved header bytes are not zero").
2. **Unit test reverted.** `engine/src/cascade3/quant/c3_q4g32_test.cpp` is identical to main (`b[16] = 1` is the reserved check again).
3. **Align test updated.** `c3_quantize_align_test.cpp` drops its header checks and gains one: the first 24 header bytes of the aligned pack equal the plain pack's. All other checks stay (pinned default-layout digests, `--align-experts 0` == default, every routed expert's first tensor offset % 16384 == 0, other tensors keep the 16-byte layout, padding is zero bytes, nothing follows the last tensor, equal tensor bytes, bit-identical CPU logits, the flag's refusals).
4. **Tool unchanged but for the header call.** `c3_quantize` keeps `--align-experts` parsing (0 or a power of two from 16 to 1,073,741,824) and keeps printing the alignment, the aligned-expert count and the padding bytes in its summary.
5. **ctest green.** The sandbox CPU build's ctest passes with the changed tests (`c3_q4g32_test`, `c3_quantize_align_test`, the 1 GiB dry run).
6. **Old reader takes it.** `strata-cascade3` built from tag `v0.2.38-mbp.rtx.1` (or, if that build hits unrelated trouble, current main tip `f0a607099` — the same strict reader) loads an aligned pack: run over the real aligned pack with a bounded ≤ 2-token `--logits-dump` (or `--serve` + `GEN 2 temperature=0`) and record the load/compute output. Optionally also point `c3_quantize_align_test <c3_quantize> <tag-binary>` at the tag binary (its optional second argument) — record what happened either way.
7. **Real pack, both ways.** On the sandbox (RTX 4000 SFF Ada 20 GB), free disk checked first: quantize the BF16 shards twice with `--keep-bf16-trunk`, once without and once with `--align-experts 16384`. Report both sizes in bytes, the padding the tool printed, and that `size(align) − size(plain)` equals it. A few lines of Python over the offset table check every routed expert's `up_proj` offset % 16384 == 0 (2,944 experts, 5,888 expert tensors). Only the two packs made here are deleted afterwards.
8. **GPU token parity.** One 64-token greedy run (temperature 0, same prompt ids, same seed handling) from each pack on the GPU, same build: the sha256 of the two 64-token lists must be equal. If they differ, stop and report — do not explain it away.
9. **Both CUDA compiles.** sm_89 and sm_120 compile clean (`-Wall -Wextra`) in the `nvidia/cuda:13.0.2-devel-ubuntu24.04` Docker recipe.
10. **Docs true.** `docs/CASCADE3.md`'s `--align-experts` section no longer says the header records the alignment; it says the header keeps 8 zero reserved bytes, cites the old-reader proof (command + machine), gives the real sizes with the machine, and still says the Metal reader does not use the alignment yet.
11. **PR clean.** Rebased onto main (named commit in the body); `[Engine]` title; body lists the old-reader proof and the real-pack/GPU/CUDA results with exact commands, machine and counts; a "Not run" list (Metal build, sm_120 on hardware, anything else); cleanroom 0 problems; `terminal/data/settings-register.json` untouched.

## Out of scope

- The Metal reader using the alignment (follow-up ticket, owned by the reviewer).
- Any change to the default (0) or to which tensors get aligned (routed experts only).
- Publishing a pack or changing the shipped pack.
- Wiring the tag-built binary into ctest (the old-reader proof stays a manual run).

## Open Questions

- The BF16 shards (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, ~54.71 GiB) could not be located on this sandbox's disk this session (the terminal tool was down throughout planning). If they are not already on disk, step 7 needs a ~55 GiB download plus ~41 GiB for the two new packs — is that authorized, or should the ticket stop at the CPU work and wait?
