# Requirements: Cascade-3 Q8G32 Trunk Quantization, Pack Side Only

## Background

Cascade-3's shipped pack (`cascade3-q4g32-bf16trunk.c3q`, 20,948,321,024 bytes = 19.51 GiB) keeps
the trunk and lm_head as BF16: 118 tensors, 4,388,536,320 bytes (4.09 GiB) — the embedding table,
lm_head, the 23 Mamba-2 in/out projections, the 6 attention q/k/v/o, and the 23 shared experts'
up/down (per `c3_memory_plan.hpp`; the routed experts are already Q4G32, the exact tensors FP32).

This ticket adds an 8-bit group-32 format (**Q8G32**: 2-byte FP16 scale + 32 symmetric int8 =
34 bytes per group of 32 weights = 8.50 bits per weight) for those trunk tensors, on the **pack
side only** — no GPU code here. The CUDA loader and kernels are the next ticket and start only
after the owner has read this ticket's quality numbers. How much speed a smaller trunk buys is
**not measured** and this ticket claims nothing about it. It answers one question: **what does
Q8G32 on the trunk cost in output quality?**

Work starts from branch `spike/cascade3-q8g32-quant` (commit `21f52ba63`): `c3_q8g32.hpp` and
`c3_q8g32_test.cpp` (3/3 CPU ctest on the spike) come over to `main`; `c3_q8g32_cuda.{cu,cuh}`
stay on the spike.

**Dependency:** the pack-compare harness ticket ("[Engine] Cascade-3: a pack-vs-pack quality
harness") must be merged first. State at spec time: the dump writer (slice 1,
`--logits-dump`, PR #164) **is** on `main`; the compare tool, fixed prompt set and docs section
(slice 2, spec task 001111) are **not merged yet**. The quality numbers below need slice 2.

## User stories

1. As a quant-ticket author, I run `c3_quantize <model-dir> --q8-trunk` and get a `.c3q` pack
   whose 2-D trunk tensors and lm_head are Q8G32, with the per-dtype summary and the worst-10
   per-tensor relative-RMS reconstruction errors printed — so the PR can report what the format
   costs in bytes and in reconstruction error.
2. As a v1 pack user, nothing changes for me: today's packs load exactly as before on every
   backend, and a pack carrying a dtype my build does not know is refused with a clear one-line
   message, never misread.
3. As the next ticket's (CUDA loader) author, I have the format header, its tested constants and
   its scalar spec on `main`, so the CUDA kernels transcribe a format the CPU side already
   proved, and the pack table already carries the dtype tag.
4. As a reviewer, I can see, on a fixed prompt set with the compare harness, how far the
   Q8G32-trunk pack's CPU logits moved from the v1 pack's (mean / p99 / max KL, top-1 agreement),
   per prompt file and overall — the number that decides whether the CUDA ticket proceeds.

## Acceptance criteria (Done when — the contract)

These lines are the contract. If one cannot be met, the PR says so and leaves it unticked; it is
not reworded.

- [ ] ctest: Q8G32 round trip; a mixed pack loads on the CPU path; a v1 pack loads as before; an
      unknown dtype is refused.
- [ ] On the sandbox: quantize NVIDIA's BF16 checkpoint with `--q8-trunk`. Report the pack size
      in bytes beside the v1 pack's, and the trunk + lm_head bytes in each.
- [ ] With the harness, on its fixed prompt set, CPU backend, v1 pack vs `--q8-trunk` pack:
      mean / p99 / max KL and top-1 agreement, per prompt file and overall. Paste the JSON. Also
      the "The capital of France is" -> " Paris" check on the new pack.
- [ ] Per-tensor relative RMS reconstruction error, worst 10 tensors listed.
- [ ] No speed numbers and no VRAM-fit claims in the PR or the docs: this ticket did not measure
      them.

Notes on the two run-backed lines:

- "a mixed pack loads on the CPU path": the CPU pack reader (`PackSource`) and the dump road live
  inside `c3_main.cpp`, and the dump binary pins the real 52-block config, so a synthetic-pack
  dump ctest would need a ~17.6 GB pack (beyond the Fork check runner's disk and its 600 s
  per-test timeout). The ctest part is the container-level mixed-pack test (see design.md,
  Decision 7); the CPU-path proof is the real-pack run: the `--q8-trunk` pack's six `--logits-dump`
  runs on the CPU backend, logs pasted in the PR.
- The harness's fixed prompt set is `tools/cascade3_prompts/` (2 prose, 2 code, 2 JSON pairs,
  ~300 ids each) from the harness ticket; the France check gets its own small token file.

## Constraints

- Fork only: work and PR against kingdonb/Strata (`origin`), never upstream Niko1221/Strata. PR
  title starts with `[Engine]`. Rebase onto `main` before opening the PR; say which commit.
- Cleanroom: `python3 tools/check_no_ggml.py --sources` stays at 0 problems; zero ggml /
  llama.cpp / copied codebooks in the new code.
- One feature, one PR, under ~600 changed lines (the two spike files are ~380 of it).
- No edits under `engine/src/cascade3/metal/`; do not touch `gpu/`, `c3_gpu_bridge.*`; do not
  change the expert format (routed experts stay Q4G32); no container alignment changes (separate
  ticket).
- No GPU work at all in this ticket: no kernels, no GPU runs, no VRAM-fit claims. The RTX 4000
  SFF Ada stays free for other tasks.
- The PR body lists what was run and what was not: exact command, machine, count for each check
  (for example `ctest 15/15`), then a "Not run" list (Metal build, the CUDA build's GPU run,
  `tools/check` per project guidelines §3).
- Validation scope (project guidelines §3): standalone Cascade-3 CMake + CTest (both the `quant/`
  dir and the full `engine/src/cascade3` build), `check_no_ggml --sources`, Docker CUDA compile
  (`c3_main.cpp` is shared engine code, so the CUDA build must still compile). Skip
  `tools/check --only py-tests` and full `tools/check` (no Python files change).

## Out of scope

- The CUDA loader and Q8G32 GPU kernels (`c3_q8g32_cuda.{cu,cuh}` stay on the spike) — next
  ticket, after the owner reads the numbers.
- Any speed, throughput or VRAM-residency measurement or claim.
- Container alignment / table changes; expert format changes; KV or activation quantization.
- Metal-side Q8G32 support (Metal keeps refusing a Q8G32 pack — by design, see design.md
  Decision 2).

## Open Questions

1. **Does `--q8-trunk` include the embedding table?** The ticket text says "the 2D trunk
   projections and lm_head"; the motivation ("the trunk and lm_head are BF16 today (4.09 GiB)…
   would roughly halve that") and the spike's own arithmetic only hold **with** the embeddings
   included (118 tensors, 4.09 GiB → ~2.17 GiB; without them: 2.79 GiB, a 32% cut). Default if
   unanswered: include the embeddings (they are `Role::kTrunk` in `classify()` today, the CPU
   road dequantizes the table to FP32 at load, and the halving math holds).
2. **Sequencing vs the harness's slice 2.** The compare tool + prompt set (task 001111) are not
   merged yet; this ticket's KL numbers cannot be produced until they are. Default if
   unanswered: build and validate the ctest + quantizer side as soon as the code is ready, run
   the long sandbox measurements after 001111 merges, and open the PR only when every Done-when
   line has its evidence (one PR, as the ticket asks).
3. **The spike header's bandwidth-math comments.** `c3_q8g32.hpp`'s header comment carries
   unmeasured predictions ("lifting the 448 GB/s BW ceiling from 101 -> ~173 tok/s", "+359
   resident experts"). The ticket forbids speed numbers and VRAM-fit claims in the PR and the
   docs. Default if unanswered: bring the header over with the comments rewritten to the format
   spec and the byte arithmetic only (marking the size numbers as arithmetic, not measurement),
   dropping the tok/s and residency predictions.
