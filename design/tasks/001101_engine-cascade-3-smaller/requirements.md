# Requirements: Cascade-3 Smaller Routed Experts, Part 1: Q3G64A and Q2G64A Affine Formats with the Quality Numbers

## Background

The routed experts dominate the shipped Cascade-3 pack: 2,944 experts x 2 matrices, 5,612,544 bytes
(5.35 MiB) a slot at Q4G32's 4.5 bpw = 16,523,329,536 bytes (15.39 GiB measured) of the 19.51 GiB
`cascade3-q4g32-bf16trunk.c3q`. Routing is broad (2,713 of 2,944 experts fired in 512 generated
tokens), so on a 16 GB card about 1,900 experts stay resident; smaller expert slots would let more
of them fit. Nobody has measured what smaller slots cost in quality. **That measurement is this
ticket's entire deliverable** — it promises no speed and makes no VRAM-fit claim.

This ticket is part 1 of 2. Part 1 adds the two **affine** formats below (CPU reference only: the
format, the pack writer flag, the CPU read, and the quality numbers). Part 2 (its own ticket) adds
the Lloyd-Max table format and the mixed-by-role packs, and uses part 1's per-block RMS table to
choose which role (up/down) gets fewer bits.

**Dependency:** the pack-vs-pack quality harness ("[Engine] Cascade-3: a pack-vs-pack quality
harness") — merged: the dump writer (`--logits-dump`, PR #164) and the compare tool + fixed prompt
set (`tools/cascade3_pack_compare.py`, `tools/cascade3_prompts/`, PR #165) are on `main`, along with
the Q8G32 trunk work (PR #171) this ticket's container/parse pattern follows.

## The two formats (CPU reference, in `engine/src/cascade3/quant/`)

Both are groups of 64 consecutive weights with an affine rule `w ≈ min + q * scale`, unsigned codes:

| format | dtype code | bits/weight | group bytes | layout per group of 64 |
| --- | --- | --- | --- | --- |
| Q3G64A | 4 | 3.5 | 28 | 2 B FP16 `min` (LE) + 2 B FP16 `scale` (LE) + 24 B of 3-bit codes |
| Q2G64A | 5 | 2.5 | 20 | 2 B FP16 `min` (LE) + 2 B FP16 `scale` (LE) + 16 B of 2-bit codes |

Row layout stays one a GPU kernel could read in place (fixed-stride group arrays), and each expert's
two matrices stay back to back as Q4G32 does. Cascade-3's expert widths (2688 and 1856) both divide
by 64.

## User stories

1. As a quant-ticket author, I run `c3_quantize <model-dir> --expert-dtype q3g64a` (or `q2g64a`,
   default `q4g32`) and get a `.c3q` pack whose routed experts use the new format with the trunk and
   exact tensors unchanged — so I can build one pack per format from NVIDIA's BF16 checkpoint.
2. As a v1 pack user, nothing changes for me: today's packs load exactly as before on every backend,
   and a pack carrying a dtype code my build does not know is refused with a clear one-line message,
   never misread.
3. As the reviewer deciding whether smaller experts ship, I can see beside each other: the pack bytes
   and expert bytes per format against Q4G32, the harness's mean / p99 / max KL and top-1 agreement
   (per prompt file and overall) for Q4G32 vs each new pack, the per-MoE-block relative RMS
   reconstruction table per format (up_proj and down_proj), and the "The capital of France is" →
   " Paris" top-1 check — the numbers part 2 builds on.
4. As the part-2 ticket's author, I have the affine formats, their tested CPU canon and their dtype
   codes on `main`, and a per-block per-role error table telling me which role tolerates fewer bits.

## Acceptance criteria (Done when — the contract)

These lines are the contract. If one cannot be met, the PR says so and leaves it unticked; it is not
reworded.

- [ ] ctest: round trip for each format with the worst-case error bound asserted; dtype refusal (a
      build that does not know a code refuses the pack).
- [ ] On the sandbox, from NVIDIA's BF16 checkpoint: one pack per format. Report pack bytes and
      expert bytes for each beside Q4G32.
- [ ] With the harness on its fixed prompt set, CPU backend, Q4G32 pack vs each new pack: mean / p99
      / max KL and top-1 agreement, per prompt file and overall. Paste the JSON.
- [ ] Relative RMS reconstruction error for up_proj and for down_proj, per MoE block (a 23-row table
      per format). Part 2 uses this to choose which role gets fewer bits.
- [ ] "The capital of France is" → " Paris" top-1 check on each pack.
- [ ] A table in `docs/CASCADE3.md`, section "Smaller routed experts: the quality cost", with exactly
      these numbers, the commands and the machine. If a format is bad, the table says so; a bad
      result is a finished ticket.

## Constraints

- Fork only: work and PR against kingdonb/Strata (`origin`), never upstream Niko1221/Strata. PR
  title starts with `[Engine]`. Rebase onto `main` before opening the PR; say which commit.
- Cleanroom: zero ggml / llama.cpp / copied codebooks; `python3 tools/check_no_ggml.py --sources`
  stays at 0 problems.
- One feature (the two affine formats are one feature — part 1 of 2), one PR per slice, aim under
  ~600 changed lines per PR.
- No GPU kernels: no CUDA or Metal code, no GPU runs. No edits under `engine/src/cascade3/metal/`
  (the Metal engine refuses the new dtypes through the strict v1 parse — by design, zero metal/
  edits). Do not change the default pack (a no-flag `c3_quantize` run builds exactly what it builds
  today).
- No Lloyd-Max or mixed-by-role work (part 2). No speed, throughput or VRAM-residency measurement or
  claim anywhere in the PR or the docs.
- The PR body lists what was run and what was not: exact command, machine and count for each check
  (for example `ctest 17/17`), then a "Not run" list (Metal build, GPU run, `tools/check`).
- Validation scope (project guidelines §3): standalone `quant/` CMake + CTest, the full
  `engine/src/cascade3` CPU CMake + CTest, `check_no_ggml --sources`, and the Docker CUDA compile
  (`c3_main.cpp` is shared engine code, so the CUDA build must still compile). Skip
  `tools/check --only py-tests` and full `tools/check` (no Python files change).

## Out of scope

- CUDA or Metal kernels for the new formats (the GPU roads refuse the new packs with a clear line).
- The Lloyd-Max table format and the mixed-by-role packs (part 2's ticket).
- Any change to the default `q4g32` pack, the trunk, or the container layout (no alignment or table
  changes; the dtype byte stays the container's extension point).
- Speed or VRAM-fit claims; the "more experts resident" benefit stays unmeasured arithmetic.

## Open Questions

1. **One PR or two?** The estimate is ~690 raw lines (two formats in one header ~200, tests ~300,
   container +30, tool +100, `c3_main.cpp` +25, docs +65) — above guideline §6's ~600 bar. Options:
   (a) one PR with the deviation said plainly in its body, or (b) two stacked PRs following the
   landed 001091 split — slice 1 = container dtype codes + `c3_qg64a.hpp` + its ctest (green, ~540),
   slice 2 = `--expert-dtype` + CPU read + the sandbox measurements + the docs section (~230 plus
   the numbers). Default if unanswered: (b), the two-PR split.
