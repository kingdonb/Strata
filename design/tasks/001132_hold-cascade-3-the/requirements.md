# Requirements: Measure the shipped Cascade-3 Q4G32 pack against the BF16 teacher

## Why

Every quality number in `docs/CASCADE3.md` compares one Strata pack with another Strata pack. None
compares the shipped `cascade3-q4g32-bf16trunk.c3q` with NVIDIA's BF16 checkpoint, so nobody knows
what the shipped pack itself costs. Later quantization work needs this number as its zero line, and
the contributing rules ask for results against BF16 (`.github/CONTRIBUTING.md`).

## User story

As a Strata quantization developer, I want the shipped Q4G32 pack's logits measured against the
BF16 checkpoint (the teacher) on the repository's six `-short` prompt files, with mean/p99/max KL
and top-1 per file plus pooled numbers recorded in one new section of `docs/CASCADE3.md`, so later
quantization PRs have a true baseline to compare against.

## Scope

Measurement and one docs section only. No engine, tool, or format code changes.

In scope:
- Fetch the two inputs if missing (Hugging Face only): the checkpoint
  `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` at revision `556a2100e` (~59 GiB) and the pack file
  `cascade3-q4g32-bf16trunk.c3q` from `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`
  (19.51 GiB, SHA-256 `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`).
- Build the two existing CPU programs (`strata-cascade3`, `c3_quantize`).
- Prove this checkpoint made this pack: rebuild with `c3_quantize --keep-bf16-trunk`; the
  SHA-256 must match the recorded one.
- 13 CPU dumps, one at a time: teacher x 6 short files, pack x 6, teacher on prose-01 twice
  (control). 6 compares (teacher baseline -> pack) plus 3 controls (see design).
- One new section in `docs/CASCADE3.md` with the numbers, times, commands, machine, date.
- A stop-report if any step blocks, naming the step and the message.

Out of scope:
- Any new pack or format, the Q8G32 trunk, the GPU or Metal, a new prompt set, a resume mode for
  the dump, and speed work.
- The six full `.ids` files (1,780 ids): not run — only their estimated time (about 4.6x the short
  set) goes in the report. The coordinator decides.
- Any fix to a `--logits-dump --model-dir` bug discovered at runtime: name the smallest fix in the
  report; it becomes its own ticket. This ticket's diff stays docs-only.

## Acceptance criteria (Done when)

1. Six per-file rows and the pooled mean KL + pooled top-1 are in `docs/CASCADE3.md`, with machine,
   date, commands, checkpoint revision, pack SHA-256, time and peak RSS per dump.
2. The three controls' outputs are recorded (see design.md "Controls").
3. Step 3's rebuilt-pack SHA-256 matched `7078e81d…d6b09` — or the report says which step stopped
   the work, with the message.
4. `python3 tools/check_no_ggml.py --sources` passes, and the diff against `main` holds
   `docs/CASCADE3.md` and nothing else.
5. The report carries the per-file JSON as text, time and peak RSS per dump, and the full-set time
   estimate.

## Constraints

- CPU only. The sandbox GPU belongs to another task of this project — do not touch it.
- One dump at a time (three concurrent dumps OOM-killed on this 62 GB host before).
- Every dump wrapped in `timeout` (7200 s teacher, 3600 s pack). Never kill a process you did not
  start. If the first teacher dump takes more than one hour, stop and report the time.
- The sandbox CPU may be shared with that other task: every reported time says so beside the number.
- Keep the default expert cache (4,096 MB) unless the teacher dump is OOM-killed (fallback ladder in
  design.md); state the cache size and the position count for every row.
- Never commit a dump, pack, or weight file. All scratch stays under `.scratch/`.
- Do not regenerate `terminal/data/settings-register.json`.
- Do not call the result Golden-36: 384 mostly-English positions are a smoke test, top-1 there is
  known to about 2-3 points, and positions within a file are not independent.
- PR title starts `[Benchmark]` (no engine file changes); `.github/pull_request_template.md` filled verbatim in order with
  `n/a — <reason>` where a part does not apply; this ticket linked; under 600 changed lines.
- Push a branch only; the coordinator opens the pull request.

## Open Questions

None. The reviewer resolved the one open question (2026-12-24): the six `-short` files are
accepted for this ticket as a smoke test, with that name — they are not a stand-in for Golden-36.
The owner decides later whether a larger set is worth it; the report gives seconds per position
for that decision.

Reviewer corrections folded into design.md/tasks.md: checkpoint revision is the full id
`69f8b672dd1512d2c3025183798d2276ef400c52` (`556a2100e` is an invalid HF revision id; weight
files identical in every published revision up to 2026-12-23; one docs line corrected to match);
`--local-dir` downloads; `.venv/bin/python` for the compare; background runs with exit codes in
logs; a ≥20 GB free-RAM gate before every dump; `[Benchmark]` PR title; teacher dump 30-60 min is
acceptable, >1 h stops.
