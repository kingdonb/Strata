# Design: Measure the shipped Cascade-3 Q4G32 pack against the BF16 teacher

## Approach: measure only, no code change

Verified by reading against fork `main` at `263d3b859` (static analysis; not run in planning):

- `strata-cascade3 --logits-dump FILE (--pack P.c3q | --model-dir DIR) --parity-tokens-file F
  --backend cpu` already exists: usage and checks in `engine/src/cascade3/c3_main.cpp`
  (arg parsing ~L295-299, checks ~L509-522), `run_dump` at ~L5449. Both weight roads feed the same
  `CpuEngine` and the same one-token teacher-forced walk (`engine.load(model_dir)` /
  `engine.load_pack(pack)`, ~L5487-5491). It runs on the CPU only; other backends refuse.
- The checkpoint loader (`engine/src/cascade3/loader/c3_safetensors.hpp`) reads the 13-shard BF16
  layout through `model.safetensors.index.json`, one tensor at a time (file-backed seek + read;
  it never loads a whole shard).
- The shipped pack's trunk is stored BF16, so teacher-vs-pack differs only in the 2,944 routed
  experts (Q4G32), not in the trunk.
- `tools/cascade3_pack_compare.py BASE CAND --json` refuses dumps with different token-file
  sha256, row counts, vocab or backend (exit 1, one-line reason). With `--json` it emits
  `positions`, `mean_kl`, `p99_kl`, `max_kl`, `max_kl_position`, `top1_agreement_pct`, `worst[]`.
  The first file is the baseline: KL runs teacher -> pack.

So the PR diff is `docs/CASCADE3.md` and nothing else. There are no tests that must fail without a
change; the three controls below stand in for them.

## Inputs

- **Teacher**: HF `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` at revision `556a2100e`, the whole repo
  snapshot (~59 GiB: 13 shards + index + small files). The prior quantization tickets
  (docs L659-660) quantized from these exact shards at this exact revision, which is what makes the
  byte-identical SHA-256 proof possible. Check the default HF cache first
  (`~/.cache/huggingface/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B`) — the Q8G32 and
  affine-pack work of 2026-12-23 ran on this sandbox and may have left the shards cached.
- **Pack**: HF `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`, file
  `cascade3-q4g32-bf16trunk.c3q` — 20,948,321,024 bytes (19.51 GiB), docs-recorded SHA-256
  `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09` (docs L404-407). The ticket
  pins no repo revision; the SHA-256 is the pin, and it is the stronger one. If the downloaded
  file's hash differs from the recorded one, stop and report (the public file changed or the record
  is wrong — either is a finding).
- Download recipe: `hf download <repo> [--revision 556a2100e] --local-dir <dir>` (each input
  fetched once, from Hugging Face only; see `docs/DETAILS.md`, "Downloading the model files
  yourself"). The `hf` CLI is not in the sandbox venv yet — install it first with
  `.venv/bin/pip install -U huggingface_hub` (the fetch itself needs the huggingface.co network
  grant).

## Disk ordering — the one decision that changes the ticket's order

Seen this session: `/home/retro/work` (`/dev/md2`) has ~86 GiB free (1.7 TiB total, 95% used).
The ticket's order peaks at checkpoint + shipped pack + rebuilt pack on disk at once
(~59 + 19.5 + 19.5 = ~98 GiB) — that does not fit. Build and hash the rebuilt pack BEFORE the
shipped pack is downloaded:

1. checkpoint (~59 GiB) + `.scratch/rebuilt.c3q` (~19.5 GiB) → peak ~78.5 GiB. Gate: `df -h` before
   this step; if free space is under ~80 GiB, stop and report.
2. `sha256sum .scratch/rebuilt.c3q` must equal `7078e81d…d6b09` → then delete the rebuilt file.
3. Download the shipped pack (~19.5 GiB) and `sha256sum` it against the same recorded hash. This
   closes the proof transitively: rebuilt == recorded == shipped, byte for byte.
4. The stable footprint is checkpoint + shipped pack ≈ 78.5 GiB; dumps add 16 MiB each.

If even this order does not fit, stop and report with the `df -h` output — the ticket allows it.

## The proof step

`.scratch/build-c3-quant/c3_quantize <checkpoint-dir> --keep-bf16-trunk --out .scratch/rebuilt.c3q`.
The flag exists (`engine/src/cascade3/quant/c3_quantize.cpp`, option at ~L79-89, parse ~L490). The
docs record the shipped pack was built with exactly these flags and no `--align-experts` (that flag
is off by default; the page-aligned section, docs ~L1194-1212, says the shipped file equals the
unaligned pack byte for byte). A matching SHA-256 proves this checkpoint produced this pack. Delete
the rebuilt file after hashing. On a mismatch: stop, report both sums and the tail of the quantize
log; diagnosis is a new ticket.

## Memory and time (estimates — say "estimate" wherever they appear)

- **Memory**: ~7.5 GiB working set (trunk + expert streaming) plus the 4,096 MB default expert
  cache ≈ 12 GiB RSS per dump. Rows stream to disk (16 MiB per 64-row dump), so it does not grow
  with positions. One dump at a time — three concurrent dump processes OOM-killed on this 62 GB
  host before (docs ~L1176-1177). Fallback ladder if the teacher dump is killed:
  1. `--expert-cache-mb 1024` — changes the time only, not the numbers.
  2. Fewer positions per run: a token file holding the first 32 ids of each prompt, and dump the
     teacher AND the pack from that same file (the compare refuses two different token files). A
     position costs ~12 KiB by arithmetic, so if this is what fits, the memory estimate is wrong —
     report the measured peak RSS. One prompt cannot be split into halves: the model carries state
     from the first token, so a run always starts at the file's first id.
  State the cache size and the position count for every row in the docs.
- **Time**: pack dumps measured 523-714 s per 64 positions with a 16,384 MB cache, ~550 s with the
  default (docs). Teacher time is unknown: one BF16 expert is 19,955,712 bytes on disk against
  5,612,544 packed (3.56x); if the walk is IO-bound the teacher dump could take ~35-40 min per 64
  positions, putting the short set at 4-5 h rather than the ticket's 2-3 h arithmetic. Guard: if
  the FIRST teacher dump takes more than one hour, stop and report the time. Full `.ids` set
  (6 files x 1,780 ids) ≈ 4.6x the short set ≈ 18-23 h — estimate only, in the report.
- **CPU sharing**: the other task of this project may be using the sandbox CPU. Every reported time
  carries "CPU may be shared with the other task on this sandbox" beside it. Never touch the GPU.

## The measurement matrix and controls

13 dumps, one at a time: teacher x {prose-01, prose-02, code-01, code-02, json-01, json-02}-short,
pack x the same six, plus a second teacher dump on prose-01. Controls (show each output):

1. Teacher against itself: `cascade3_pack_compare.py t-prose-01.c3logits t-prose-01.c3logits
   --json` must print mean KL exactly 0.000000 and top-1 100%.
2. Determinism: the second teacher dump on prose-01 must `cmp` byte-identical to the first.
3. Cross-file refusal: teacher(prose-01) vs pack(code-01) must be refused by the compare tool
   ("different token files"). Run it after the code-01 pack dump exists.

Then six compares, teacher dump first (baseline). Pooled numbers: all six files are 64 rows, so the
pooled mean KL is the plain mean of the six per-file means and the pooled top-1 is the plain mean of
the six percentages (= agreed/384) — exact, not an approximation. A pooled p99 is not derivable
from the per-file JSON (no per-row KL array in the output) — leave it out, as the ticket says.

Scale row for the docs: the Q8G32-trunk pack vs the shipped pack measured mean KL 0.0186 and top-1
96.6% (371 of 384) on the same harness and prompt set (docs ~L668-677) — the new BF16 numbers read
against that.

## Docs section

Insert after `## Comparing two packs` (starts ~L515 today) and before `## Prefill path vs decode
path` (~L560 today — lines move; find the sections by name). Contents: one row per file (mean, p99,
max KL; top-1), the pooled mean KL and pooled top-1, time and peak RSS per dump with the shared-CPU
note, the exact commands, the checkpoint revision `556a2100e`, the pack's SHA-256, the machine
(Helix sandbox: i5-13500, 62 GB RAM, CPU backend only) and the date. Caveats stated in the section:
384 positions are a smoke test, not Golden-36; top-1 there is known to about 2-3 points and
positions within a file are not independent; this is the CPU backend's one-token walk — it says
nothing about the GPU path or about speed. Keep the docs' style: plain words, short sentences,
every number with what it was measured on, no "good enough"/"too much".

## Contingencies

- `--logits-dump` fails with `--model-dir` at runtime (a real bug — the mode was never run):
  stop, name the smallest fix in the report. The fix becomes its own ticket with a test that fails
  without it. Do not bundle it here — the docs-only diff is the contract.
- Rebuilt SHA mismatch: stop, report both sums + the quantize log tail. New ticket for diagnosis.
- Tooling, verified at planning time (2026-12-24): `$STRATA/.venv` exists with `cmake`, `ninja`,
  `ctest`, Python 3.13 and numpy 2.5.3 (provisioned by the project startup via
  `tools/fork/sandbox_setup.sh --build-requirements`; if a warm boot skipped it, re-run that
  script — it is idempotent). Missing in the sandbox: the `hf` CLI (see above) and GNU
  `/usr/bin/time -v` (`/usr/bin/time` absent, user `retro` is not root, so no apt install).
  Record peak RSS with a `/proc` watcher instead: run the dump in the background, sample
  `awk '/VmHWM/{print $2}' /proc/$p/status` every ~5 s while it runs, print the max (a 5 s gap
  before exit can miss a last spike — say the sampling interval in the docs). `timeout` and
  `cmp` are present.
- The planning session's first terminal calls failed with "tool input was not fully received" —
  they were missing the required `cd` parameter, not a sandbox fault. If a real wedge appears
  during implementation, say so in the report rather than working around it with guesses.

## Implementation corrections (reviewer, approved 2026-12-24)

- **Checkpoint revision:** `556a2100e` does not exist (HF answers "Invalid rev id"). NVIDIA's
  repository has five commits; the reviewer compared the file lists — all 13 weight files are
  identical in every revision published up to 2026-12-23 (only README, a figure, tokenizer.json
  (2026-12-23) and evaluation files differ). Use the FULL id `69f8b672dd1512d2c3025183798d2276ef400c52`
  (the shipped pack was made from a download of this one; `hf download --revision` takes no short
  id). Also correct the one docs sentence naming `556a2100e` (Q8G32 section's "pack built from")
  to name `69f8b672` with that same-revisions note — the only other line the PR changes.
- **Downloads** use `--local-dir` for both inputs so nothing is stored twice (cache + folder) on a
  disk with 86 GiB free; fetch only what the engine and `c3_quantize` read:
  `--include "*.safetensors" "*.json"`.
- **The compare tool runs with `.venv/bin/python`** (numpy lives in the venv; the system
  `python3` has none).
- **Long steps run in the background:** `nohup ... > .scratch/<name>.log 2>&1 &` with the exit
  code written into the log; a turn can end while they run; never start a second dump before the
  first has written its exit code.
- **Free-RAM gate before each dump:** `free -g`, start only with ≥20 GB available (the other task
  on this sandbox uses the card, the CPU and the RAM). If less is free, wait — do not lower the
  cache first (the cache ladder is the response to an OOM, not to a busy machine).
- **Prompt set ruling:** the six `-short` files are accepted for this ticket as a smoke test,
  with that name. They are NOT a stand-in for Golden-36. The owner decides later whether a larger
  set is worth it — report seconds per position clearly for that decision.
- **PR title starts `[Benchmark]`**, not `[Engine]` — no engine file changes.
- **Teacher dump 30-60 min is acceptable — go on.** More than one hour → stop and report.
- **PR text is written into the task; the coordinator opens the pull request** (no
  `propose_pull_request` call).

## Learnings for future agents

- The dump/compare harness (slice 1, PR #164) is the repo's standard quality harness;
  pack-vs-pack numbers already exist in docs (Q8G32 trunk: all six files; affine packs: four).
  Only the `--model-dir` teacher road is new ground — as of `main` `263d3b859` it has never been
  run in this repo's documented history.
- `tools/check --only docs` is the docs-only PR's local gate (check_links, release manifest,
  capability table, bench results index, settings register --check, vendored check, no-ggml).
- Fork check CI (`.github/workflows/fork-check.yml`) also compiles every tracked Python file, runs
  the fork's pytest list (includes `tools/test_cascade3_pack_compare.py`) and the Cascade-3 CPU
  build + ctest — a docs-only diff does not touch any of it, but the CI still runs it.
- Dump headers carry the token file's sha256 and the backend tag, so any two dumps made from
  different token files (or backends) refuse to compare before a row is read.
- The `-short.ids` files are 64 whitespace-separated ids each; `run_dump` vocab-checks every id and
  dies if the file is longer than `--ctx` (the default ctx holds 64 — the docs' earlier dump runs
  passed no `--ctx`).
- Workflow for this task: push a branch only; the coordinator opens the pull request. Do not call
  the PR-proposal tool.
