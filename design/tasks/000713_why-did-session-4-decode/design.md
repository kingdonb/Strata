# Design: Bound the Session #4 Decode-Rate Delta from the Archived M2 Evidence

## 1. What this record is

The analysis deliverable for card 000713. Sandbox-only reading of the in-repo session archives;
zero M2 time, zero Metal coupling, no code changes. Every claim cites its artifact (paths relative
to the Strata repo root). Anything the archives cannot decide is labeled
`unverifiable-from-archives`. No cause is attributed anywhere; the output is a bounded variable
analysis plus the capture list that would close the question at the next sitting.

## 2. The numbers being compared

| # | Record | Date | Seat | Model | Decode config (as archived) | Decode position | Value | Source |
|---|---|---|---|---|---|---|---|---|
| a | #4 S2 bench | 2026-10-25 | bench tool drives the engine's `--serve` line protocol directly, no server | Qwen3.6-35B-A3B-UD-Q2_K_XL | `--native <q36 model> --ctx 16384`, chunks 512, rounds 1, gen 128; no `--mtp`, no lever flags in args; **env not recorded** | pos ≈4,200–4,318 | **9.83 tok/s** (119 tokens / 12,100.2 ms; ttft 240.93 s, prompt 17.4 tok/s) | `gates/h1-bench.json`; `RESULTS.md` S2 |
| b | #4 S2 warm-up steps | same run | same | same | same | short (see §4 note) | 55.15 ms/step mean over 8 steps ≈ 18.1 tok/s GPU-rate | `gates/h1-engine-prefill-512.log` |
| c | #4 S3/S4 serving | 2026-10-25 15:05–15:07 EDT | `strata launch` (managed host + server) | **Qwen3.8-Flash-Next Q2_0** (37.6 GB streamed experts, 32K ctx) | profile `launch/q2_0-32k.json`; engine argv incl. `--pool-workers 6 --vram-reserve-mib 1536` | prompts 53/69 tokens | 4.4–4.5 tok/s sustained over 208+ tokens; one 1-token reply summarized as "7.0" | `server.log`; `telemetry.txt`; `gates/h3-hard-kill.txt` |
| d | #3 S6 gate | 2026-10-23 | app (Web UI streaming) | Qwen3.6-35B-A3B (`q36_q2` run config) | `--mtp 2 --draft-vocab 8192`; S8's line notes GQA/WY/MMA flags "active in environment" | **not in-archive** | **12.6 tok/s sustained (13.3 peak)**, 522 tokens / 41.4 s | `docs/M2_UI_SESSION_3_RUNBOOK.md` §6 |
| e | Earlier at-depth live validation | pre-#4 | live server, **every lever on** | q36 | `--ctx 16384 --prefill auto --kv-f16` + `STRATA_METAL_STREAM=1`, `STRATA_Q36M_PREFILL/ATTN_GQA/GDN_WY/DENSE_MMA=1`, ~11.8 GB resident | "including at depth" | 12.2–16.3 tok/s client-side; **57–66 ms/step** | `docs/QWEN36_METAL.md` ad-hoc validation record (build unstated there) |
| f | Recorded at-depth bases | 2026-10-18/19, builds `acd8c8a0`/`ac5e0169` era | solo gates / bench | q36 | no MTP | pos ≈4,100 | ≈8 tok/s pre-fold; gate band 8–16 tok/s at pos ≈4,200 | `docs/M2_VALIDATION_SESSION_RUNBOOK.md`; `RUNBOOK.md` §3 S2 sanity bands |

Note on the card's premise: it says peaks 13.2–13.3; the archived #3 record says 13.3 peak. The
13.2 endpoint is not in the archived records (probably the task chat). Immaterial to the analysis.

## 3. Q1 — what the archives actually record per session (variable inventory)

**Session #4 (the only fully archived sitting):**

- Build/base: `main` @ `af38e089` (merged main `7a0ce2bf`, branch `74137519`), dirty 0 — `RESULTS.md`
  S0 row. The bench engine log's archived excerpt carries **no engine version line** (its head is 4
  startup lines; the `session is up (engine …)` line is absent) — the build is traceable only via
  the base SHA. `verified`
- Prompt/decode config: full exe+args+sizes/chunks/rounds/gen/gate in `gates/h1-bench.json`.
  `verified`. Gaps: request env not recorded; the model path in the JSON
  (`/Users/yebyen/Documents/Strata/models/qwen36/…`) differs from the runbook's exported
  `Q36_MODEL` (`/Users/yebyen/w/Strata-data/models/qwen36/…`) — same filename, same-quant; whether
  the bytes are the same file is `unverifiable-from-archives` (no size/hash recorded).
- Step timers: the bench engine log prints `[step N: gpu=X ms]`; the archived file is trimmed to
  head+tail — 4 startup lines, then one body line carrying steps 28–35 (54.7–56.2 ms) and steps
  4200–4318 (96.1–105.3 ms; **119 steps = the 119 produced tokens exactly**). All 119 decode-window
  steps are present: mean 100.71 ms, range 96.1–105.3. `verified`
- Thermal: 8 rootless HID samples, 15:06:23–30 (temp 48.5–50.0 °C, util 71–78 %, mem_used
  5.78–5.88 GB), the `gpu_note` line, the monitor capture — `telemetry.txt`. `verified` for the
  S3 window; **no thermal sample exists in the S2 bench window** (the serving session started
  after the bench).
- Memory/swap: swap-after only (`RESULTS.md` S5: `total = 2048.00M used = 642.00M free = 1406.00M`,
  "reclaimed 22.4 GB swap"); System RAM 16.7/24 GB in the monitor capture (serving window). The S0
  row omits swap-before although the runbook's S0 asks for it. `verified` gap: the reclaim figure's
  baseline is **unverifiable-from-archives**.
- Log timestamps: S4 kill checks carry EDT timestamps (15:07:14 kill; +5 s/+15 s checks); telemetry
  samples carry HH:MM:SS; bench PP lines carry only cumulative ms (no wall clock); session end
  15:07 EDT. `verified`

**Session #3:** results table only (`docs/M2_UI_SESSION_3_RUNBOOK.md` §6): engine build
`0.1.45.3-metal`, adopted config `q36_q2` with `--mtp 2 --draft-vocab 8192`, S6 12.6/13.3, S10
"Memory working set ~13.5 GB … no swap thrashing". Base SHA, raw engine log, decode position, and
the config's env are owner-side — `unverifiable-from-archives` (the index README says "awaiting
archive").

**Session #2:** the filled runbook table (per the index README) plus recorded bases quoted in later
runbooks (chunk-512 ≈225 s at 4,098 tokens; decode ≈8 tok/s pre-fold at pos ≈4,100). Raw artifacts
owner-side. `unverifiable-from-archives` beyond the quoted bands.

**The standing q3.8 engine log** (`engine.log`, a copy of `/Users/yebyen/w/Strata-data/strata-q2_0.log`):
multi-day append log, 2026-10-13 → 2026-10-24, engine starts 0.1.44 → 0.1.45.3, full argv per start,
per-request serve lines (prompt/reused/read ms, generated tok/s), per-start RAM/arena lines. **It
contains zero 2026-10-25 entries** — session #4's serving engine wrote elsewhere (the managed
launch's engine log path comes from the launch config named in the server argv,
`~/.local/state/strata/launch/q2_0-32k.json`; only the host-side `<profile>.server.log` was copied).
So the S3/S4 window has **no engine-side step timers or arena lines** in the archive. `verified` gap.

## 4. Q2 — did the bench run while swap was under pressure?

**Verdict: not determinable from the archives.**

- The bench window (S2) has no machine-state samples: no swapusage, no memory_pressure, no power
  metrics, and the bench engine log's archived excerpt carries no RAM/arena lines (trimmed
  head+tail). `unverifiable-from-archives`
- The 22.4 GB swap reclaim (S5) proves a large swap footprint existed at *some* point before S5,
  but the archives cannot date it (S0's swap-before was not archived). If swap-before was ≈23 GB
  in use at session start, the bench ran while the machine was still settling; if it was reclaimed
  during S1's build or the model load, it was not. Both remain possible. `unverifiable-from-archives`
- One in-archive bound cuts the other way: the S2 decode's wall cost per token (101.68 ms = 119
  tokens / 12,100.2 ms) equals the mean GPU step time (100.71 ms) plus ≈1 ms. If swap pressure had
  been stalling per-step expert streaming into the GPU, wall-per-token would exceed the GPU step
  time substantially. It does not — the decode in that run was compute-bound at its own step time.
  `verified` (arithmetic from `gates/h1-bench.json` + `gates/h1-engine-prefill-512.log`). This
  bounds *per-step I/O stalls in the decode window*; it cannot speak for prefill chunk internals
  or cache-hit rates.
- Context (not evidence about the bench window): the standing log's 2026-10-24 23:31 start shows
  the machine went to bed RAM-tight — "RAM 25.8 GB (5.3 GB available, 7.0 GB kept for macOS)",
  arena fill stopped at "macOS's free memory reached what it keeps" (`engine.log` tail). `verified`
  as a prior-night state only.

**Related verified in-archive pattern:** prefill marginal cost rose monotonically across the 4.2K
read — 38.3 → 42.3 → 48.4 → 54.5 → 59.9 → 65.1 → 69.5 → 75.9 → 80.7 ms/token per chunk
(`gates/h1-bench.json` PP lines). The repo's own record ties a KV-traffic term to position ("§6's
chunk table shows the term growing with position; it is why chunked prefill cannot win at depth" —
`docs/QWEN36_METAL.md` §8), so a depth-growing prefill cost is the documented behavior of this
model; *additionally* attributing part of the slope to memory pressure/thermal ramp is
`unverifiable-from-archives`.

## 5. Q3 — was the decode configuration the same across sittings?

**Verdict: no — three verified configuration deltas plus a build/base delta.**

1. **MTP: different. `verified`.** Session #3's gates ran on the adopted `q36_q2` config with
   `--mtp 2 --draft-vocab 8192` (§6 row 3); the #4 bench args carry neither flag. The repo's own
   M2 ladder (2026-10-18/19, build `acd8c8a0`, solo-gate seat, ctx-4096 parity prompts) measured
   MTP-2 **slower** than base decode (5.0–11.7 tok/s with MTP vs ~17.5–21.4 base; verdict: "MTP
   remains slower than pure baseline decode on Apple Silicon unified memory" — `docs/QWEN36_METAL.md`
   §7). So on this axis the recorded evidence points *away* from "the bench lacked something":
   the bench ran the configuration the repo's records say is faster. The ladder's era/build differs
   from both sittings, so the effect on these two numbers specifically is
   `unverifiable-from-archives` — but the config delta itself is verified.
2. **Levers/env: different where recorded. `verified` on both sides where present.** The at-depth
   57–66 ms/step record ran with `--kv-f16` + four `STRATA_Q36M_*` levers + `STRATA_METAL_STREAM=1`
   (row e). The #4 bench args carry no lever flags, and its env is unrecorded. Session #3's S8 line
   notes "GQA / WY / MMA flags active in environment" during its gates (S6–S8 share the adopted
   config; S6's env is not independently archived — the raw log is owner-side). The repo's own §8
   record makes the KV term position-growing and material at depth, so this axis is *relevant at
   pos ≈4,200* per the repo's documentation; its size in these runs is `unverifiable-from-archives`.
3. **Seat and decode position: different. `verified` as "different", `unverifiable` for #3's
   position.** Row (a) decodes at pos ≈4,200–4,318; row (d) is a 522-token app conversation whose
   decode depth is not archived; rows (e)/(f) name their own depths. The S3/S4 figures (row c) are
   a **different model** (Qwen3.8-Flash-Next Q2_0) and must not enter the q36 comparison at all:
   the standing log shows that model's serving decode ran 3.5–6.3 tok/s across 2026-10-13 → 10-24
   sessions, so #4's 4.4–4.5 is mid-range for it — no anomaly. `verified`
4. **Build/base: different. `verified` as "different", effect `unverifiable-from-archives`.**
   #4 ran post-toolchain main `af38e089` (its runbook: "the first build after the toolchain
   unlock"); #3's base SHA is not archived but predates the #22/#24/#25 merges; rows (e)/(f) name
   builds `acd8c8a0`/`ac5e0169`-era. Where a version string is recorded it reads the same
   (0.1.45.3-metal for #3's S1 and the 10-24 launches) — a version string does not pin code. A
   toolchain/codegen performance difference between these builds is possible and not decidable
   from the archives (no same-day A/B of two builds exists in-repo).

## 6. Q4 — thermal

**Verdict: no throttle-correlated pattern exists in the archived lines; the bench window is
unsampled; a thermal contribution cannot be excluded by archives alone.**

- The archived S3-window samples (the only thermal records of the sitting) are flat: temp
  48.5–50.0 °C, util 71–78 %, while decode held 4.4–4.5 tok/s — no downward drift, no inverse
  rate/temperature pattern. `verified`
- No clock, frequency, or power samples exist anywhere in the archive (the `gpu_note` line records
  exactly this: no power reading without root; temperature from the rootless HID sensors).
  Detecting Metal throttling needs those samples. `unverifiable-from-archives`
- The S2 bench window has zero thermal samples. `unverifiable-from-archives`
- Fidelity discrepancy: `RESULTS.md` S3 says "8/8 samples … min–max: 44.4–52.0 °C"; the archived
  8 samples span 48.5–50.0 °C. 52.0 matches the S5 powermetrics die reading ("temp 52.0 °C peak").
  The 44.4 endpoint's origin is not in the archive.

## 7. The bounded explanation (confounder table — no cause claimed)

| # | Confounder | Label | What the archive supports |
|---|---|---|---|
| 1 | Decode position/depth | **verified** in-archive (within #4's own run) | Same build, same run: 55.15 ms/step at the warm-up's short context vs 100.71 ms/step at the 119-step decode window — a ~1.8× step-time growth. Arithmetic: 55 ms/step ≈ 18.1 tok/s, 100.7 ms/step ≈ 9.9 tok/s. The in-archive default-path GPU-rate range (~10→~18 tok/s) **covers the whole 9.8–13.3 spread without any further confounder being required**. The earlier records' decode positions: #3's not archived; the solo-gate base (17.5–21.4 tok/s, ctx 4096, no MTP) is consistent with the ~55 ms/step short-context cost. |
| 2 | MTP configuration | **verified** (delta); effect on these sittings unverifiable | #3 ran `--mtp 2 --draft-vocab 8192`; the #4 bench did not. The repo's own M2 ladder says MTP-2 is *slower* than base — pointing away from explaining 9.8 < 12.6. |
| 3 | Lever/env (`--kv-f16`, `STRATA_Q36M_*`, `STRATA_METAL_STREAM`) | **verified** (delta present where recorded); size unverifiable | The at-depth 57–66 ms/step record had every lever on; the bench had none in args and unrecorded env; #3's S8 line says its gates had GQA/WY/MMA active. §8's record ties KV traffic to position — material at pos 4.2K. |
| 4 | Build/base (incl. toolchain unlock) | **verified** (builds differ); codegen effect unverifiable | `af38e089` (post-toolchain, first build after the unlock) vs #3's earlier base vs `acd8c8a0`/`ac5e0169`-era records. Same reported version string where present (0.1.45.3-metal). No same-day two-build A/B in-repo. |
| 5 | Machine memory/swap state during the bench | **unverifiable-from-archives** | Swap-before not archived; 22.4 GB reclaim undated; no samples in the bench window. The one verified bound: decode wall ≈ GPU step + ≈1 ms (no gross per-step stall in that window). Prior-night state RAM-tight (5.3 GB available). |
| 6 | Thermal/power throttling | **no pattern in-archive**; unverifiable | Flat 48.5–50.0 °C at util 71–78 % through the S3 window; no clock/power samples; bench window unsampled; the RESULTS min–max doesn't match the archived samples. |

**Bottom line (bounded, not attributed):** the 9.8 figure sits inside the gate's own recorded sanity
band (8–16 tok/s at pos ≈4,200 — the runbook marks the band "not gates"), is fully accounted by the
run's own step timers, and matches the recorded no-MTP at-depth bases (≈8 tok/s pre-fold). The
12.6–13.3 records come from different seats and configurations (app conversation with MTP; a
lever-on live session), whose decode positions are not in the archive. The single verified in-archive
lever — depth (≈1.8× step-time growth within one run) — is arithmetically sufficient to cover the
spread; every other axis is either pointing the other way (MTP), unmeasured (levers, build), or
unsampled (memory/thermal). The archives do not license a cause.

## 8. What the next sitting's S0 (and S2/S5) should capture to close the question

At **S0** (before anything runs; each as one paste into the RESULTS S0 row — this sitting's row
omitted the first two):

1. `sysctl vm.swapusage` **and** `memory_pressure -Q` (or `vm_stat` free pages) — swap-before with
   a time-stamped date line, so the reclaim figure gets a baseline.
2. One-shot root reading for a cold baseline: `sudo powermetrics --samplers smc,gpu_power -n 1 -i 1000`
   (die temp + GPU frequency/power) — the rootless HID sensors answer only sometimes; this anchors
   them and gives the thermal axis its start point.
3. The engine's self-reported version and the binary's identity: the `session is up (engine …)`
   line plus `ls -l build-metal/strata` (and mtime/shasum if cheap) — the bench log this time
   carried no version line.
4. The lever env the run will inherit: `printenv | grep STRATA_` (the bench JSON records exe+args,
   not env) — and the model file's `ls -l`/shasum, because the run JSON's model path differed from
   the runbook's exported path.

At **S2** (the bench):

5. Land the **full** bench engine log (gzip per the archive convention) — the archived copy was
   trimmed to head+tail; the middle carries the arena/streaming lines ("only X GB left for the
   expert arena", "the arena's fill stopped …", expert-tier lines) that are the memory-pressure
   evidence.
6. A machine-state paste immediately before and after the bench (swapusage + memory_pressure) —
   brackets the ~4-minute prefill.
7. To close the MTP axis: one extra one-round arm of the same bench with the session-#3 flags
   (`--mtp 2 --draft-vocab 8192`), recorded as a separate note — one arm per ticket rule means it
   is a deliberate recorded addition, not part of the H1 gate.

At **S5** (the archive):

8. Copy the engine log the launch **actually used**: the managed launch's engine log path comes
   from the launch config named in the server argv (`--config ~/.local/state/strata/launch/q2_0-32k.json`;
   the config's `"log"` field). This sitting's copy of the standing `Strata-data/strata-q2_0.log`
   landed with no 2026-10-25 entries — the sitting's engine-side record is missing from the archive.
9. Record swap-before **and** swap-after in the S0/S5 rows (both, every time) — a reclaim figure
   without its baseline is second-hand.

## 9. Record-fidelity discrepancies found while reading the archive

- `RESULTS.md` S2 says "128 tokens decoded to DONE"; `gates/h1-bench.json` says `produced: 119`,
  `finish: "stop"` (128 is the requested `--gen`). The tok/s math uses 119.
- The runbook's expected round line says `round 1`; the JSON and RESULTS say `round 0` (cosmetic,
  0-indexed).
- `RESULTS.md` S3's min–max (44.4–52.0 °C) does not match the archived samples (48.5–50.0 °C);
  52.0 matches the S5 die reading.
- `RESULTS.md` S5 lists `gates/h1-engine-prefill-512.log` as landed; it is present but trimmed to
  head+tail (3.7 KB) — sufficient for the decode window, loses the arena internals.
- The top-level `engine.log` contains no 2026-10-25 entries (see §3) — the sitting's serving-side
  engine record is not in the archive.
- `gates/h1-bench.json`'s `gate_verdict` reads "incomplete … not a flip candidate this run" —
  expected for the one-arm H1 gate form (no baseline arm); a future reader should not misread it
  as a failure.
- TTFT 240.9 s sits ~3 % above the runbook's stated band (225–235 s); no retry/note was recorded
  (the retry rule applies to "a wild number"; noting for completeness).

## 10. Learnings for future agents

- **Archive layout:** `docs/m2-sessions/<date>-session-N/` holds RUNBOOK (pre-written capture
  commands), RESULTS (filled at session time, S5), engine/server logs, `telemetry.txt`, and
  `gates/`. The index is `docs/m2-sessions/README.md`.
- **The standing engine log is multi-day and per-profile** (`<data-dir>/strata-<profile>.log`):
  useful for state-over-time (per-start RAM/arena lines vs per-request rates), but NOT the
  managed-launch engine log — that path lives in the launch config under
  `~/.local/state/strata/launch/`, named in the server's argv (`h3-hard-kill.txt`'s before-block
  is where to find it).
- **Bench engine logs print `[step N: gpu=X ms]` per decode step** — the single most useful
  bounded-rate instrument: wall/token vs mean step time separates compute-bound decode from
  I/O-stalled decode in one line of arithmetic.
- **Numbers in `docs/QWEN36_METAL.md` span eras/builds/levers.** Always cite the section plus its
  date/build line; never merge numbers across sections (the MTP ladder and the ad-hoc live
  validation are different seats with different flags).
- **Session #4's three gates span two models** (q36 bench at S2; q3.8-q2_0 serving at S3/S4) —
  any rate comparison must first check which model a number belongs to.

## 11. Reviewer rulings at design approval (2026-10-25) and disposition

The spec review approved the analysis and ruled on the four open questions. Disposition of each
within this card:

1. **Swap-before (non-blocking).** If the sitting's S0 paste exists in the task chat, attach it;
   otherwise the label stays as-is. Disposition: the archive-side analysis in §4 already carries
   the `unverifiable-from-archives` label; the owner-side paste is not reachable from the sandbox,
   so the label stands. Nothing further in this card.
2. **Session #3 raw-log backfill (recommended when the operator is back).** Owner-side file, the
   single largest close for the position/lever axes. Disposition: out of this card (owner-side
   asset); recorded in `requirements.md` and in §8's spirit as the top follow-up.
3. **RESULTS.md S3 temperature correction — at the next touch of that file, NOT in this ticket.**
   The reviewer endorsed the out-of-scope rule explicitly. Disposition: no edit made to the Strata
   repo in this card; §9's discrepancy entry is the pointer the next RESULTS fill will follow.
4. **A docs-only `ANALYSIS.md` beside the session archive — a follow-up AFTER this card completes.**
   Owner-visible, no urgency. Disposition: deliberately not created in this card; if the owner
   wants it, it is a separate docs-only change carrying §2–§9 of this record.

The reviewer also endorsed the headline finding (depth's verified ~1.8× step-time growth covering
the whole 9.8–13.3 spread; the swap-pressure suspect bounded out for the decode window by the
wall-per-token ≈ GPU-step-time arithmetic) and flagged the next-sitting S0 capture list (§8) as
the actionable output — it rides into the next session's runbook fill, not into this card.

**Implementation note (branch state):** the card is analysis-only; the Strata feature branch
`feature/000713-bound-the-session-4` carries no commits beyond `main` and none are needed — no
code PR accompanies this card, by design and per the reviewer's rulings.
