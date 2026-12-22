# Requirements: Cascade-3 Reports Prefix-Cache Hits to the API

Repo: kingdonb/Strata fork only. PR title: `[Engine] Cascade-3: report prefix-cache hits to the API (RESUME n)`.
Baseline read from `main` @ `27721b6ee` (engine 0.1.90.1).

## Problem (measured)

On a prefix-cache hit the Cascade-3 engine logs `[c3] prefix_cache: hit 19016/19058 tokens` on stderr and reads
in ~0.4 s, but the API answer reports `usage.prompt_tokens_details.cached_tokens = 0` and
`timings.cache_n = 0`, with `prompt_n` = the whole prompt. A client (Hermes), a billing view and the Monitor's
Context gauge cannot see that the cache worked.

## Root cause (verified, not assumed)

The engine never prints the family's `RESUME <n>` line. The server-side story is subtler than assumed and was
verified by running the real server code (`main` @ `27721b6ee`):

- The `RESUME <n>` line (two branches in `terminal/serve/server.py`: `generate()` L3320 and `_control()` L1968)
  sets `engine.reused`. That feeds only the **Monitor's live gauge** (`metrics()["live"]["reused"]`, L6481) and
  the PP pacing (`read_to`).
- The **API's `cached_tokens` / `cache_n` do not come from the RESUME line.** They come from `engine.last`
  (`_parse_done`, L1530): `reused` is read only from the DONE line's own field 8, under a `len(f) >= 9` guard
  (the family's `DONE ... <finish> <drafts_accepted> <drafts_offered> <reused>` shape, engine 0.1.3+). The only
  other path is the `prompt_read` fallback (field 14), which Cascade-3's DONE does not carry.
- Probe (`/.scratch/resume-research/http_probe.py`, real `StrataEngine.generate` + `Service` + HTTP
  `/v1/chat/completions`, ByteTokenizer): a fake engine printing `RESUME 100` + the unchanged 5-field
  `DONE 4 200 40.0 30.0 stop` answers `cached_tokens = 0`, `cache_n = 0`, `prompt_n = full prompt`. The same
  run with `DONE 4 200 40.0 30.0 stop 0 0 100` (appended fields, positions of the first five unchanged)
  answers `cached_tokens = 100`, `cache_n = 100`, `prompt_n = prompt_tokens - 100`.

So printing `RESUME <n>` alone fixes the Monitor's live gauge but **cannot** make the API numbers honest. Every
family engine that prints `RESUME` also carries the count in its DONE (`nc_main.cpp` L465/L555,
`ncx_serve.inc`, `ncsy_serve.cpp`): Cascade-3 is the only one missing both.

## Goal

Cascade-3 tells the world about a prefix hit the same way its sibling engines do: a `RESUME <n>` line before the
request's first `PP`/`T` line, and the reused count in the request's `DONE` line — so the Monitor's Context
gauge, `usage.prompt_tokens_details.cached_tokens`, `timings.cache_n` and `timings.prompt_n` are all real.

## User stories

- As a client (Hermes), I read `usage.prompt_tokens_details.cached_tokens` on a second turn and see the tokens
  the engine reused, so I know the conversation cache works.
- As a billing view, I see `timings.cache_n` and `timings.prompt_n = prompt_tokens - cache_n`, so cached input
  is not accounted as a fresh read.
- As a Monitor user, I see the Context gauge's cached share light up live while a request runs.
- As an engine developer, I get the report from both serve backends (CUDA and the CPU reference) with the same
  protocol lines, and a miss changes nothing on the wire.

## Requirements

1. The serve session (`engine/src/cascade3/serve/c3_serve_proto.hpp`) gains a way for the step function to
   report the reused count for the running request before its first `PP`/`T` line; the session prints
   `RESUME <n>` once when `n > 0` and prints nothing when `n = 0`. One line per request at most.
2. `C3StepFn`'s signature does not change (another open branch changes it); the report goes through a new hook,
   following the `set_prefill_hooks` pattern.
3. The CUDA serve step (`GpuEngine::step`, `c3_main.cpp`) reports the count on a ring hit
   (`[c3] prefix_cache: hit ...`, ~L2609) and on a host_snap hit (`[c3] prefix_cache: host_snap hit ...`,
   ~L2640). A miss reports nothing.
4. The CPU reference step (`CpuEngine::step_impl`, `c3_main.cpp` ~L1417-1427) reports the same way, so both
   backends behave alike.
5. The `DONE` line carries the count the family's way — `... <finish> 0 0 <reused>` on a hit (appended fields,
   the first five fields keep their positions and bytes); on a miss and on the Metal serve (follow-up wiring)
   the DONE stays byte-for-byte what it is today. *(This requirement is the one decision this spec asks the
   user to confirm — see Open Questions; without it the API numbers cannot become real, per the root cause.)*
6. No edits under `engine/src/cascade3/metal/`, no edit to `terminal/serve/server.py` (the probe above proves
   the drop; the engine-only DONE field avoids touching it), no change to the session's parse or STOP/QUIT
   behavior.

## Acceptance criteria (Done when)

- `c3_serve_proto_test.cpp`: a fake step that reports 100 reused tokens makes the session print `RESUME 100`
  before the first `T` line; a step that reports 0 prints no `RESUME` line; the `DONE` line's first five fields
  are byte-for-byte what they were (a reporting request appends ` 0 0 100`, a silent request's DONE is
  byte-for-byte the old 6-field line). A second GEN after a reporting one resets the state (no stale RESUME,
  no stale DONE fields).
- A Python test beside `terminal/serve/test_cascade3_kind.py` with a fake engine that prints `RESUME 100`,
  `PP` lines, `T` lines and a `DONE` (9-field on the hit) through the real server paths: the API answer has
  `cached_tokens = 100` and `prompt_n = prompt_tokens - 100`; a miss case (no `RESUME`, short DONE) keeps
  `cached_tokens = 0`.
- On the sandbox Ada with the real pack: two turns of one conversation through the HTTP API; the second
  answer's `usage` and `timings` blocks and the engine's hit line are pasted in the PR; `cache_n` equals the
  hit line's first number.
- Fork check green. The PR lists what was run and what was not (Metal build, sm_120 on hardware, the real pack
  on chudmax, the full Python suite — none run).

## Non-goals

- Metal serve wiring (follow-up; `metal/` untouched, its DONE stays 6-field until then).
- Changing `server.py`, the first five DONE fields' meaning/positions, or any other family's protocol.
- Benchmark sweeps (chudmax's job); multi-turn history truncation behavior; the prefix-cache hit policy itself.

## Open Questions

1. **The DONE line (blocks acceptance criterion 2's API numbers).** Your brief said "do not change the DONE
   line", premised on the RESUME line reaching `cache_n` — the probe proves it does not (root-cause section).
   To make `cached_tokens`/`cache_n` real without touching `server.py`, the engine must append the family's
   three fields to the DONE. Options:
   - **A1 (recommended, and what the rest of this spec assumes):** append ` 0 0 <reused>` only when a hit was
     reported. A miss, and the Metal serve, keep today's exact 6-field DONE; a hit's line becomes the family's
     9-field shape (`_parse_done` reads field 8 under `len(f) >= 9`; every position stays valid).
   - **A2:** append ` 0 0 <reused>` always (constant 9-field DONE like NemoChonk; Metal's DONE grows with
     `0 0 0` until the follow-up wires it).
   - **C:** keep the DONE unchanged and instead make a minimal `server.py` edit that merges `engine.reused`
     into `engine.last` when the DONE lacks the field. Proven needed by the probe, but it edits upstream's
     file, which you asked to keep clean.
   - **B:** print `RESUME` only. The Monitor's live Context gauge works, but the API stays at 0 and your
     Python acceptance test would have to change to assert `live.reused` instead.
   May we proceed with A1?
2. If A1: the "DONE line byte-for-byte" acceptance line is amended as written in Acceptance criteria (first
   five fields byte-for-byte; appended fields on a hit only). Confirm that rewording is acceptable.
