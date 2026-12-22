# Design: Cascade-3 Reports Prefix-Cache Hits to the API

Baseline `main` @ `27721b6ee`. Line numbers below drift; each site is named by symbol and current line.

## Data flow after the change

```mermaid
sequenceDiagram
    participant S as server.py (StrataEngine)
    participant Se as C3ServeSession
    participant E as GpuEngine / CpuEngine step
    S->>Se: GEN <max_new> ... <ids>
    E->>E: ring / host_snap lookup
    alt hit (reuse > 0)
        E->>Se: resume hook (reuse) [new]
        Se->>S: RESUME reuse (before any PP/T)
        Note over S: engine.reused = reuse (live gauge, pacing)
    end
    E->>Se: PP lines (chunks), T lines
    E->>Se: step ends
    Se->>S: DONE made pt pms dms finish [ 0 0 reuse (hit only)]
    Note over S: _parse_done len(f)>=9 reads reused=f[8]
    S->>S: request_stats -> request_timings: cache_n=reuse, prompt_n=pt-reuse
    S-->>S: usage.prompt_tokens_details.cached_tokens = cache_n
```

## Changes

### 1. `engine/src/cascade3/serve/c3_serve_proto.hpp` (the session)

- Public on `C3ServeSession` (beside `request_stop`):

```cpp
// The step's resume report: the prefix cache's reused count for the running request (the
// family's RESUME line, ncx_serve.inc's shape).  The engine calls it from the step during
// the prefill, before its first PP line, so the line lands before every PP and T.  n = 0
// (a miss) prints nothing; one GEN prints at most one line.
void report_reused(size_t n) {
    if (n == 0 || resume_said_) return;
    resume_said_ = true;
    reused_ = n;
    say("RESUME " + std::to_string(n));
}
```

- Members `bool resume_said_ = false;` and `size_t reused_ = 0;`. `run_gen` resets both right after
  `c3_parse_gen` succeeds (L321-327 area) — before the first step call — so a later GEN cannot inherit them.
- `emit_done` (L404-409) appends the family's fields when `reused_ > 0`:

```cpp
if (reused_ > 0)
    std::snprintf(buf, sizeof buf, "DONE %d %zu %.2f %.2f %s 0 0 %zu", ..., reused_);
else
    /* today's exact format */;
```

  A hit's line becomes `DONE <made> <pt> <pms> <dms> <finish> 0 0 <reused>`; a miss, the Metal serve (no report
  wired) and every existing test's DONE stay byte-identical. `emit_done` serves the stop-before-step,
  prefill-only and stopped paths too, so a request that hit and was then stopped still reports honestly.
- `C3StepFn` is not touched (another open branch changes its signature).

### 2. `engine/src/cascade3/c3_main.cpp` (the engines and the serve wiring)

- Beside `set_prefill_hooks` on both `CpuEngine` (L1391-1394) and `GpuEngine` (L2513-2516), add the same-shape
  setter, defaulting to empty (the parity, golden and dump paths never set it — no output changes there):

```cpp
// The serve's resume report (the family's RESUME line): called once per prefill from the
// step, at the hit, before the chunk loop's first PP.
void set_resume_hook(std::function<void(size_t)> report) { resume_report_ = std::move(report); }
std::function<void(size_t)> resume_report_;   // next to prefill_progress_
```

- Report sites (each right after a successful restore, where the hit log is printed; guarded
  `if (resume_report_) resume_report_(reuse);`):
  - `CpuEngine::step_impl`, ring hit after `restore_slot_checkpoint_` (L1422-1427).
  - `GpuEngine::step`, ring hit after `c3_gpu_bridge_set_kv_pos` (L2607-2613).
  - `GpuEngine::step`, host_snap hit after `restore_host_snap_` returns true (L2636-2650) — report
    `snap_reuse`, not the ring's `reuse` (the two lookups are exclusive: the ring branch's `else` holds the
    snap lookup, so at most one report per request; the session's `resume_said_` guard is belt and braces).
- The serve wiring in `run_serve_gpu` (session at L4403, hooks at L4411-4418) and `run_serve_cpu` (session at
  L4764, hooks at L4769-4776): after `set_prefill_hooks`, add
  `engine.set_resume_hook([&session](size_t n) { session.report_reused(n); });`. The hook fires on the
  session's own thread (the step runs inside `run_gen`), so `report_reused` needs no locking.
- `run_serve_metal` (L4688-4700) is not wired and not changed: the Metal engine lives in `metal/` (untouchable
  this PR) and its step never reports, so Metal's wire behavior is byte-identical until the follow-up.

### 3. `terminal/serve/` — no code changes

`_parse_done` (server.py L1530) already reads field 8 under `len(f) >= 9`; `request_stats` (`server_parts/core.py`
L437) takes `reused` from the first segment; `request_timings` (L413) computes
`cache_n = reused`, `prompt_n = max(0, prompt_tokens - cache_n)`; the OpenAI/Anthropic/Responses usage blocks and
`prometheus.py`'s `llamacpp:prompt_tokens_cached_total` all read the same chain. Verified end to end by the
probe (see requirements.md). The Monitor's live gauge picks up `RESUME` via the existing `generate()` branch.

Consequence, same shape as every family engine: on a hit request `prompt_ms` covers restore + suffix while
`prompt_n` excludes the reused prefix, so the API's `prompt_per_second` is computed over the freshly read
tokens only. For the measured example (19016/19058 in 0.4 s): `prompt_n = 42`, not a defect.

### 4. `docs/CASCADE3.md`

Extend "Serving it: prefill progress and a mid-prompt stop" (L272-280): document the `RESUME <n>` line (only
when `n > 0`, before the first `PP`), and the DONE's appended `0 0 <reused>` on a hit. Plain words, short
sentences, the docs' style.

## Tests

### C++ — `engine/src/cascade3/serve/c3_serve_proto_test.cpp` (new `t_resume_report`, wired into `main`)

The `t_stop` pattern (L248-262): build the step first capturing `C3ServeSession* sess = nullptr`, construct the
session, assign `sess = &s`. The fake step reports `sess->report_reused(100)` on the prefill call
(`generated.empty()`), then hands out scripted tokens.

- Report 100: the line after `READY ...` is `RESUME 100`; it precedes the first `T` line (the session's own
  PP lines do not exist — the host prints those, so the C++ test asserts the T ordering and the wiring proves
  the PP ordering; the sandbox smoke shows RESUME before the first PP in the engine's real stdout).
- The hit DONE: fields[0..4] byte-for-byte the old shape, fields size 9, `fields[5]=="0"`, `fields[6]=="0"`,
  `fields[7]=="100"`.
- A step that reports 0 (or never reports): no `RESUME` line anywhere (`count_lines(out, "RESUME ") == 0`) and
  the DONE is the exact old 6-field line (the existing `check_done` helper keeps passing unchanged).
- A second GEN after a reporting one (miss): no `RESUME`, short DONE — the per-GEN reset works.

### Python — `terminal/serve/test_cascade3_resume.py` (beside `test_cascade3_kind.py`)

The `LiveRate`/`UsageAndStatus` pattern (`test_server.py` L3947, L4789): a real `StrataEngine` built with
`__new__`, `proc` faked (`SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)`), canned lines in
`engine.lines` (`RESUME 100`, `PP 200 200 10.0 10.0`, `T 111`, `DONE 4 200 40.0 30.0 stop 0 0 100`), then
`Service(engine, ByteTokenizer(), ChatTemplate(ROOT / "chat_template.jinja"))` + `serve(svc, port=0)` and a
`/v1/chat/completions` POST with a prompt longer than 100 tokens ("word " * 300 ≈ 1743 tokens).

- The hit case: `usage.prompt_tokens_details.cached_tokens == 100`, `timings.cache_n == 100`,
  `timings.prompt_n == usage.prompt_tokens - 100`.
- The miss case (fresh engine, `DONE 4 200 40.0 30.0 stop`, no RESUME): `cached_tokens == 0`, `prompt_n ==
  prompt_tokens`.
- This runs the real `_run` → `request_stats` → `request_timings` → usage chain, so it is the proof the
  user's Done-when asks for. (The probe in `/.scratch/resume-research/http_probe.py` already passes case 1 and
  case 2 against `main` @ `27721b6ee` with the fake DONE; the PR must not re-run from `.scratch` — the test
  file replaces it.)

## Alternatives considered

- **Session prints nothing; the engine prints RESUME directly to stdout from its own hook** (pure
  `set_prefill_hooks` symmetry): rejected — the Done-when says *the session* prints it, and a stdout print
  bypasses the session's stream, which the C++ test observes via `std::ostringstream out`.
- **Growing the DONE to carry `prompt_read`** (field 14): rejected — needs 9 filler fields and a float, more
  churn for the same number.
- **server.py merge of `engine.reused`** (option C in requirements): kept as the fallback if the user vetoes
  the DONE append; it works (the probe's numbers prove the merge point) but edits upstream's file.
- **Doing nothing beyond RESUME** (option B): rejected as the plan of record — it leaves the user's own
  acceptance test (API shows 100) failing, per the root-cause probe.

## Learnings for the next agent

- The family protocol pairs two carriers for the same number: `RESUME <n>` (live, before PP/T) and the DONE's
  `reused` field (f[8], engine 0.1.3+). server.py's API accounting reads ONLY the DONE field; the RESUME line
  feeds `engine.reused` (Monitor live gauge) and PP pacing. Cascade-3 was missing both.
- `_parse_done` is field-count-guarded (`len(f) >= 9/11/14/15/16`): appending fields at the end of a DONE line
  is position-safe; changing or inserting before existing fields is not.
- `C3ServeSession` is shared by the CPU, CUDA and Metal serve paths (all three construct it in `c3_main.cpp`);
  anything the session changes affects Metal's wire output unless gated — hence the append-on-report design.
- The C++ test harness patterns to copy: `feed()`/`scripted_step()`/`check_done` for the simple shape, the
  `sess = &s` pointer pattern for steps that must call back into the session, `check_done` asserts
  `f.size() == 6` (do not loosen it; add a 9-field check in the new test instead).
- The Python test patterns to copy: bare `StrataEngine.__new__` + `engine.lines` canned lines drives the real
  `generate()` line loop (used by `test_live_reused_is_the_resumed_prefix`); `Service` + `serve(svc, port=0)`
  + `urllib` POST gives the full API path (used by `UsageAndStatus`).
- A turn here can end after ~25 tool calls: write findings under `.scratch/` as you go (this spec's probes live
  in `.scratch/resume-research/` — delete it before committing), tick tasks as each lands, and end every turn
  with one line naming the next step.
