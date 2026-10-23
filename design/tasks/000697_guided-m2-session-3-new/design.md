# Design: Guided M2 Session #3 — New UI Walkthrough + End-User Engine Checks

## Deliverables and homes

| # | Deliverable | Home |
|---|---|---|
| 1 | The runbook (written first) | `docs/M2_UI_SESSION_3_RUNBOOK.md` in the Strata repo (PR, `[Docs]` title) — the draft below is the content; implementation re-verifies it against the M2 checkout before pushing |
| 2 | The live guided session | the spec-task chat: the owner's hands on the M2, the agent interprets and adjusts; gemini/agy observe or participate at the owner's discretion |
| 3 | The results record | `docs/M2_UI_SESSION_3_RESULTS.md` in the Strata repo (PR, `[Docs]` title) + the runbook's results table filled; feeds the next roadmap ticket |

The session itself is the deliverable, not a ticket output that can be finished from the sandbox: the
implementation phase ends only after the live sitting and the results PR.

## How the session runs

The owner runs every paste on the M2 and pastes output (or screenshots) into the task chat. The agent reads
each result, says continue/stop/re-aim, and fills the results doc incrementally. Etiquette per step:
failure → note → continue, except the stated abort criteria. The runbook is written so a step can also be
done alone; the agent's job is interpretation and course corrections, not new commands on the fly (any
mid-session new command is recorded in the results doc as an improvisation).

## Feature/knob map (verified against the code, 2026-10-23)

| PR | Feature | Knob | Where the end-user sets it | The evidence the session records |
|---|---|---|---|---|
| #10 | FP16 KV cache | `--kv-f16` (engine arg) | Models → Expert mode → Expert settings → JSON tab (`args`) | load log `--kv-f16: KV caches fp16: … GB (fp32: …)`; decode glance; text differs from fp32 (documented, expected) |
| #11 | Associative scan + matrix-unit GEMMs | `STRATA_Q36M_GDN_WY=1`, `STRATA_Q36M_DENSE_MMA=1` (env) | same, JSON tab (`env`) | prefill glance on P2 (Monitor "Prefill this request" + the engine's `PP` lines); output sanity |
| #13 | T9-r1 multi-row split-K | `STRATA_Q36M_ATTN_ROWS=16` (max B=16 at H=16) + `STRATA_Q36M_DISPATCH_LOG=1` (env) | same | per-chunk stderr line `q36 dispatches: pos0=… nt=… attn=… gemv=… other=… total=…`; prefill glance |
| #15 | T8-r1 divergence prefix cache | default-on; A/B `STRATA_Q36M_PREFIX_RESET=1` (env) | default: nothing to set; A/B via the JSON tab | Monitor → Conversation cache + Recent requests "REUSED" column; engine log `prompt N tokens = R reused + X of Y read in …`; the stop/resume flow |

Plumbing verified: the per-model JSON tab ("Engine arguments and STRATA environment flags are editable
here") is validated host-side (`apps/host/server/native-settings.mjs` — env names must match
`STRATA_[A-Z0-9_]+`, args may not carry `--host/--port/--api-key`), saved into the run config
`strata-<model>.json` with a `.bak` (`native-control.mjs` `save()`), and applied at engine spawn —
`serve/server.py` merges `cfg["env"]` over `os.environ` (the config's env) before starting the engine. The
knobs are read once per engine process, so every toggle is: save → Unload → Load (a fresh engine process).
Shell-exported `STRATA_*` before `npm run serve` reaches the engine too (the fallback path).

Source-mode app ↔ repo contract: the app requires the repo folder to contain `setup.py`,
`tools/strata_mcp.py` and `serve/server.py` (our fork has all three), connects via `STRATA_NATIVE_REPO` or
Settings → Engine (the in-repo default path resolves wrong for the `apps/` layout — the env var is the
reliable way), spawns `python tools/strata_mcp.py` for catalog/install and
`python serve/server.py --engine strata --config … --port …` per loaded model, and runs the **checkout's own
engine build** (setup writes the real exe path; `metal/setup_mac.py` builds into `build-metal` — the same
directory session #2's S1 builds). The packaged app's feed engine (`component:strata-engine`) would NOT
carry our PRs — the session runs the app from the checkout, never the installed 0.2.0 app alone.

## UI knowledge (from the sandbox preview, `npm run preview:ui`, and the source)

- **Onboarding**: Welcome → Your model → Prepare → Make it yours → Chat; expert skip = "Go straight to the
  app". Shown on first launch only; an installed model skips it.
- **Models**: Model family picker, VERSION cards, Conversation context, COMPUTER USE ("Leave 20% for my
  work" / "Full performance"), Read pictures toggle, Load/Unload, "This computer" memory bars, "Other local
  models…". Expert mode reveals "Expert settings" (per-model settings incl. the JSON tab) once a version is
  installed. Note: the "Context memory" KV-format and Low-RAM selectors are Flash-Next settings — Qwen3.6's
  engine path ignores them (setup warns); the runbook says leave them alone.
- **Chat**: starter prompts fill the composer; Send; **Stop** button while streaming (the T8 stop/resume
  driver); model picker in the toolbar.
- **Monitor**: Model state; Speed ("Decode now" / "Prefill this request" tok/s + a 60-second sparkline);
  GPU/temp; Context fill; **Recent requests table with a REUSED column**; **Conversation cache** section
  ("N of M prompt tokens reused"). A "Save Monitor screenshot" button exists. Some panels are CUDA-specific
  and may be absent on the Mac — record which (a UI note, not a bug).
- **Settings** dialog: Appearance, Models, Tools, Storage, **Engine** (repo connection in source mode +
  Diagnostics → "View logs" / "Save logs"), About.
- The engine log surfaces in Diagnostics → View logs (`/api/native/logs`); "Save logs" writes the file the
  results record cites.

## Tenant statuses at planning time (verified from git, 2026-10-23)

| Tenant | Status | Evidence |
|---|---|---|
| PR #10 `--kv-f16` | merged on `main` (`3f9900c1`) | `docs/QWEN36_METAL.md` §9 |
| PR #11 GDN WY + MMA | merged on `main` | §10 (opt-in verdict stands) |
| PR #13 T9-r1 + counter | merged on `main` | §6 (M2 numbers recorded) |
| PR #15 T8-r1 restore | merged on `main` | §2.2 (ticket-level M2 run recorded) |
| The 0.2.0 app UI | on `main` under `apps/host`, never smoke-tested by us | `apps/host` (0.2.0 merge `b88d63f5`) |

Sandbox rehearsal done at planning time: `npm ci` + `npm run build` + `npm run check` pass in
`apps/host` (Node v24.22.0); `npm run preview:ui` walkthrough taken (screenshots in this task's
`screenshots/`); `npm test` = 824 tests, 735 pass, **1 fail** (`tests/timeskip-real.test.mjs:119`,
environment-sensitive agent-runner timing — recorded, not blocking, not ours to fix here).

---

# The runbook (deliverable draft)

One sitting, one paste or one click-path per step, every result lands in the results record (§ Results),
not in prose. The four PR features are exercised from the end-user seat: the app's own per-model settings
carry the knobs, the app's own Monitor and engine-log views carry the evidence. Informal only — the moment
a step wants a bigger measurement, the wish goes into the results record and the step ends.

## S0 — Preconditions — ~5 min

```bash
export Q36_MODEL=/Users/yebyen/w/Strata-data/models/qwen36/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
export REPO=$HOME/w/Strata
date '+session start: %Y-%m-%d %H:%M %Z'; sysctl vm.swapusage
pgrep -xl "Google Chrome" || echo "Chrome: closed"
node --version; git -C $REPO rev-parse HEAD; git -C $REPO status -s | wc -l
ls -l $REPO/build-metal/strata; ls -l "$Q36_MODEL"
ls $REPO/setup.py $REPO/tools/strata_mcp.py $REPO/serve/server.py
```

Expected: node ≥ v24.12.0 (else stop and resolve Open Question 2 first); a SHA at `3f9900c1` or newer on
`main` (else pull first); the three repo files listed; the binary and model present. Chrome closed if open.
Record: date, swap before, SHA + dirty count, binary mtime/size, model file + quant.
Abort: none — this is a record.

## S1 — Engine build + compile test — ~10 min

```bash
cmake --build $REPO/build-metal && $REPO/build-metal/q36_compile_test
```

(session #2's S1 verbatim.) Expected: the build completes; the compile test creates all pipelines
(split-K, folded, and the f16 lib's among them). This build is what the app will run.
Abort: any compile error or failed pipeline creation → stop the whole session; record the failing line.

## S2 — App build + its tests — ~10 min

```bash
cd $REPO/apps/host && npm ci && npm run build && npm test
```

Expected: install and build complete; the suite passes (known planning-time state: 824 tests, 1
environment-sensitive fail in `timeskip-real`). Abort rules: a build or typecheck failure → stop the UI
track, record; one or two red tests → record which, continue (the session does not fix the app); more red
than that → record the summary, continue only if the chat path is among the green.

## S3 — Launch + connect — ~10 min

```bash
export STRATA_NATIVE_REPO=$REPO
cd $REPO/apps/host && npm run serve
```

Open http://127.0.0.1:8791 in a browser. Expected: the app loads; Settings → Engine shows the connected
folder (fix it there if the env var did not take — "Choose the Strata repository folder containing setup.py
and tools/strata_mcp.py." is the error to watch); the Models screen shows the M2's memory. Keep this
terminal in front — `npm run serve` must stay running.
Abort: the app will not start → paste the error; one fix attempt (port conflict, stale dist); still down →
record and decide with the owner whether the session continues terminal-only (the UI gate defers).

## S4 — First-look tour (smoke, notes only) — ~15 min

Walk once, record impressions: onboarding (if shown — take "Go straight to the app" if the model is already
installed), Models, Chat (starter prompt fills the composer), Monitor, Settings tabs. Look for: broken
layouts, dead buttons, missing Mac panels (the CUDA-specific Monitor tiles), anything confusing.
No fixes, no deep-dives — one pass, notes only. This is Gate 0's qualitative half.

## S5 — Adopt + load the model (the session's biggest fork) — ~15 min

Models → Model family → Qwen3.6-35B-A3B → the UD-Q2_K_XL version card. Point the model folder at
`$Q36_MODEL`'s folder (the existing-files path; the installer "checks and reuses matching native
files/shards"). Watch the job.

- **Fork A (expected)**: it reuses the file — no download — and the job completes ("Load it from
  Models."). Then Load model. Expected: ready in a minute or two; the engine log (Diagnostics → View logs)
  shows the start from the checkout's build — record the exe path and the startup lines (memory/fit).
  Record the config's context and whether `--prefill` is already in its args (Expert settings → JSON tab).
- **Fork B**: it insists on a re-download → record it as a finding; the owner decides live: accept (the
  download runs in the background; the engine gates proceed via the terminal serve path meanwhile — the
  session's engine evidence does not depend on the UI) or defer the UI gate to another sitting.

Abort: the load errors → the log's last lines are the record; one retry after a fresh Unload; then
record-and-decide.

## S6 — Gate 1: the UI loads a model and completes a conversation — ~10 min

New chat → send **P1** ("What is the delta rule in a gated linear attention model? Answer in three
sentences."). Expected: a reply completes; Monitor shows the request row and "Decode now".
Record: reply ok, decode glance (tok/s), anything odd in the UI.
Abort: no reply or an error → paste the log; one retry; then record-and-decide.

## S7 — Gate 2: T8-r1 stop/resume, no hang, no garbage — ~10 min

Same chat: send **P2** (the ~1.5–2k-token paste + "Summarize this in five bullet points."), let the reply
start, press **Stop** mid-reply. Then send **P3** ("Now go deeper on bullet 2 — what would you measure
first?").

Expected: P3 completes normally — no hang, no garbage text. Evidence, in order of preference: Monitor →
Conversation cache shows the follow-up reused prompt tokens (Recent requests' REUSED > 0); the engine log
line `prompt N tokens = R reused + X of Y read in …` with R > 0 (the checkpoint restore).
Abort: a hang (no tokens for minutes — the read watchdog's engine_silence_s is the ceiling) or garbage
output → stop the T8 tenant, record the log — a bug finding, not a pass.

## S8 — Gate 3: the T9-r1 dispatch counter during a chunk prefill — ~10 min

Expert mode → Expert settings → JSON tab: add `"STRATA_Q36M_DISPATCH_LOG": "1"` to `env` (merge, keep the
rest); if `--prefill` is not in `args`, add `"--prefill","auto"` (the §6 parity-verified chunk). Save →
Unload → Load (knobs are read once per process). Send P2 again.

Expected: Diagnostics → View logs shows one line per chunk:
`q36 dispatches: pos0=… nt=… attn=… gemv=… other=… total=…` — plausible = all three buckets > 0 and they
sum to total; record one line verbatim (the recorded M2 bases: per 512-token chunk, ~11.2k dispatches
knob-unset, ~1.6k with `ATTN_ROWS=16`).
Abort: no lines → the env did not reach the engine (check the log's start; retry once with the var exported
in S3's terminal before `npm run serve`); still nothing → gate fails-as-blocked, record.

## S9 — The feel block: one lever at a time, before/after glance — ~45 min

The same three fixed prompts every time (P1, P2, P3). Per lever: set the knob (JSON tab) → Save → Unload →
Load → run P1/P2/P3 → glance (Monitor "Decode now" / "Prefill this request", the engine `PP` lines, the
wall clock) → verdict: better / same / worse / can't tell → quality read: do the outputs stay coherent?
One knob at a time; note each verdict in the results table; a wish for a bigger measurement goes to the
results record, never into a run.

1. **T9-r1 multi-row**: `env` += `"STRATA_Q36M_ATTN_ROWS": "16"` (dispatch counter stays on — the count
   line should drop toward the recorded ~1,610/chunk class).
2. **Associative scan + MMA**: `env` += `"STRATA_Q36M_GDN_WY": "1"`, `"STRATA_Q36M_DENSE_MMA": "1"`.
   Prefill glance on P2; outputs may drift slightly (the measured-error-bound path) — coherent is the bar.
3. **FP16 KV cache**: `args` += `"--kv-f16"`. Record the load log's `--kv-f16: KV caches fp16: … GB
   (fp32: …)` line; decode glance on P1/P3; compare P1's text against S6's (documented drift, not a bug).
4. **T8 A/B (last, optional)**: `env` += `"STRATA_Q36M_PREFIX_RESET": "1"` → repeat S7's stop/resume — the
   follow-up's REUSED should drop to ~0 and its TTFT feel worsens → remove the env, restore, confirm the
   reuse returns. This is what the feature buys, felt.

Drop order under overrun: 4 → 3 → 2 → 1; the gates (S6–S8) never drop.

## S10 — State capture + results fill — ~10 min

One paste (S0's minus the export): date/time, swap after, hot temperature reading, Chrome state. Fill the
results table; Diagnostics → View logs → **Save logs** — the saved file is the record's evidence. Hard-stop
check against start + 2.5 h.

## Results table template (fill at session time)

Every verdict is traceable to the saved diagnostics file or a screenshot; informal timings are labeled as
glances, never as measurements.

| # | Step | What it records | Verdict / value |
|---|---|---|---|
| 1 | S1/S2 | build + tests pass (test counts, any reds named) | |
| 2 | S3/S4 | app launches; tour notes (what worked / felt off / missing on Mac) | |
| 3 | S5 | model adopted (fork A/B), load time, config args incl. `--prefill` | |
| 4 | S6 | Gate 1: conversation completed; decode glance | |
| 5 | S7 | Gate 2: stop/resume clean; REUSED / the log's reused+read line | |
| 6 | S8 | Gate 3: the dispatch line verbatim; plausibility | |
| 7 | S9.1 | ATTN_ROWS=16: prefill glance + dispatch line | better/same/worse/can't tell |
| 8 | S9.2 | GDN_WY + MMA: prefill glance + output sanity | better/same/worse/can't tell |
| 9 | S9.3 | `--kv-f16`: the KV memory line + decode glance + text drift sane | better/same/worse/can't tell |
| 10 | S9.4 | PREFIX_RESET A/B: follow-up TTFT with/without reuse | |
| 11 | S10 | machine state after; diagnostics file saved | |

## Clock

S0 5 + S1 10 + S2 10 + S3 10 + S4 15 + S5 15 + S6 10 + S7 10 + S8 10 + S9 45 + S10 10 ≈ **150 min full
form**; short form (S0, S1, S3, S5, S6, S7, S8, S10 ≈ 90 min) when the owner's window is short — S9 and the
tour details drop first. Hard stop: **start + 150 min**. The owner's hands-on is the pastes and the
click-paths; the agent carries the interpretation.

## Notes for the implementing agent (what discovery cost)

- The knob plumbing is the session's backbone: JSON tab → run config `args`/`env` → `serve/server.py`'s
  engine env merge → knobs read once per process. Verified at `apps/host/server/native-settings.mjs`
  (validation), `native-control.mjs` `save()` (the `.bak` write) and `serve/server.py` (~L3093, the merge).
- The app requires the repo to carry `setup.py` + `tools/strata_mcp.py` + `serve/server.py`; the in-repo
  default repo path is wrong, so `STRATA_NATIVE_REPO` (or Settings → Engine) is mandatory in source mode.
- The app runs the checkout's own engine build in source mode — the packaged feed engine would not carry
  the four PRs. Never let the session drift to the installed 0.2.0 app.
- Monitor's Recent requests/REUSED and Conversation cache come from `serve/server.py`'s RESUME parsing —
  our engine supplies it; an engine too old prints nothing there (a quick staleness tell).
- The `timeskip-real` test failure is pre-existing and environment-sensitive (agent-runner process kill
  timing); do not fix it in this ticket and do not let it block S2.
- The session is chat-mediated: every owner paste lands in the task chat; the results doc is written
  incrementally during the sitting, not after.

## Implementation notes (2026-10-23, runbook written and pushed)

1. **Catalog-vs-model discovery (changes S5).** The app's Qwen3.6 catalog carries only UD-Q4_K_XL /
   UD-Q6_K_XL / Q8_0 (`setup.py` `OWN_PATH_FAMILIES`) — the M2's existing `UD-Q2_K_XL.gguf` is not a
   version card, and Q4 (22.9 GB) would stream experts from the SSD on 24 GB and bury every glance. The
   runbook's S5 instead adopts the Q2 the way the app itself models installations: a run config is the
   interface — any `strata-<tag>.json` in the repo root is an installed model (`tools/strata_mcp.py`
   `configs()`/`describe_config()`; `engineRefusal` only blocks catalog sizes that need a newer engine, so
   an off-catalog config loads). The runbook spells the config verbatim (the recorded session #2
   invocation: `--native <model> --ctx 8192 --prefill auto`, exe = the fresh `build-metal/strata`). The
   app assigns its own port/key at load (`native-control.mjs` L220), so the config needs no port. This
   resolves planning Open Question 1 by design (no re-download, no catalog dependency); the fallback fork
   (catalog download or terminal-only) stays in the runbook for if the adopted config misbehaves.
   **Verified end-to-end in code**: `tools/strata_mcp.py` `installed()` maps every repo-root
   `strata-*.json` through `describe_config()` with no catalog filter (model id = the filename's tag;
   `ready` = the config's exe + named .gguf files exist); `engineRefusal` only blocks catalog sizes that
   need a newer engine, so the off-catalog `q2_0` id loads. The app overrides the config's port/key at
   load (`native-control.mjs` L220). One nuance recorded: the Mac source build writes
   `build-metal/BUILD.json`, so the MCP's `engine_info()` reads version null — cosmetic (the app may show
   an engine-notice), and the catalog's Q4/Q6/Q8 cards may refuse for engine-version reasons; the adopted
   config is unaffected.
2. **Evidence routing correction (changes S7/S8's evidence paths).** The engine's stderr (the
   `q36 dispatches: …` lines, the `--kv-f16` memory line, the `STRATA_Q36M_ATTN_ROWS=16: …` notice) goes
   to the engine's log **file** — the run config's `"log"` path (`StrataEngine` spawns with
   `stderr=self.log`, `serve/server.py` ~L87), NOT the app's Engine-logs dialog, which captures
   `serve/server.py`'s own stdout/stderr only. The per-request numbers (reused, tok/s) reach the UI
   through `/metrics` → Monitor's Recent requests + Conversation cache. The design draft's S7 line
   `prompt N tokens = R reused + …` is the generic engine's log format; the Metal engine reports reuse
   via the DONE line's `eval_start` field, which the UI surfaces in the Conversation cache section. The
   runbook routes each piece of evidence accordingly (a `grep` one-liner for the engine file; the Monitor
   for request numbers).
3. **SK engagement semantics (S9.1's extra knob).** The multi-row row-block only engages where split-K
   runs — forced by `STRATA_Q36M_ATTN_SK=1` or past pos 8,192 (`q36_metal.cpp` L522/L533,
   `SK_TG_CAP = 8192`). At the session's `--ctx 8192` the ATTN_ROWS effect needs the SK knob set too; the
   runbook sets both and says why (SK forced at short context is the §6 parity-blessed configuration).
4. **Exact app test counts** (the reviewer nit): 824 tests — 735 pass, 1 fail
   (`timeskip-real.test.mjs:119`), 88 skipped, 0 cancelled. Recorded in the runbook's S2 and carried into
   the results template's row 1.
5. The runbook lives at `docs/M2_UI_SESSION_3_RUNBOOK.md` (Strata, branch
   `feature/000697-guided-m2-session-3-new`) — the design draft above remains the planning record; where
   the two differ, the runbook is the corrected text and notes 1–3 here say why.
6. **Out-of-scope scan (runbook, 2026-10-23)**: clean — every benchmark/scoreboard/ablation mention is an
   explicit exclusion; no default flips; no code fixes; the JSON config example parses and its args match
   the recorded session #2 invocation. The final scan (incl. the results record) stays task 7, after the
   sitting.
