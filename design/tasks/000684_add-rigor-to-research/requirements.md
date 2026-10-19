# Requirements: Add Rigor to Unsloth vs Strata Metal Qwen3.6 Research

## Background

Gemini-3.8-Flash authored two documents that now drive Phase 2 of the Qwen3.6-35B-A3B Metal work:

1. `docs/QWEN36_METAL_ROADMAP.md` (in this repo) — Phase 2 initiatives T8–T11, benchmarked against Unsloth.
2. The NockNock knowledge-base article `docs/kb/how-to-strata-vs-unsloth-qwen36-metal-benchmarks.md` in **urmanac/nocknock** (the "sovereign AI" narrative repo).

Review of the commit history and the Strata tree shows several claims were already walked back in NockNock commit `b7806f1` (MTP attribution, "static 8,192 KV table"), but others remain standing and misquote or contradict the measured record in `docs/QWEN36_METAL.md` (e.g. the Layer 1/2 speedup text vs the §10 bench table), and T8 proposes work (prefix caching) the engine has had since T0.

The user asks three research questions the documents leave half-answered:
- What makes Unsloth's implementation faster than ours?
- What have we done that they haven't?
- Is a combined implementation possible (Unsloth-speed prefill for Qwen3.6-35B-A3B-MTP, extended to 16k–32k context on 24 GB without memory blowups alongside Chrome and other heavy macOS apps)?

There will be no pull request to NockNock — Gemini owns that article and fixes it himself. The review ships as a document in the local Strata fork, referring to the NockNock repo by name, written in the voice of a journal referee ("Reviewer Number 2"): a reality check and numbered instructions, not a rewritten article.

## Resolved Inputs (from the user, 2026-10-19)

- **Unsloth runtime identified** from About/API screenshots: **Unsloth Desktop v0.1.909-beta** (package 2026.10.7), engine **llama.cpp b11724-mix-c208e5f** (the `unslothai` fork's "mix" build), audio.cpp v0.9.2-unsloth.1, Apple M2 24 GiB. The API page shows three request records whose durations and tok/s (31.2 / 23.8 / 19.9) match the article's numbers exactly.
- **The 8,192 ctx in Test 2 was the "Auto" choice** — the user selected Auto and Unsloth settled on 8,192 from its own sizing math under active desktop load. This confirms the article's walk-back framing as plausible *policy*, while disproving it as an *engine ceiling* (see next).
- **The 32k experiment (user-run, 2026-10-19 ~4:21–4:28 PM)**: context manually raised (32.8k limit); loaded with Chrome **closed** — one yellow warning, otherwise no issue, confirming 24 GB holds 32k. Bringing Chrome back produced the contention spike (CPU 99%, RAM 94% Warning, swap 1.09 → 5.91 GB in ~1 min, 204°F, decode down to 14.4 tok/s at only ~2.2k context). The follow-up request then **recovered**: 21.2 tok/s sustained across 5,020 generated tokens from ~6.3k to ~11.3k depth with Chrome open, 5,850 prefix-cache hits on the follow-up prompt, small-delta prefill 136 tok/s (~447 fresh tokens @ 3.29 s). Decode throughput is contention-sensitive and recovers; at ~11.3k depth Unsloth currently out-decodes Strata's best recorded all-levers numbers.
- **The engine build is identified down to its recipe**: `b11724-mix-c208e5f` = upstream llama.cpp b11724 + 20 pinned commits, enumerated on the release page (`unslothai/llama.cpp/releases/tag/b11724-mix-c208e5f`, published 2026-10-19 16:12 UTC). No pin touches Metal's compute path (the MoE prefetch/cache work is CUDA-only and explicitly notes "Metal takes the existing path"), so the benchmark's ~260 tok/s prefill and 21–31 tok/s decode are **upstream ggml-metal kernel quality plus the model card's flags**.
- **The model card settles the geometry** (`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`): arch `qwen35moe`; 40 layers (30 GDN: 32 V / 16 QK heads D=128; 10 gated attention: 16 Q / 2 KV heads D=256 → the "8x KV" figure is verified as H/HKV = 8 exactly); 256 experts (8 routed + 1 shared, dim 512); vocab 248,320; 262k native context. The card says MTP works on Mac via Studio auto-settings (recipe `--spec-type draft-mtp --spec-draft-n-max 2`) but **MTP is unsupported with `-np > 1`** — and the benchmark session showed 4 slots, so whether MTP was active reduces to one engine-log line.
- **The M2 is available for measurements** during implementation (the user is on it; Gemini can execute test runs for us once the implementation branch is pushed).
- **Do not edit the NockNock article.** Feedback is a referee report Gemini can act on. Narrative framing may be tightened *in the referee report and in our own response article* — never by rewriting his text.
- **Tone**: realistic but positive. The review must squarely address "maybe Unsloth is already doing the best that can be done" — including the honest possibility that using Unsloth Desktop is the right answer for users who don't need Strata's guarantees — while laying out the bounded, evidence-backed path where Strata still has something to add.

## User Stories

### US1 — Claim-by-claim fact check
As the maintainer, I want every technical claim in both documents audited against the recorded measurements, so the sovereign-AI narrative only repeats what was actually measured.

**Acceptance criteria:**
- [ ] A review document exists in Strata covering both documents claim-by-claim, each claim labeled with one verdict: `Verified`, `Misquoted`, `Unverified hypothesis`, `Refuted`, or `Stale baseline`.
- [ ] Every corrected number cites its source (`docs/QWEN36_METAL.md` section, commit SHA, build, hardware, date) or is explicitly marked "unconfirmed static analysis" per `CONTRIBUTING.md`.
- [ ] The review's verdict table covers at minimum: the WY-scan and dense-MMA speedup numbers, the dispatch-count estimate, the 8,192-context attribution (now with the Auto + 32k evidence), the MTP attribution, the "~25 tok/s" Strata prefill baseline, the T8 prefix-caching proposal, the "8x KV bandwidth" figure, and the layer/kernel-count claims.
- [ ] The review also evaluates the *new* 32k evidence honestly: what it proves (engine loads 32k; prefill depth-independent), what it does not (the 14.4 tok/s attribution), and what clean rerun would settle it.
- [ ] Nothing in the review is asserted without a measurement, a recorded source, or the static-analysis label.

### US2 — True current baseline, measured
As the maintainer, I want the real current Strata prefill/decode numbers (all levers on) measured on the M2, so the "10× gap" claim stops being measured against a stale bringup number.

**Acceptance criteria:**
- [ ] The ready-to-run command blocks (the §6 `q36_prefill_bench.py` matrix with all levers on, the T6 GQA-fold A/B, a prefix-cache reuse measurement) are prepared with a table of expected metrics.
- [ ] The measurements are executed on the M2 during implementation (Gemini/user executes; results recorded with hardware, build, and date). Anything that could not be run is labeled "pending M2 run" — never projected.
- [ ] The review restates the Unsloth-vs-Strata prefill gap against the fresh baseline, or states explicitly that the re-baseline is pending.
- [ ] A controlled 32k decode comparison (cool machine, Chrome closed, matched positions) is specified and run if time allows; otherwise the confounded 14.4 tok/s is reported as such, with the rerun as an explicit referee instruction.

### US3 — Corrected Phase 2 roadmap
As the maintainer, I want the T8–T11 roadmap revised so tickets are honest, gated, and ordered by measured impact, and so the three research questions get direct answers.

**Acceptance criteria:**
- [ ] T8 is reframed: prefix caching already exists since T0 (`q36_metal.cpp` prefix matching, `docs/QWEN36_METAL.md` §2.2); the ticket becomes verify/measure/persist, not "implement".
- [ ] T9 resolves the parity-contract tension explicitly (fused flash-attention cannot keep the T2 bit-identity contract; the gate becomes an opt-in knob + rel-bound envelope + 10-prompt ladder token-identity + the measured ≥5x bar before any default flip, following the §10 MMA precedent).
- [ ] T10 reuses the existing matrix-unit donor (`q36_dense.metal` / `push_c_dense` / `push_c_lpr8`) instead of proposing kernels from scratch.
- [ ] T11 is scoped measurement-first: split-K + `--kv-f16` already deliver 16k+; and the 32k-loads-fine evidence on the Unsloth side resets T11's framing from "break the ceiling" to "budget predictably at the ceiling" (explicit working-set gate + `--kv-f16` vs Auto's conservative guess); paging only if a measured need appears.
- [ ] Ticket ordering puts measurement tickets (re-baseline, T6's pending M2 measurement, T8 verification) before kernel-build tickets (T9, T10).
- [ ] The three research questions each get a grounded answer section in the review document.

### US4 — Referee report for the NockNock article (no upstream PR, no rewrite)
As the maintainer, I want the NockNock article reviewed in the form of a journal referee report — a reality check plus numbered instructions Gemini must follow — so he can fix his own article without us touching it.

**Acceptance criteria:**
- [ ] The review document names the NockNock repo and file path and separates what the `b7806f1` walk-back already fixed from what still needs fixing.
- [ ] Remaining issues are delivered as numbered, actionable instructions (each stating the problem, the evidence, and what the author must do to verify or correct), not as replacement text for his article.
- [ ] Instructions include the cheap evidence-gathering steps Gemini can do himself (e.g. record Auto's sizing behavior; rerun the 32k decode with Chrome closed on a cool machine to separate contention from depth; capture the engine's speculative/MTP telemetry if the mix build exposes any; instrument or drop the dispatch-count estimate).

### US5 — Response article in our own voice
As the maintainer, I want a short response article in the Strata fork that gives Gemini (and NockNock readers) something to think about — the technically rigorous version of the same story — without editing his article.

**Acceptance criteria:**
- [ ] A response article exists in `docs/` (provisionally `QWEN36_METAL_RESPONSE.md`), self-contained, referencing the NockNock article by name and repo, and answering the three research questions in publishable prose.
- [ ] It directly engages the "is Unsloth already optimal, is a Strata port a waste of time" question realistically and positively: what the measured gap is, why it has a bounded, explainable mechanism (the dispatch storm), what Strata uniquely contributes (explicit memory budgeting with `--kv-f16`, the ≥8x KV-traffic fold hypothesis, measured-verdict culture), and the honest statement of when Unsloth Desktop is the right answer instead.
- [ ] It proposes the shared-frontier experiment (energy/thermals at depth — fewer KV reads should mean cooler, more sustainable long-context sessions) as a testable hypothesis with a ready-to-run measurement, never as a claim.
- [ ] Every number in it is measured or cited to a recorded source; unmeasured items are labeled as hypotheses or "pending M2 run".
- [ ] It does not modify the NockNock article and does not duplicate the referee report's instruction list (it links to the review instead).

## Constraints

- Documentation-only change plus M2 measurement runs: no engine/code changes in this task. Any instrumentation (e.g. dispatch counting) is proposed as its own future ticket.
- The NockNock article is Gemini's; we never edit or rewrite it. Our voice goes in the referee report and the response article.
- The implementation environment is a Linux sandbox, but the M2 is reachable during implementation via the user/Gemini once the branch is pushed; measurements are expected to actually run.
- Follow `CONTRIBUTING.md`: area-prefixed titles, one problem per PR, measured numbers with hardware/date, opt-in defaults, no claim without a measurement.
- The default code path stays byte-identical; everything Phase 2 proposes is opt-in until a measured bar clears.

## Open Questions

1. Was MTP actually active during the benchmark session? Everything is now bounded to one capture: the app's model-load engine log (llama.cpp prints the speculative config — `spec-type`, `n_draft` — at startup). The card says Mac MTP works via Studio auto-settings; the session showed 4 slots while MTP requires `-np 1`. If the log shows np=4 with no spec config, MTP was off and 31.2 tok/s is pure kernel efficiency; if the app manages MTP with np=1 under the hood, the article's hedged attribution stays correct.
2. What signal does Unsloth Desktop's "Auto" context sizing use? The fork's fit machinery (`common/fit.cpp`, `--moe-cache-mib auto`, pinned #251) is the established auto-sizing pattern, and the yellow warning at 32k behaves like a margin check — but no public doc describes the app's heuristic, and the card's own example hardcodes `-c 8192`. The same load-log capture (the `n_ctx` / fit decision lines) settles it.
3. Is the full hours-class `q36_prefill_bench.py` matrix wanted for the re-baseline, or is the reduced first look (sizes 2048/4098, chunks 0/512) enough for the review, with the full matrix left to the Phase 2 measurement ticket? Default assumption: reduced set in the review, full matrix stays a Phase 2 ticket.
4. Should the response article add the energy/thermal measurement (tokens per degree or per watt — e.g. `powermetrics` sampling during matched runs) as a proposed Phase 2 ticket, or keep thermals qualitative (menu-bar temperature, swap/RAM pressure) until the Dimensional-Improvements showcase? Default assumption: qualitative now, instrumented later.
