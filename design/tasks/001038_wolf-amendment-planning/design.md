# Design: Cascade-3 Wolf Engine Bring-up Planning

## 1. Assessment of the current state

**What the branch has.** `wolf/cascade-3` is three docs commits on top of `main` (250 insertions, no code):
`docs/CASCADE3.md` (new, 224 lines — the working brief), plus owner-ruling entries in `docs/WOLF.md` ("weights only
from sources the owner has vetted") and `docs/FORK.md`. The brief records the why (Inkling and NemoChonk both
disappoint on the 5060 Ti: 3.1 tok/s at 107K context, 22-32 tok/s waiting on PCIe expert copies), the full
architecture facts read from the model's own `config.json`/`modeling_nemotron_h.py`/`chat_template.jinja`, an
8-step plan, a quantization time estimate, and a "for the agent who picks this up" handoff section.

**What I verified against the fork's source (static reading, this session):**

| Brief claim | Check | Result |
| --- | --- | --- |
| No Mamba-2 scan in `engine/src` | grep for `mamba2`/`ssm_scan`/`selective_state` | Confirmed — only GDP (Gated Delta Product, a different linear-attention family) exists; its `gdp_mamba2_gated_rmsnorm_wo` in `engine/include/strata/nemochonk/nemochonk_kernels.hpp` is the reusable gated-norm+out_proj piece |
| NemoChonk has three residual streams | `nc_config.hpp` L74 | Confirmed — `num_residuals = 3`, `wide_max_forget`, `nemochonk.hyper_connection.count` |
| NemoChonk's parser groups `ME` into one block | `nc_config.hpp` pattern parser | Consistent with the brief's warning that Cascade's per-letter blocks don't map onto it |
| GGUF loader takes only `nemochonk` | `nc_config.hpp` L422 | Confirmed — rejects any other `general.architecture` |
| Family registry pattern | `engine/include/strata/artifact/model_family.hpp` | Confirmed — new families get an enum entry, arch strings, title, and `model_family_runs`/`model_family_not_supported`; NemoChonk and Inkling run as their own binaries (`strata-nemochonk`, `strata-inkling`) |
| Wolf catalog wiring points | `tools/fork/trains/wolf.policy.json` (family entries: id/title/maker/shape/arch/programs/repos), `wolf.json` (feed `shapes` list) | Confirmed — a new family means one entry in each, plus the shape's engine program |
| Vendored gguf-py knows the arch | `engine/third_party/strata-gguf-py/gguf/constants.py` L1336-1337 | Confirmed — `NEMOTRON_H`→`nemotron_h`, `NEMOTRON_H_MOE`→`nemotron_h_moe` with tensor lists |
| Serve-path tests to mirror | `terminal/tests/terminal/test_nemochonk_*.py` (17 files), `terminal/serve/nemochonk_dialect.py` | Confirmed |

**What is missing / open:** no PR exists for the branch (checked GitHub API); plan steps 1-8 all "not started";
who quantizes is open; sibling-vs-mode is leaned ("sibling") but undecided. No reference run exists, so nothing
downstream can be checked yet.

## 2. Lite research findings (Mamba-2 and the ecosystem)

Grounding for the prompt; each item is marked by how it was obtained.

- **Mamba-2 = SSD (State Space Duality)** (knowledge): per-head *scalar* recurrence `h_t = a_t·h_{t-1} + B_t x_t`,
  `y_t = C_t·h_t + D·x_t`, with scalar decay `a_t = exp(dt_t·A)`, `A = -exp(A_log)`, `dt = softplus(dt + dt_bias)`.
  The scalar-times-identity structure admits a chunked parallel form (attention-like within a chunk of 128 over a
  causal decay mask; a short linear recurrence across chunks). The brief's facts (64 heads × 64, `n_groups` 8,
  state 128, conv 4, `in_proj` 10304 channels, gated RMSNorm then `out_proj`) match this; the model's own
  `modeling_nemotron_h.py` calls `mamba_chunk_scan_combined` (prefill, chunk 128) and `selective_state_update`
  (decode) from `mamba_ssm` — those become the reference semantics.
- **State sizing per Mamba-2 layer** (ik_llama.cpp `docs/README-nemotron.md`, fetched 2026-12-20): conv window
  `(d_conv-1)·(d_inner + 2·n_group·d_state)` floats + SSM state `d_state·d_inner` floats. For Cascade 3:
  18,432 + 524,288 ≈ **2.1 MiB/layer FP32**, ~49 MiB/sequence over 23 layers (the brief's "about 2 MiB / 46 MiB" is
  the same arithmetic, slightly rounded).
- **Kernel constraints are satisfied** (same source): the CUDA scan path expects `d_state` ∈ {96,128,256},
  `d_head % 16 == 0`, `d_conv` ∈ {3,4,5,9,15}, `d_inner % 128 == 0`. Cascade 3 is 128/64/4/4096 — all pass.
- **Multi-sequence is a real design point** (same source): ik_llama.cpp keeps one recurrent state per context and
  rejects `n_seq_max > 1`; a session-state serialization exists for it. Strata's engine runs parallel slots (the
  brief even lists "whether two Hermes sessions batch" as a measurement), so Strata's design must carry conv+SSM
  state **per slot per Mamba layer** — roughly 49 MiB × slots in FP32, cheap, but the state handoff must be
  slot-indexed from day one, unlike the ggml graph shape.
- **Measured porting hazards worth copying into the plan** (same source, RTX 3060 numbers): write the final scan
  state directly into its cache slot instead of copying back; make the pre-gated-norm input contiguous before the
  gated RMSNorm (28.8→11.8 ms); shared-memory tile transpose for the conv input concat (49.4→19.0 ms); one fused
  relu² kernel (27.2→13.5 ms); and the silent-wrongness hazard — cuBLAS calls that don't bind the stream run out of
  order against the kernels and every prompt over one chunk length is silently wrong. That last one is exactly the
  kind of bug the reference-output gates catch.
- **Converter status is a verify item, not a fact** (llama.cpp issue #15409 via search): mainline llama.cpp knows
  `nemotron_h` (Nemotron Nano 9B v2 era) with config-conversion quirks (`layers_block_type` vs
  `num_hidden_layers`); `nemotron_h_moe` support exists in at least ik_llama.cpp (Nemotron 3.5 Bolt 74B-A9B is its
  reference file). The brief already says "check that the llama.cpp version used knows `nemotron_h_moe`" — the
  prompt keeps that as an early verification step, and llama.cpp stays outside the repo as a comparison reference.
- **Background papers** (search): Nemotron-H, arXiv 2504.03624; Nemotron Nano 2 technical report (arXiv 2508.14444)
  — the architecture family Cascade 3 belongs to. No claim in the plan rests on them; they are orientation.

## 3. Key decisions

1. **The deliverable of this phase is the prompt, embedded in §4 below.** No Strata code changes; the brief itself
   already does the planning homework and is good.
2. **The plan is finalized by this task; the prompt is the implementation handoff.** Per the review, this task
   writes the finalized plan into `docs/CASCADE3.md` on `wolf/cascade-3` itself; the separate child tickets that
   drive implementation are given to Gemini with the prompt in §4, which binds each ticket to the plan's gates and
   rules.
3. **Build off the existing branch.** The work lands on `wolf/cascade-3`; the PR goes against `main` with the
   finalized plan. Engine implementation commits follow as child tickets off the same plan.
4. **Engine shape: decided in review — a sibling engine.** Its own tree and binary beside NemoChonk's, borrowing
   NemoChonk's expert pool and its plan, the squared-ReLU and routing kernels, and the server glue. Rationale
   (recorded in the doc so it is not re-derived): a mode inside NemoChonk fights the three-residual
   hyper-connections, the `ME` block merging in the pattern parser, the Tekken tokenizer, the `nemochonk`-only arch
   guard, and the MTP/DSA baggage Cascade lacks. The prompt carries the decision, not the choice.
5. **Correctness-first ordering is preserved, with sequential-first prefill:** reference run → input format →
   engine → Mamba-2 decode kernel → **plain sequential prefill matched against the reference first** → chunk-128
   SSD scan and fused kernels as measured optimizations afterwards → memory plan → serving → gates → catalog. A
   chunked-vs-token-by-token equivalence test (the ik_llama.cpp `test-mamba2.cpp` pattern) is a required gate when
   the SSD scan lands.
6. **Who quantizes stays open but non-blocking:** it only gates the 16 GB shipping pack. The reference run and the
   BF16 bring-up proceed on NVIDIA's own files regardless; both routes are presented to the owner when the pack is
   built. No step of the plan stalls on this decision.
7. **The prompt is harness-agnostic** (works for Neon or Helium): it assumes only repo access, push rights, and
   web/repo reading; nothing depends on the model choice.

## 4. The prompt for Antigravity Gemini (implementation handoff)

Updated after review: the plan is finalized by this task in `docs/CASCADE3.md`; the prompt below is what a child
ticket hands Gemini to implement a step of it.

```markdown
# Brief: implement the finalized Cascade-3 plan on the Wolf train (child tickets)

You work in the kingdonb/Strata fork. The finalized plan for bringing up
`nvidia/Nemotron-Labs-Cascade-3-30B-A3B` as the Wolf train's everyday model is `docs/CASCADE3.md` on branch
`wolf/cascade-3`. Your ticket names the step or slice you implement; this brief binds you to the plan's gates and
rules while you do it.

## Read first

1. `docs/CASCADE3.md` on the branch — the finalized plan: the architecture facts, the ordered steps with their
   gates, the decisions already made, and "For the agent who picks this up".
2. `docs/WOLF.md`, section "Weights only from sources the owner has vetted" — the owner's rules on where weights
   may come from.
3. `docs/FORK.md` — what this fork is and how it relates to upstream.

## The decisions are made; do not reopen them

- **A sibling engine** — its own tree and binary beside NemoChonk's, borrowing NemoChonk's expert pool and its
  plan, the squared-ReLU and routing kernels, and the server glue. Not a mode inside NemoChonk.
- **Correctness first, sequential prefill first.** The reference run (step 1, NVIDIA's BF16 files, saved out of
  git) gates everything; the Mamba-2 decode kernel comes first, then a plain sequential prefill matched against
  the reference; the chunk-128 SSD scan and the fused kernels come after it, as measured optimizations.
- **Who quantizes the model is open but non-blocking.** Bring-up runs on NVIDIA's BF16 files (or a plain lossless
  conversion of them); only the 16 GB shipping pack waits on the decision, which goes to the owner when the pack
  is built. Do not stall on it and do not decide it.

## What to do (per ticket)

1. Work only the step your ticket names, and keep the plan's gate for it: match the saved reference outputs
   (token ids, first-position logits, per-layer hidden states to BF16 tolerance; 64 greedy tokens on three prompts
   exact, or the difference explained) before the step is done.
2. For Mamba-2 work: conv + SSM state per Mamba layer per sequence slot (about 49 MiB per sequence in FP32),
   slot-indexed from the first version so parallel slots work, and counted in the context-fit math the way the KV
   is. Carry the measured hazards: bind the stream to every cuBLAS call (out-of-order GEMMs are silently wrong
   past one chunk length), write the final state straight into its cache slot, make the gated-norm input
   contiguous, tile-transpose the conv input, fuse relu². When the chunk-128 SSD scan lands, the
   chunked-prefill-vs-token-by-token equivalence gate (llama.cpp's `test-mamba2.cpp` idea) is required.
3. Where reading helps (no code into the repo): the model's `modeling_nemotron_h.py` and `config.json` on Hugging
   Face; `mamba_ssm`'s `mamba_chunk_scan_combined` and `selective_state_update` as the reference semantics;
   ik_llama.cpp's `docs/README-nemotron.md` for layouts, kernel constraints and hazards.
## Rules that bind you

- Weights come only from NVIDIA's own files (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`). No community GGUF or other
  quant, however convenient, until the owner vets its publisher. Never the abliterated or "Heretic" variants. The
  model is OpenMDW-1.1, not Apache — the license is read before the model ships.
- No ggml or llama.cpp code in the repository — `tools/check_no_ggml.py` fails a release on it. Write the kernels;
  llama.cpp may be built outside the repo as a reference to compare outputs against, never copied in.
- Pull requests go to kingdonb/Strata against `main`; titles start with the area, e.g. `[Engine] Nemotron-H:
  Mamba-2 decode`. Never open an issue or PR against upstream (Niko1221/Strata).
- Heavy work runs on the one GPU node (the plan calls it both the rtx box and chudmax — same machine). The owner's
  Hermes agent runs on the model served there: do not stop it, ask for the card when GPU work needs it, and leave
  nothing of yours running. Loading Cascade 3 as the served model later is expected — the everyday model migrates.
- Some upstream Python tests start real setups and download tens of GB: run suites in a scratch worktree with the
  network blocked. Before a code merge run the whole `python tools/check` (`--only STEP` runs one step); a
  docs-only change runs the docs checks rather than the whole check.
- Measured numbers always say what they were measured on; static reading is marked as static. Update the status
  table at the bottom of `docs/CASCADE3.md` as you go.

Out of scope: a drafter, vision (Cascade 3 has none), multi-GPU, the `mbp.rtx` train.
```

## 5. Notes for future agents (learnings)

- **Family pattern in this codebase:** a model family = enum + arch strings + title in
  `engine/include/strata/artifact/model_family.hpp`; families with enough differences (nemochonk, inkling2, ling32,
  hy4flash) live in their own `engine/src/<family>/` tree and build their own binary; the Wolf train lists each
  family in `tools/fork/trains/wolf.policy.json` (shape, arch strings, programs, allowed repos) and its feed shapes
  in `wolf.json`. Anything new follows that path — do not wedge a foreign architecture into `nc_engine.cu`.
- **`check_no_ggml.py` is a hard gate:** the fork writes its own kernels and only *reads* ggml-family code as an
  outside reference. Any plan that copies llama.cpp kernels into the tree fails CI.
- **Reference-first is the established pattern here** (`docs/ENVIRONMENT.md`'s sim pattern; NemoChonk's serve tests;
  `terminal/serve/chat_golden.json`): save reference outputs first, gate every step on them, keep artifacts out of
  git.
- **Hermes-on-the-node:** the GPU node serves a model from the owner's tmux for the Hermes agent; the brief and the
  prompt both encode "do not stop it, ask for the card, leave nothing running". Per the owner, Hermes migrating to
  the newly loaded model is normal operation, not a risk to plan around.
- **Two names, one box (resolved in review):** the brief's `rtx` (serving target) and `chudmax` (SSH-read
  hardware) are the same machine; the finalized `docs/CASCADE3.md` states it once, in "Where the work runs".

## 6. Implementation notes (post-review)

- Reviewer locked the decisions: sibling engine (NemoChonk expert pool, squared-ReLU/routing kernels, server
  glue); sequential Mamba-2 prefill before the chunk-128 SSD/fused work; who-quantizes non-blocking (only the
  16 GB shipping pack waits); no full `tools/check` for docs-only updates; ask before stopping Hermes on chudmax.
- `docs/CASCADE3.md` was updated accordingly on `wolf/cascade-3` (decisions, one-node naming, status table); the
  PR against `main` is proposed from that branch. Child tickets drive the implementation; §4 is their handoff.
