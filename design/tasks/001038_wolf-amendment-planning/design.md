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
2. **The prompt is plan-only.** Gemini turns the brief into the final ordered, testable plan and gets it merged;
   engine implementation is follow-up work off that plan (by Gemini or another agent — the plan is written to be
   executor-agnostic).
3. **Build off the existing branch.** The prompt points at `wolf/cascade-3` and its `docs/CASCADE3.md`; Gemini
   updates the doc, refreshes the PR against `main`, and keeps the status table truthful.
4. **Engine shape: the prompt states the lean (sibling engine borrowing NemoChonk's expert pool, squared-ReLU and
   routing kernels, server glue) with the evidence, and leaves the final call to Gemini's plan** — the brief already
   schedules that decision at step 3, after the reference exists. A mode inside NemoChonk fights three-residual
   hyper-connections, `ME` block merging, the Tekken tokenizer and the `nemochonk`-only arch guard; the evidence is
   in the prompt so Gemini does not re-derive it.
5. **Correctness-first ordering is preserved and made explicit in the prompt:** reference run → input format →
   engine → Mamba-2 decode kernel → chunked prefill → memory plan → serving → gates → catalog, each step gated on
   matching saved reference outputs (first-token logits, per-layer hidden states, 64-greedy-token exact matches).
   A chunked-vs-token-by-token equivalence test (the ik_llama.cpp `test-mamba2.cpp` pattern) is added as a required
   gate for the scan.
6. **The two open decisions stay open** and are routed to the owner inside the prompt; the prompt's job is to make
   them decidable, not to decide them.
7. **The prompt is harness-agnostic** (works for Neon or Helium): it assumes only repo access, push rights, and
   web/repo reading; nothing depends on the model choice.

## 4. The prompt for Antigravity Gemini

```markdown
# Brief: the final implementation plan for Nemotron-Labs-Cascade-3 on the Wolf train

You work in the kingdonb/Strata fork, on branch `wolf/cascade-3`. Your job this pass is to turn the working brief
in `docs/CASCADE3.md` into the final, ordered, testable implementation plan for bringing up
`nvidia/Nemotron-Labs-Cascade-3-30B-A3B` as the Wolf train's everyday model — and to get that plan merged. You are
planning, not writing engine code; engine work starts after the plan is merged.

## Read first

1. `docs/CASCADE3.md` on the branch — the working brief (written 2026-12-20): why this model, the full architecture
   facts from its config.json and modeling code, an 8-step plan, a quantization estimate, and "For the agent who
   picks this up".
2. `docs/WOLF.md`, section "Weights only from sources the owner has vetted" — the owner's rules on where weights
   may come from.
3. `docs/FORK.md` — what this fork is and how it relates to upstream.

## What to do

1. **Verify the brief against the source before you plan on it.** At minimum: `engine/src/nemochonk/nc_config.hpp`
   (pattern parser and its ME merging, hyper-connections `num_residuals`/`wide_max_forget`, the `nemochonk`-only
   GGUF arch guard), `engine/include/strata/nemochonk/nemochonk_kernels.hpp` (`gdp_mamba2_gated_rmsnorm_wo` — the
   reusable gated-RMSNorm + out_proj), `engine/include/strata/artifact/model_family.hpp` (how families register),
   `tools/fork/trains/wolf.policy.json` and `wolf.json` (what a new family touches), and the vendored
   `engine/third_party/strata-gguf-py/gguf/constants.py` (`nemotron_h`, `nemotron_h_moe` tensor lists). Mark
   anything you did not run as static analysis.
2. **Research, as reading only (no code into the repo):** the model's `modeling_nemotron_h.py` and `config.json`
   on Hugging Face; Mamba-2's chunked scan (SSD) so the plan states the algorithm the kernels must implement;
   `mamba_ssm`'s `mamba_chunk_scan_combined` (prefill, chunk 128) and `selective_state_update` (decode) as the
   reference semantics; and whether the current llama.cpp knows `nemotron_h_moe` (the converter/quantizer route in
   the brief's estimate depends on it — record the version you checked). ik_llama.cpp's `docs/README-nemotron.md`
   is a useful independent reference for Mamba-2 state layouts, kernel constraints and measured hazards.
3. **Write the final plan into `docs/CASCADE3.md`**, reworking "The plan, in order" so each step carries: files and
   directories touched, the test or gate that ends it, where it runs (the GPU node vs the Mac), and a rough
   duration. Specifically:
   - Step 1 (the reference run) stays first and stays the gate for everything; spell out what is saved (token ids,
     first-position logits, per-layer hidden states) and where it lives (out of git, out of releases).
   - The Mamba-2 step splits decode-first: the one-token state update (conv shift + selective scan update) matched
     against `selective_state_update` before any prefill work; then the chunked scan (chunk 128) matched against
     `mamba_chunk_scan_combined`; a sequential scan is acceptable as the first prefill only if correct. Add a
     required equivalence gate: chunked prefill output == token-by-token decode output on a short prompt, the same
     test idea llama.cpp runs as `test-mamba2.cpp`.
   - State layout: conv + SSM state per Mamba layer **per sequence slot** (≈2.1 MiB/layer FP32, ~49 MiB/sequence
     over 23 layers — recompute exactly in the plan), slot-indexed from the first version so parallel slots work;
     state sizes counted in the context-fit math the way the KV is.
   - Kernel constraints to note for the CUDA scan: d_state 128, d_head 64, d_conv 4, d_inner 4096 (all inside the
     usual supported envelope). Carry over the measured hazards as plan notes: bind the stream to every cuBLAS
     call (out-of-order GEMMs are silently wrong past one chunk), write the final state straight into its cache
     slot, make the gated-norm input contiguous, tile-transpose the conv input, fuse relu².
   - The memory plan for the 16 GB card: trunk + 6 attention layers' KV (≈6 KiB/token BF16, plan the full 131072
     up front) + Mamba states + as many experts as fit, the rest in pinned RAM; log like `[ncx] PLAN` with the
     resident-expert count.
   - The engine-shape decision (sibling of NemoChonk vs a mode inside it): state the lean with the evidence
     (three-residual hyper-connections, ME block merging, the Tekken tokenizer, the `nemochonk`-only arch guard,
     MTP/DSA baggage that Cascade lacks), make the call in the plan, and record why.
   - Quantization route: the brief's estimate table is arithmetic, not measurement. Correct it with what you find
     (llama.cpp `nemotron_h_moe` converter status, disk/RAM reality on the node), then **stop and present both
     routes** — a quant from a vetted source, or the fork quantizing NVIDIA's BF16 itself — for the owner to
     choose. Do not pick one.
4. **Keep the owner's rules while you work** (all of these are already in the brief; they are repeated so nothing
   depends on memory):
   - Weights come only from NVIDIA's own files (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`). No community GGUF or
     other quant, however convenient, until the owner vets its publisher. Never the abliterated or "Heretic"
     variants. The model is OpenMDW-1.1, not Apache — the license is read before the model ships.
   - No ggml or llama.cpp code in the repository — `tools/check_no_ggml.py` fails a release on it. llama.cpp may be
     built and used *outside* the repo as a reference to compare outputs against.
   - Pull requests go to kingdonb/Strata against `main`; titles start with the area, e.g. `[Docs] Nemotron-H: plan`
     or `[Engine] Nemotron-H: Mamba-2 decode`. Never open an issue or PR against upstream (Niko1221/Strata).
   - Heavy work runs on the GPU node (the brief calls it chudmax/rtx; it is one RTX 5060 Ti 16 GB box). A model is
     served there from the owner's tmux and the Hermes agent runs on it — do not stop it, ask for the card when
     GPU work needs it, and leave nothing of yours running. Loading Cascade 3 as the served model later is
     expected — the everyday model migrates — that is not a planning constraint beyond asking for the card.
   - Some upstream Python tests start real setups and download tens of GB: run suites in a scratch worktree with
     the network blocked. `python tools/check` is the whole check before a merge.
   - Measured numbers always say what they were measured on. Update the status table at the bottom of
     `docs/CASCADE3.md` as you go.
5. **Push to `wolf/cascade-3` and refresh the PR against `main`** (open it if none exists) with the plan. Keep the
   two owner decisions visible at the top of the doc: who quantizes, and anything else you surface. Say in the PR
   wherever you changed the brief's plan and why.

Out of scope, do not plan for: a drafter, vision (Cascade 3 has none), multi-GPU, the `mbp.rtx` train, and any
engine implementation in this pass.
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
- **Two names, one box?** The brief uses `rtx` (serving target) and `chudmax` (SSH-read hardware) with identical
  specs — flagged in requirements.md Open Questions rather than guessed.
