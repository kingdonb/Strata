# Implementation Tasks: Cascade-3 Lossless Suffix/N-gram Speculative Drafting

## Drafter (CPU, pure)

- [x] Add `engine/src/cascade3/c3_suffix_drafter.hpp`: history ring, Table A (prompt 4-gram),
      Table B (generated 4-gram), Table B3 (generated 3-gram fallback), `reset`/`commit`/
      `propose`/stats; kMinMatch 4 (3 for B3), kMaxOcc 16, K cap default 8; hash keys verified
      against the live history before proposing; no GPU includes, no ggml
- [x] Add `engine/src/cascade3/c3_suffix_drafter_test.cpp` (standalone, CTest): exact-repeat,
      JSON-ish alternation, prompt-vs-gen table preference, cap/min-match gating, collision
      candidate rejection, commit/reset/stats determinism

## GPU verify pass

- [x] Add `verify_chunk` to `gpu/c3_gpu_engine.cu` + declaration in `gpu/c3_gpu_engine.hpp`:
      chunked trunk pass over [last_token, d1..dL] reusing the `prefill_chunk` body; per-position
      decode-shaped lm_head GEMV; per-row argmax (greedy) and/or full-row D2H staging into a
      preallocated pinned (K+1) x 131,072-float buffer (sampled); verify cap = min(K+1,
      prefill_chunk_max())
- [x] Add `c3_gpu_bridge_verify_chunk` to `c3_gpu_bridge.cu`/`.hpp` mirroring
      `c3_gpu_bridge_prefill_chunk`

## Speculative round + wiring

- [x] `GpuEngine::step()`: per-request drafter (reset at prompt, commit per round); spec round
      per design (S0 snapshot via save_slot_states into per-slot scratch pairs allocated when
      enabled, verify chunk, lazy-pick walk with EOS stop, rollback restore + set_kv_pos +
      accepted-prefix re-feed on mismatch, full-accept tail pick); append emitted to
      `live_tokens_[slot]`
- [x] Guards: KV headroom < L+1 -> plain decode; accept-rate auto-disable (3 consecutive
      zero-accept rounds -> drafter off for the request); stderr per-request stats line
      (proposals/rounds/full-accepts/drafted/accepted/restores)
- [x] Change `C3StepFn` (serve/c3_serve_proto.hpp) to `std::vector<int>& next_ids`; `run_gen`
      emits returned tokens in order with per-token EOS / max_new / stop checks; update the CPU
      engine's step and `c3_serve_proto_test.cpp` to the new contract (1-token vectors)

## CLI / env / parity mode

- [x] `--suffix-draft` and `--suffix-k N` serve flags + `STRATA_C3_SUFFIX_DRAFT` /
      `STRATA_C3_SUFFIX_K` env overrides (c3_graphs_env_enabled pattern); startup INFO field;
      `usage()` text; scratch VRAM reported in the startup line
- [x] `--suffix-parity N` mode in c3_main.cpp: structured 256-token default prompt (64-token
      block x3 + 12-token trigger), 4 roads (greedy off/on, sampled off/on fixed seed), 128-token
      continuations, bitwise stream comparison + first-divergence report, per-road tok/s +
      drafter stats; bf16 KV pin like --prefill-parity; dispatch + usage entry

## Validation

- [x] Standalone build + ctest green:
      `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja &&
      .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir
      .scratch/build-c3 --output-on-failure` (wraps in `timeout 120`)
- [x] `python3 tools/check_no_ggml.py --sources` -> 0 problems
- [x] Docker CUDA compile clean with `-Wall -Wextra` for sm_89 and sm_120
      (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DCMAKE_CUDA_ARCHITECTURES=89|120`)
- [x] Live RTX 4000 SFF Ada check (one shot, no docker --gpus; binary + libs via
      `.scratch/cudalibs/` LD_LIBRARY_PATH): obtain the 19.51 GiB pack
      (kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata) under `.scratch/` if absent;
      `--suffix-parity 256` PASS with 0 mismatches; record accept rate + tok/s (spec vs eager,
      same card) for the PR
- [x] Flag-off regression: serve output and stderr unchanged (proto test + CPU tests cover it)

## Reviewer-driven rework (post first review)

- [x] Restore `engine/src/cascade3/metal/` to main's state and adapt the one-id Metal step
      contract at the single wiring site in `run_serve_metal` (`next_ids.assign(1, id)`);
      `git diff origin/main -- engine/src/cascade3/metal/` prints nothing (commit 721ce57c7)
- [x] Merge origin/main again (86e486657, then 27721b6ee with the logits-dump PR); resolve
      c3_main.cpp + CMakeLists conflicts keeping both `--suffix-*` and `--logits-dump`; add
      `a.suffix_parity > 0` to the logits-dump mode-conflict guard (merge commit 15ed9ba8c)
- [x] Re-run the checks on the merged tree: cleanroom 0 problems, 32 targeted pytest pass,
      CPU build + 16/16 ctest, Docker CUDA sm_89 and sm_120 compile with 0 errors/warnings;
      verified main's logits-dump PR did not functionally touch the serve paths (existing
      parity results stand)
- [x] Six real chat prompts through the server (not raw text - raw prompts degenerate):
      4 of 6 identical, 2 prose diverged (chunk-vs-GEMV argmax drift); table + mechanism in
      docs/CASCADE3.md and `.scratch/parity_chat_report.txt`
- [x] Burst cut by `max_new`/EOS edge: CPU test `test_overread_stash` (stash length must
      equal KV position), live burst pair turn1+turn2 identical off vs on, no unsound
      host-snapshot hit (the fed-but-unseen tail is sound: stash tokens = exactly the fed
      tokens)
- [x] Reword every "lossless by construction" to the measured claim (4 of 6 chat prompts;
      the structured `--suffix-parity` prompt still passes) in usage(), docs/CASCADE3.md,
      requirements.md

## Docs & PR

- [x] Short `docs/DETAILS.md` (or docs/CASCADE3.md) section: the flag, the measured parity
      claim (4 of 6 chat prompts, 2 prose divergences reported), the parity gate, the
      measured RTX 4000 numbers (labelled: a repeated-block prompt the model can copy,
      sandbox Ada); plain-words style, measured claims only
- [x] Clean up `.scratch/` artifacts (keep nothing in the commit - verified: 0 tracked
      .scratch files, working tree clean), then propose the PR on kingdonb/Strata only via
      `propose_pull_request` (repository `Strata`): branch `feature/001104-cascade-3-lossless`,
      title `[Engine] Cascade-3: suffix/n-gram speculative drafting (dual-table drafter)`,
      `.github/pull_request_template.md` filled verbatim and in order, the six-prompt table
      attached, "Not run: Metal build, RTX 5060 Ti, sm_120 real-GPU run (compile-only)",
      note that the spec task is the linked scope approval - PR #166 opened, then **parked
      as Draft by the reviewer's verdict: not for merge as it stands** (output identity is
      measured, not guaranteed; 0.92x-1.19x on real chat prompts is no user-visible gain;
      the C3StepFn contract change would tax the in-flight prefix-cache work). Worth keeping,
      on the branch: c3_suffix_drafter.hpp + tests, verify_chunk, the over-read stash test,
      and the chunk-vs-decode argmax-disagreement finding. Work on this branch is STOPPED per
      the reviewer (2026-12-22): no more commits, no tuning, no bit-exact verify here.
- [x] Proposed follow-up ticket (documented, NOT implemented here; now scheduled by the
      reviewer as spec task spt_01mafry4txzy1pbvvkwmedez8v): measure how often the chunk
      path and `decode_step` disagree on argmax over the harness prompt set, and whether a
      verify pass with decode-identical numerics is affordable; only if that works does
      PR #166 come back

## Verdict

PR #166 parked as Draft 2026-12-22 - a finished investigation, not a failure. The PR body was
praised in form (led with 4 of 6, divergences not hidden). Sandbox to be left clean, GPU released.
