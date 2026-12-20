# Implementation Tasks: Cascade-3 Wolf Engine Bring-up Planning

- [x] Review the `wolf/cascade-3` branch: read `docs/CASCADE3.md`, `docs/WOLF.md`, `docs/FORK.md` diffs and confirm no PR is open yet
- [x] Verify the brief's engine claims against the fork source (pattern parser, hyper-connections, arch guard, `gdp_mamba2_gated_rmsnorm_wo`, family registry, Wolf catalog files, vendored gguf-py arch entries)
- [x] Lite research on Mamba-2 and the Nemotron-H ecosystem (SSD chunked scan semantics, state sizing, kernel constraints, porting hazards, llama.cpp `nemotron_h_moe` status)
- [x] Write the assessment and research findings into design.md
- [x] Draft the Antigravity Gemini prompt (plan-only, builds off `wolf/cascade-3`, carries the owner rules and the two open decisions)
- [ ] Walk the prompt through with the user; adjust wording, scope and the deferred decisions per feedback
- [ ] User runs a test pass of the prompt against Antigravity Gemini (Neon or Helium); capture what worked and what didn't
- [ ] Fold the test feedback into the prompt in design.md and finalize
- [ ] Hand off: user directs Gemini to review this task, build the final plan into `docs/CASCADE3.md`, and refresh the `wolf/cascade-3` PR against `main`
- [ ] After Gemini's plan lands, check it kept the owner rules (weights sources, no ggml in tree, PR etiquette) and the correctness-first gates before the PR merges
