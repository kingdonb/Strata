# Implementation Tasks: Cascade-3 Wolf Engine Bring-up Planning

- [x] Review the `wolf/cascade-3` branch: read `docs/CASCADE3.md`, `docs/WOLF.md`, `docs/FORK.md` diffs and confirm no PR is open yet
- [x] Verify the brief's engine claims against the fork source (pattern parser, hyper-connections, arch guard, `gdp_mamba2_gated_rmsnorm_wo`, family registry, Wolf catalog files, vendored gguf-py arch entries)
- [x] Lite research on Mamba-2 and the Nemotron-H ecosystem (SSD chunked scan semantics, state sizing, kernel constraints, porting hazards, llama.cpp `nemotron_h_moe` status)
- [x] Write the assessment and research findings into design.md
- [x] Draft the Antigravity Gemini prompt (plan-only, builds off `wolf/cascade-3`, carries the owner rules and the two open decisions)
- [x] Walk the plan and prompt through review; the reviewer locked the open decisions: sibling engine, sequential Mamba-2 prefill first, who-quantizes is non-blocking, no full `tools/check` for docs-only updates
- [x] Fold the reviewer decisions into design.md and requirements.md (lock sibling engine, sequential-first ordering, non-blocking quantization; resolve the open questions)
- [x] Finalize `docs/CASCADE3.md` on `wolf/cascade-3`: record the sibling-engine decision, sequential-first Mamba-2 prefill, non-blocking quantization, one-node naming, update the status table
- [~] Merge `origin/main` into `wolf/cascade-3` (already an ancestor — mergeable), push, and propose the PR against `main`
- [ ] After merge: the Gemini prompt (design.md §4, updated to implementation framing) is the handoff artifact for the implementation child tickets
