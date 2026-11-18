# Implementation Tasks: Post-Sync Low-Hanging Fruit Review for the Strata Fork

This review is analysis only — no code changes were made. The checklist below
is the recommended follow-up queue, in order.

## Follow-up queue (fruit)

- [ ] Run the Qwen3.6 Metal gates on the merged 0.2.15 engine on the Mac (`q36_compile_test`, `q36_chunk_parity`, `prefix_plan_test`, `moe_sim`, then the model-loaded gates in `docs/QWEN36_METAL.md`), in an owner window
- [ ] Run `./setup.sh --setup --family qwen36` end to end on the Mac and record results in FORK.md's open-work section
- [ ] Build the fork's own Metal engine (`macos-arm64-metal`), add it to the fork feed, and verify with `packaging/feed_tool.py verify-feed`
- [ ] Fix the upstream Mac "Drafting: MTP while nothing drafts" message bug early in the fork and note it in `docs/FORK.md`
- [ ] Restore family-aware Qwen3.6 labels in `apps/host/src/lib/native-catalog.ts` (never under the bare size name)
- [ ] Decide the same-base update path (installer rerun vs bumped fork Control digit) and write the decision into `docs/FORK.md`

## Deferred

- [ ] Add the Windows Terminal to the fork release build workflow (needs an owner decision on demand and a Windows CI runner)
- [ ] Ship the desktop app in fork releases (needs a Tauri updater key and the fork's own update addresses)

## Review deliverable (this spec)

- [x] Verify the fork's sync position (upstream v0.2.15 merged 2026-11-17; releases `v0.2.15-mbp.rtx.1` and `.2` published)
- [x] Collect open items from `docs/FORK.md`, release notes, and upstream 0.2.15 known problems
- [x] Triage into fruit / deferred / decided-against and write findings into design.md
