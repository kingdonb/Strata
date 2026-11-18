# Design: Post-Sync Low-Hanging Fruit Review for the Strata Fork

## Position after the sync

- Upstream: **v0.2.15** (app/Terminal 0.2.15, Control 0.1.61, engines 0.1.60),
  published 2026-11-16. Merged into the fork on 2026-11-17 (`b5bbc384d`, PR #37).
- Fork main is at `64da13aab` (PR #38, the thinking-box GUI fixes), tagged and
  released as **`v0.2.15-mbp.rtx.2`** on 2026-11-18 (feed sequence 127002).
- Fork footprint vs upstream: 111 files, +18,089/-101 (Qwen3.6 Metal, tool
  approval in direct chat, built-in Strata tools, docs). Everything else is
  upstream's file, byte for byte.

## The review (findings)

### Fruit — worth doing next

1. **Fork's own Metal engine package** (`macos-arm64-metal`).
   Every fork release note says "not in this release"; `docs/FORK.md` calls it
   open work. It is what lets `strata launch` work on `mbp` without a source
   checkout (today `strata launch` installs upstream's Metal engine, which has
   no Qwen3.6 path). Mechanical steps exist: build on the Mac, add the entry to
   the fork feed (fork does not rebuild upstream's engine, so this is the one
   new engine entry), verify with `feed_tool.py verify-feed`. Needs an owner
   Mac window. Highest value-to-effort on the list.

2. **Run the Qwen3.6 Metal gates on the merged engine.**
   `docs/FORK.md` step 3 after every merge; the 0.2.15 merge PR notes what was
   and was not run. Targets: `q36_compile_test`, `q36_chunk_parity`,
   `prefix_plan_test`, `moe_sim`, then the model-loaded gates in
   `docs/QWEN36_METAL.md`. Cheap and unblocks item 1 (a release gate).

3. **Run Qwen3.6 setup end to end on the Mac** (`./setup.sh --setup --family qwen36`).
   Ported in the merge but never run end to end (`docs/FORK.md` "Open work").
   Pure validation; also confirms old run configs without `"arch": "qwen35moe"`
   still read correctly or get rewritten.

4. **Adopt upstream's Mac MTP-message fix early.**
   Upstream 0.2.15 known problems: "Mac: for a model whose list entry has no
   draft layer, the plan and the start say 'Drafting: MTP' while nothing
   drafts. The fix comes in the next release." Upstream has not shipped it
   yet; per the 2026-11-14 owner policy the fork fixes Mac things it needs and
   notes them in FORK.md. Small, Mac-relevant, and it would land before
   upstream's fix.

5. **Qwen3.6 friendly labels in the app** (`apps/host/src/lib/native-catalog.ts`).
   The merge dropped the labels ("Compact (MTP)" etc.) and sizes show plain
   names. Restore labels family-aware — never under the bare size name
   (`UD-Q2_K_XL` etc. belong to Flash-Next in the label maps; see FORK.md
   "Names the two sides share"). Small, contained UI change.

6. **Settle the same-base update path and document it.**
   `strata update` refuses a release whose Control number is not higher, so
   `.2` on the 0.2.15 base only reaches `.1` machines by re-running the
   installer (both release notes say so). FORK.md marks this "not decided".
   Decide (e.g. keep the reinstall convention, or bump a patch digit in fork
   Control builds) and write the answer into FORK.md. Decision + doc only.

### Bigger — deferred

7. **Windows Terminal in fork releases.** The release workflow builds Linux
   x86_64 and macOS arm64 only. Extending it means CI on a Windows runner and
   the install.ps1 path. Only the `rtx` machine is NVIDIA Windows-adjacent;
   unclear demand.

8. **Desktop app in fork releases.** Needs a Tauri updater key and the fork's
   own addresses (`apps/desktop/src-tauri/tauri.conf.json`,
   `apps/host/server/updates.mjs`). Explicitly out of scope for now in FORK.md.

### Decided-against (not fruit)

- Rebuilding upstream's CUDA/HIP engines — owner decision 2026-11-14: use
  upstream's packages where they are right; `fork_release.py carry` copies them.
- DeepSeek — removed by upstream in 0.2.14; the fork follows.

## Learnings for future agents

- The fork's source of truth for open work is `docs/FORK.md` ("Open work after
  the 2026-11-14 merge" and "Releasing from the fork") plus the "Not in this
  release" line of each published release note.
- Fork releases are cut from tags like `vX-mbp.rtx.N`; the feed sequence is
  upstream's × 1000 + N; machines that ran upstream refuse older feeds.
- Mac validation and engine work must be scheduled in an owner-named window
  (overnight as a rule); unscheduled work stays light.
- Never add a Qwen3.6 size under its bare name to `MODELS`, `MAC_MODELS` or a
  label map — those names belong to Flash-Next.
- On the Mac, run checks via `scripts/check_guarded.sh`, never `tools/check`,
  in a checkout that serves models.
