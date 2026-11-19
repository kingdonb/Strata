# Design: Pick Low-Hanging Fruit in the Strata Fork Post-Sync

## Review position (carried over)

- Upstream v0.2.15 merged 2026-11-17 (`b5bbc384d`); fork main `64da13aab`
  (PR #38), released as `v0.2.15-mbp.rtx.2` (feed sequence 127002).
- Fork footprint vs upstream: 111 files, +18,089/-101 — Qwen3.6 Metal, tool
  approval in the direct chat, built-in Strata tools, docs. Everything else is
  upstream's file, byte for byte.

## What gets implemented here, and how

### Fruit A — Qwen3.6 friendly labels in the app

`apps/host/src/lib/native-catalog.ts` L6: `nativeVersionLabel` maps bare size
names to labels (`Q2_0:'Fastest'`, `IQ3_XXS:'Balanced'`, …) and falls back to
the plain name. Qwen3.6 sizes therefore show plain names after the v0.2.15
merge dropped their labels.

Approach: extend the label lookup with a family-aware layer rather than
adding names to the existing map — the merge already dropped a `qwen36` label
map once (FORK.md "Qwen3.6 names in the app"), and the bare names
(`UD-Q2_K_XL`, `UD-Q4_K_XL`, `UD-Q6_K_XL`) are Flash-Next sets in `setup.py`
`MODELS` and `MAC_MODELS` (FORK.md "Names the two sides share"), so they must
never be relabelled in place. Concretely: `CatalogVersion` already carries
`sourceFamily`; pass it (or the model id) through `catalogVersionLabel` and
resolve Qwen3.6 labels from a qwen36-keyed record. Labels to propose:
"Most compact", "Fits small Macs", "Balanced", "Recommended" style, matching
the existing tone; exact strings at implementation time. Check
`apps/host/src/lib/native-catalog.ts` callers and the test files for where
labels are asserted; update tests. Typecheck + `npm test` in `apps/host`.

### Fruit B — the Mac drafter message vs reality

Upstream 0.2.15 known problem: "Mac: for a model whose list entry has no draft
layer, the plan and the start say 'Drafting: MTP' while nothing drafts. The
fix comes in the next release." Tree evidence found while planning:

- `strata_control/feed_models.py:344` sets `no_mtp` on `MAC_MODELS` entries
  for feed models with `drafter: none`.
- `strata_control/mac_fit.py:266` honours it in `engine_args` (no `--mtp`).
- `tests/terminal/test_feed_model_plan_drafter.py` covers the plan line for
  feed models (`drafter: none` → "Drafting: Off").

So the engine-args side and the feed plan line look covered. What is not
proven: the **start report** on Mac (the "Drafting: …" line the app/Terminal
show after the engine starts, `strata_cli/launch/runner.py`
`report_drafting` / `drafting.engine_info`) and non-feed Mac models with no
draft layer. Implementation: write a failing test first if a gap exists
(extend `tests/terminal/test_feed_model_plan_drafter.py` or add a Mac-path
test), fix in `runner.py`/`drafting.py` only where the gap is, keep the
closed set of reasons intact (`strata_control/drafting.py:827`).

### Fruit C — same-base update path: decision + docs

`strata update` refuses a release whose Control number is not higher, so a
`.2` on the same upstream base only reaches `.1` machines by re-running the
installer (both 0.2.15 release notes say so); FORK.md marks the question "not
decided". Options:

1. Keep the installer-rerun convention, write it into FORK.md (default).
2. Bump the fork Control's build digit per release (0.1.61.1, …) so
   `strata update` accepts same-base releases; needs a check that
   `strata_control/feed.py` `version_key` and the update comparison accept a
   four-part number and that upstream's next 0.1.62 still sorts above.

Option 2 is small but touches release tooling and sort order; it should be
its own follow-up unless the owner asks for it now. This task implements
option 1: a short FORK.md subsection ("Updating between releases on the same
base") recording the convention and the workaround.

## Not implementable from this checkout (owner-scheduled, unchanged)

- Qwen3.6 Metal gates on the merged engine (`q36_compile_test`,
  `q36_chunk_parity`, `prefix_plan_test`, `moe_sim`, then the model-loaded
  gates in `docs/QWEN36_METAL.md`).
- `./setup.sh --setup --family qwen36` end to end on the Mac.
- Building the fork's `macos-arm64-metal` engine package and adding it to the
  fork feed (`packaging/feed_tool.py build-feed/verify-feed`).
These stay follow-up tasks for an owner Mac window; FORK.md's post-merge
checklist already describes them.

## Validation plan

- `python -m pytest tests/terminal` (or at least the drafting, feed-model and
  launch test modules touched) — no regressions.
- `npm test` and the typecheck in `apps/host`.
- On a Mac: `scripts/check_guarded.sh` remains the owner's step (never
  `tools/check` in a serving checkout); nothing here requires it.

## Implementation notes (updated during implementation)

- **Upstream 0.2.16 restructured the tree** after planning: `apps/` → `app/`, the Terminal moved under `terminal/`
  (`terminal/strata_cli`, `terminal/strata_control`, `terminal/serve`, `terminal/tests`), the engine under `engine/`.
  The fork merged it (PR #39) and released `v0.2.16-mbp.rtx.1` (built from 522beaf67, feed sequence 128001) while
  this task ran. All paths above are the post-0.2.16 ones.
- **Fruit A as implemented:** `QWEN36_LABELS` in `app/host/src/lib/native-catalog.ts`, resolved in
  `catalogVersionLabel` from `version.sourceFamily === 'qwen36'`; UD-Q4_K_XL 'Smallest', UD-Q6_K_XL 'High quality'
  (an existing catalog key, s0824, so it translates), Q8_0 'Highest quality'; unknown sizes keep the plain name.
  Plain strings like the Gyro labels (which ship untranslated in upstream too), so no locale churn. Test:
  `app/host/tests/qwen36-labels.test.mjs` (esbuild-bundle pattern like languages-and-catalog.test.mjs; note
  `loadCatalog('de')` must be awaited before `tr` translates, and `nativeCatalogModels` seeds both display groups
  up front — unsloth sizes land in the `qwen3.8` group, so look families up by id, not by position).
- **Fruit B outcome: verified closed, no code change.** History: fork commits 35b776c34 (2026-11-08, plan line for
  `drafter: none` feed models, G14) and 519c7e8c0 (2026-11-09, start with no drafter + plan); safety net 4d3e390b2
  (2026-11-15). Upstream's 0.2.15 known problem ("Mac: the plan and the start say 'Drafting: MTP' while nothing
  drafts") was not fixed by upstream through 0.2.16, but the fork's own fix covers it. On the Mac the only
  no-draft-layer case is a feed model (`mac_fit.py` `no_mtp`); Qwen3.6's MTP layer is inside its GGUF, so it always
  drafts. Validation: 121 + 93 tests passed (`test_feed_model_plan_drafter`, the drafting modules,
  `test_fix3_0212`, `test_split_parallel`).
- **Fruit C as implemented:** the "Not decided" bullet in docs/FORK.md "Names and version numbers" became the
  recorded convention, citing the v0.2.15-mbp.rtx.2 release notes (installer rerun; `strata update --force` on the
  command line) and v0.2.16-mbp.rtx.1 (a newer base updates with `strata update` normally).
- **Sandbox env facts:** `app/host` had no node_modules — `npm ci` fixes it (esbuild is a transitive dep, not in
  package.json). Python: system python3 is 3.13 without pip; docs/ENVIRONMENT.md's bootstrap (venv --without-pip +
  get-pip.py) works; venv at /tmp/strata-venv with terminal/requirements.txt + requirements-dev.txt (pytest 9.1.1).
  Tests run from `terminal/` as `python -m pytest tests/terminal/...`.

## Learnings for future agents

- Source of truth for open work: `docs/FORK.md` ("Open work", "Releasing
  from the fork") plus each release note's "Not in this release" line.
- Fork releases: tags `vX-mbp.rtx.N`, feed sequence upstream × 1000 + N;
  same-base updates need the installer rerun (this task documents it).
- Mac validation/engine work needs an owner-named window; unscheduled work
  stays light. Never run `tools/check` in a serving checkout on a Mac — use
  `scripts/check_guarded.sh`.
- Qwen3.6 sizes must never be added under bare names to `MODELS`,
  `MAC_MODELS` or label maps — those names belong to Flash-Next; reach
  Qwen3.6 through its family.
- The feed-model `drafter: none` fix exists (`feed_models.py` → `no_mtp` →
  `mac_fit.engine_args`, test `tests/terminal/test_feed_model_plan_drafter.py`);
  upstream's Mac known problem is about the start-report side, which is the
  gap this task verifies.
