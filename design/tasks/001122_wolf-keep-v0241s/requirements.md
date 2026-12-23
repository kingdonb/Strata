# Requirements: Wolf keeps v0.2.41's Kujirachan CHiPS-Abliterated packs out

## Background

Upstream v0.2.41 added third-party "Kujirachan CHiPS-Abliterated" packs for two families the Wolf train offers (NemoChonk, Muse-Glimmer). The Wolf rule is Western weights only, from vetted sources (the maker, upstream, ISTA-DASLab / Unsloth / Inco AI). Kujirachan is not on that list. A first ticket landed in commit `cbc815d31` (on top of main `6286538a8`): `train_policy.size_allowed()`/`size_repository()`, `_prune_tables()` (menus, model list, recommendation, install tool), the `setup.py` main() wrapper, `Tools.install_plan`, and the first tests (`Names` class, `BakedCopy`, e2e, release). The network rule already refuses the Kujirachan fetch.

What is still reachable in Wolf today (found by reading the code):

| # | Surface | Where |
|---|---------|-------|
| 1 | `strata launch --plan --family nemochonk --model CHiPS-Ultra` resolves and prints a plan | `terminal/strata_cli/launch/catalog.py` `resolve()` early-returns for nemochonk/glimmer (`resolve_build`) before reading the pruned tables |
| 2 | A third-party pack file already on the disk | `model_scan.py` `build_sets` (CHiPS sets carry `Hugging Face Kujirachan/...` as the model slot's source, `src_label` ~line 280), `adopt.py` ~line 310 and `runner.py` ~line 1961 map a found file to the CHiPS build |
| 3 | Wolf's words name the third party | `GLIMMER_FAMILIES['glimmer']['about']` (`setup.py` ~16282), `glimmer_family.BY` (~21); `setup.py` "choose: ..." fail lists (~16653, ~17099) and the "install Compact, Ultra, CHiPS-Compact, or CHiPS-Ultra (.strata) instead" hint (~17092) |
| 4 | Unknown paths | the independent Wolf audit findings (reviewer pastes them into the ticket) |

## Scope (this ticket, after cbc815d31)

1. **The launch catalog**: a Wolf Terminal refuses `--family nemochonk --model CHiPS-Ultra` (and every other size whose repository the policy does not list) with the train's words, and never prints a plan for it.
2. **A third-party pack file already on the disk**: the train does not offer, name or fetch it; a person's own community file of an allowed family is listed as their own file and starts; the listing must not print the third party's name as an offer.
3. **The train's words**: the Wolf menu, family rows and error hints name no Kujirachan pack as an offer.
4. **The audit findings**: triage each path the reviewer's independent audit names.

## User stories

- **A person using a Wolf Terminal**: `strata launch --plan --family nemochonk --model CHiPS-Ultra` stops with one sentence in the train's words ("The model CHiPS-Ultra is not part of the Wolf release of Strata. It offers only …"), exit code 2, nothing downloaded or started. `--family glimmer --model CHiPS-NVFP4` and `GSQ-RCO-CHiPS-IQ3_S` behave the same.
- **A person who downloaded a CHiPS pack themselves**: the pack on my disk is my own file, the same as any other community file of a family the train runs: the scan lists it as my own file, and it starts. No row offers to download it and no row names where it came from.
- **An assistant connected to a Wolf Terminal's MCP server**: every menu, size list and tool I can see names only the train's sizes; installing a CHiPS size is refused with the train's words (already landed); no text I am given names the third party as an offer.
- **The fork owner**: every one of these refusals has a test that fails when it regresses; docs say the rule in plain words; no Wolf tag is cut until this lands.

## Acceptance criteria

1. The new tests fail on main before the change and pass after (show both — the failing run and the passing run).
2. A new e2e test shows `strata launch --plan --family nemochonk --model CHiPS-Ultra` refused with the Wolf sentence on a baked Terminal (exit 2; stderr carries `not_offered("The model CHiPS-Ultra")`; the same for `--family glimmer --model CHiPS-NVFP4`).
3. The Fork check passes (the cleanroom check, the fork's own Python tests, the Cascade-3 CPU build with CTest — run the same steps locally before pushing; a red Fork check is yours to fix).
4. Under Wolf, no reachable scan set, pin or download row names the Kujirachan repository or offers a CHiPS pack for download; a pack found on the disk is listed as the person's own file with no third-party source label.
5. Under Wolf, the glimmer family row (its `about` and `by` as `tables()`/`model_table()` return them) and the `setup.py` error hints name no Kujirachan pack; the "choose: ..." lists hold only the sizes the train offers.
6. `docs/FORK.md`'s v0.2.41 "Not done yet (found by reading the code, not by a run)" sentence is removed; the entry says how the packs are excluded and what happens to a pack file on the disk.
7. `docs/WOLF.md` says in plain words what happens to a third-party pack.
8. The default `mbp.rtx` train is unchanged: upstream's `terminal/tests/terminal/test_kujirachan_chips.py` still passes untouched, and the train-policy module keeps its no-policy no-op behaviour (the `without`/tree fingerprint comparisons still agree).
9. The PR title starts with `[Other]`; the body uses `.github/pull_request_template.md` headings verbatim, in order, and carries a plain "Not run" list; each listed check has the exact command, the machine, and the count.

## Non-goals

- The default `mbp.rtx` train: it follows upstream. No Wolf hook may change a no-policy build's behaviour.
- No engine or Cascade-3 work; no new dependency; no Wolf tag in this ticket.
- The app catalogs (`app/host/src/lib/glimmer-catalog.ts`, `nemochonk-catalog.ts`, `native-catalog.ts`) and the baked `terminal/data/*-sources.json` third-party keys are not named in the remaining scope — see Open Questions.

## Open Questions

- **The baked sources JSON**: the baked Wolf package still carries `terminal/data/nemochonk-sources.json` (`chips_released: true`, `chips_sources` with the Kujirachan URL, and a note naming Kujirachan) and `terminal/data/glimmer-sources.json` (`kujirachan_gsq_repo`, `kujirachan_unsloth_repo`, note). The current `package.sources` rule vocabulary (`set` over existing keys, `keep_hosts`) can false the flags but cannot delete keys or rewrite the note, so a case-insensitive grep of the baked package still finds "Kujirachan" there. The remaining scope list does not name these files. Ruling them out in this ticket means growing `_switch_sources` (e.g. a "drop keys / rewrite note" rule) and two `wolf.json` rows — in scope, or left for the audit findings (item 4)?
- **The app catalogs**: the desktop app's own label helpers still turn a CHiPS model id into "Kujirachan CHiPS …" labels, and the bake does not touch `app/` at all. Is this in scope for this ticket (fork-side edit of upstream's app files), or does it wait for the audit findings?
- **Item 4**: the reviewer's independent Wolf audit findings will be pasted into the ticket during the work; any path they name that the three items above do not cover becomes part of this ticket's scope at that point. Confirm that is the intended cut.
