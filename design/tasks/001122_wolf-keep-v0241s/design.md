# Design: Wolf keeps v0.2.41's Kujirachan CHiPS-Abliterated packs out

All line references are to the tree at main `6286538a8` plus `cbc815d31`. The pattern for everything here is the one `train_policy.py` already uses: data (the policy), one-line hooks into upstream's files, refuse-or-reword, fail closed when upstream moves what a hook reads. Nothing may change a build that has no policy file.

## D1 — the launch catalog refuses (scope item 1)

`catalog.Catalog.resolve()` (line ~755) returns early for `family == "nemochonk"` (via `nemochonk_family.resolve_build`) and `family == "glimmer"` (via `glimmer_family.resolve_build`), so a CHiPS size named with its family resolves although the tables no longer hold it. Callers: `cmd.py` ~372 (`strata launch`, ValueError reaches `except ValueError → fail(str(e), 2)`, exit 2), `runner.py` ~2029/~2777 (both swallow it and pass the values on — then `setup.py` as a program refuses, which cbc815d31 already does).

- New hook site in `train_policy.HOOK_SITES`: `{"file": "terminal/strata_cli/launch/catalog.py", "where": "eof", "hook": "catalog"}`, `HOOK_NEEDS["catalog"] = ("Catalog", "resolve")`. The bake appends the line; `needs_problem_in`/`site_problem` pin the names.
- `_hook_catalog(ns)` wraps the `Catalog.resolve` method (`_wrap_method`). The wrapper calls upstream's `resolve`, then raises `ValueError(not_offered(f"The model {model}"))` when `size_allowed(family, model)` is False. Without a policy the hook line returns at once (the whole hook function is not even called).
- The refusal sentence echoes the name the person typed, exactly like `size_repository`-based refusals already do (`not_offered` produces "The model CHiPS-Ultra is not part of the Wolf release of Strata. It offers only …").
- `runner.py`'s two swallow-and-pass sites stay as they are: they hand the name to `setup.py`, which refuses it (test that, do not change runner).

Pins that a new hook site moves — update exactly, do not loosen:
- `terminal/tests/terminal/test_fork_train_policy.py:1640` `APPLIED_IN_BAKED = ["custom", "hy4_gguf", "mcp", "model_scan", "netpolicy", "retired", "setup"]` → `"catalog"` first (alphabetical).
- `:1670` `HOOKED = (retired, models, model_scan, …)` → the catalog module (`from strata_cli.launch import catalog as C` is already imported in `FINGERPRINT`).
- The e2e/release hook-place tests read the real `HOOK_SITES` table (adaptive); re-run them to confirm nothing else pinned a count.

## D2 — a third-party pack on the disk is the person's own file (scope item 2)

Decided (owner's rule, from the ticket): the train does not offer, name or fetch such a pack; a person's own community file of an allowed family is **listed as the person's own file and started**; the listing must not print the third party's name as an offer.

What that means for the code:

- `model_scan.build_sets` (line ~251-291): under the policy, drop the sets of allowed families whose build is not offered (`size_allowed(family, model)` False — same rule as the existing `family_refused` filter in `_hook_model_scan`). A found CHiPS pack then matches no catalog pin and falls into the scan's own grouping of the person's own files (`_generic_sets` rows / "own-files import plan instead of Start"), which carries no source label. A pack that is not on the disk is offered nowhere.
- If the own-files grouping cannot list/start a found `.strata` pack of an allowed family, fall back to keeping the set but strip the third party from it: the model slot's `src_label` ("Hugging Face Kujirachan/…", ~line 280) and any missing-file download place become no source (the `_generic_sets` reword does exactly this shape for refused families: `source: ""`, `download_gb: 0`, the train's own note). Decide by reading the real scan flow; the tests pin the outcome, not the branch.
- `models.plan_import` (the `models.py` hook): a CHiPS pack inspects as nemochonk, an allowed family → allowed. Do not change it: starting the person's own file is the decided behaviour.
- `adopt.py` ~310 and `runner.py` ~1961 keep mapping a found file to the CHiPS build (fit tables, engine args): that is the person's own file being adopted, not an offer. Only make sure nothing in those paths *prints* a Kujirachan source as an offer (adopt prints the pack's own file names — that is the file's name, fine).
- `nemochonk_family.chips_released()` / `glimmer_family`'s Kujirachan resolvers read `terminal/data/*-sources.json`, whose keys the bake leaves alone — see the Open Question in requirements.md.

## D3 — the train's words: rewording, and not_named (scope item 3)

Two mechanisms, both existing patterns:

1. **Exact-text reword pins in `_prune_tables`** (it already mutates kept families' entries, and both the setup hook and the mcp `Strata.setup_module` wrapper run it, so one change covers `setup.py` as a program, the MCP server, `strata launch` and the app): for each kept family's `about`/`by` text fields, apply pinned old→new pairs; then, if the field still holds a `names_left_out` word, raise `HookError` (fail closed — upstream changed the text; the release gate catches it). Pins (tree as of `6286538a8`):
   - `about`: "…: GSQ-RCO (IQ2_XS..IQ3_S), Unsloth, Meta, and Kujirachan CHiPS-Abliterated GGUF packs from 8 GB hybrid up to 119 GB UMA" → the same sentence minus the third party and minus the 119 GB UMA range (that range belonged to the CHiPS packs; state a range only if the offered builds' pinned byte sizes support it — sizes are data, not a benchmark claim).
   - `by`: "Meta Superintelligence Labs (GSQ-RCO, Unsloth, Meta official, and Kujirachan CHiPS-Abliterated GGUF packs)" → "Meta Superintelligence Labs (GSQ-RCO, Unsloth, Meta official)".
2. **A `fail` wrapper in the setup hook** for the error hints that list sizes: when the command line names an allowed family (`named_now()` already exists in the hook), filter comma/" or "-separated size names in `fail()`'s hint arguments, keeping only the names `size_allowed(family, name)` offers (unknown words pass through untouched). Covers all three leak sites: the two `"choose: " + ", ".join(...BUILDS)` lists (~16653, ~17099) and "install Compact, Ultra, CHiPS-Compact, or CHiPS-Ultra (.strata) instead" (~17092, the " (.strata)" suffix stays attached to the last kept item). No family named → no filtering.

**not_named decision**: add **"Kujirachan"** to `wolf.policy.json`'s `not_named` (and adjust `not_named_note` to say the list also holds the third party's name). It is a maker name that never needs to appear in an assistant-facing text; adding it arms every existing wording check (self-test `_words`, the baked-guide audit) against future regressions for free. Do **not** add "CHiPS": it is part of upstream's size ids and of the pack file's own name — the accepted refusal sentence must echo the typed name ("The model CHiPS-Ultra is not part of …"), and a person's own file row carries the file's name. That matches how the list behaves today (model names, not size ids; refusals echo size ids like `q2_0`).

Self-test checks to add (the release gate catches regressions in every baked Terminal):
- the catalog's `resolve` refuses a size whose repository the policy does not list (build a `strata_cli.launch.catalog.Catalog` the way the BAKED child does) and still resolves the train's sizes;
- no kept family's `about`/`by` text holds a `names_left_out` word;
- `model_scan.build_sets()` holds no set or pin of a size the train does not offer, and no pin whose source names a repository the policy does not list.

## D4 — the audit findings (scope item 4)

The reviewer pastes the independent Wolf audit findings into the ticket during implementation. For each named path: reproduce or read it, decide against the owner rule (does not offer / name / fetch), give it a test that fails on main, and note in the PR what came from the audit and what was already covered. Anything out of this ticket's scope goes back to the ticket text, not silently dropped.

## Test plan

| Scope item | Where | What the test pins |
|---|---|---|
| 1 | `test_fork_train_policy.py` (`Names`/`BakedCopy`), `BAKED` child's `out["resolve"]` gains `("CHiPS-Ultra", "nemochonk")`, `("CHiPS-NVFP4", "glimmer")` | ValueError carries the `not_offered` sentence; `("ultra", None)` etc. still resolve; `runner.py` sites still pass through to setup's refusal |
| 1 | `test_fork_wolf_e2e.py` | `strata launch --plan --family nemochonk --model CHiPS-Ultra` on the baked copy: exit 2, Wolf sentence, no plan, no download |
| 2 | `test_fork_train_policy.py` (scan fixtures) | `build_sets()` under the policy holds no CHiPS set and no pin naming Kujirachan; a found CHiPS pack is listed as the person's own file with no source label |
| 3 | `test_fork_train_policy.py` (`PROGRAM` child, `BakedCopy`) | the glimmer `about`/`by` as `tables()` returns them hold no Kujirachan; the three fail hints keep only offered sizes |
| all | self-test additions in `train_policy.py` | the three checks under D3 |

Discipline: rebase onto `main` before the PR and say which commit; run `python3 tools/check_no_ggml.py --sources`, `python3 -m py_compile` on changed `.py` files after every edit, `git status` for stray files; keep scratch under `.scratch/`; wrap test runs in `timeout`; target the three test files plus the self-test gate, not the whole suite.

## Notes for implementers (learnings from the discovery pass)

- The launch catalog reads setup.py's tables through the MCP module's `Strata` object (`catalog.py` line ~382), so one in-place mutation by the setup hook's prune pass covers `strata launch`, the MCP server and the app at once.
- `resolve()` leaks only when `--family` names the family; without a family, `CHiPS-Ultra` already falls through to the pruned models list and gets the ordinary "There is no model called" ValueError.
- A new `HOOK_SITES` entry is table-driven everywhere except two hard-coded pins (`APPLIED_IN_BAKED`, `HOOKED` in `test_fork_train_policy.py`).
- The e2e bakes a real copy of the tree (`WolfEndToEnd.setUpClass`); the new CLI-level test goes there, cheap child-script assertions go to `test_fork_train_policy.py`.
- The refusal sentence echoing the refused size's name is the established shape (e.g. `q2_0`); `not_named` holds model names, never size ids.
- No upstream fix exists to carry across engines here (the train policy is the fork's own mechanism; its wording pattern came from `retired.py`). Searched `git log --oneline -i --grep=third\|vendor -- terminal/` during discovery: no upstream class-of-fix applies.
