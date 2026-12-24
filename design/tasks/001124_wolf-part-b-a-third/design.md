# Design: Wolf Part B - Keep Out a Third-Party Pack Already on the Machine

## What was verified by reading the code (main `ea699755b`, nothing run)

| Audit item | Confirmed at (current tree) |
| --- | --- |
| B1(a) file decides before the named size | `install_nemochonk` setup.py ≈17121-17140: `local = nemochonk_family.local_model_in(p, build=a.model)`, then `model = build_of_file(local) or (resolved_req if resolved_req in BUILDS ...)`. Part A's named-size check (main() at train_policy.py 1378-1382) only catches a *named* third-party size; with an allowed size named, the file wins silently. `nemochonk_family.build_of_file` maps CHiPS names via `ALL_MODEL_FILES` (kept whole). |
| B1(b) glimmer folder fallback | `glimmer_family.local_model_in` ≈486-501: named build's file absent → `for b in ALL_BUILDS` (filtered by Part A → misses CHiPS builds) → fallback `ggufs[0] if len(ggufs) == 1` returns the single third-party file. `install_glimmer` setup.py 16681 then sets `resolved_model = build_of_file(local) or resolve_build(a.model)` — the file wins. |
| B1(c) adopt.py unhooked | `terminal/strata_cli/launch/adopt.py` `plan()`: nemochonk 308-349 (`build = build_of_file(native) or ...`, line 328), glimmer 350-379 (`build_of_file` at 356). `adopt` is not in `HOOK_SITES`. |
| B1(d) MCP judges names only | train_policy.py 1819-1832 `_hook_mcp`'s `install_plan` wrapper judges `family`/`model`; the tool signature (strata_mcp.py ≈3992) also takes `gguf_dir`, `gguf_files`. |
| B1(e) scan | Sets are built from `mod.BUILDS`/`mod.ALL_BUILDS` (model_scan.py 251-268) — filtered by Part A under a policy, so the third-party registry sets are gone; a found file can still become a startable row via `_unpinned_models` (model_scan.py 665-680, `"can_start": True, "custom": True`) or via generic/custom rows. What exactly remains red is decided by the tests first (ticket's order). |
| B1(f) fetch shortcut | `glimmer_fetch` setup.py 16628-16643 (`glimmer_have` at 16619 accepts any present file when `--gguf-dir` is set); reached from `install_glimmer` line 16769 `path = local if local is not None else glimmer_fetch(...)`; twin `nemochonk_fetch` 16918 (also used for shard/optional fetches at 17024-17063). |
| B2 config_refusal | train_policy.py ≈440-475: reads arch/exe/family/split_fallback/scripted_refusal/vision; never `args` or `model_name`. `WHY` at 530-532; `server_line` at 534; `sentences()["ROW"]` = "Not run by the {train} release of Strata." at 518. |
| B3 HF cache | setup.py 4099-4117 (`from strata_control import discovery as _disc`, `cached = _disc.find_in_hf_cache(url, ...)` ahead of any opener, `shutil.copyfile`, "reused from Hugging Face cache", `return`); transfer.py 423-435 same via `_disc`. `discovery.find_in_hf_cache` at discovery.py 570-620. `url_reason` ignores network mode; `check_url` (654) is the mode-aware gate used by the opener. |
| B4 bake | `_switch_sources` (tools/fork/fork_release.py 544-564): `set` xor `keep_hosts`, and it hard-requires a `sources` list; validation at ≈259-276 likewise. `wolf.json`: `glimmer-sources.json` in `package.keep`, `nemochonk-sources.json` rule keep_hosts-only. `glimmer_family.kujirachan_*()` fall back to built-in constants on empty keys (≈602-623). `nemochonk_family.chips_released()` reads the baked file (`chips_released` is True in upstream's). |
| W10 dsv41 | `dsv41_family.sources_doc()` (dsv41_family.py 341-354) answers `"released": True` when the packaged file is missing. Harmless (the family id is refused everywhere); one sentence in WOLF.md's known gaps, no code change. |

Both setups also have the `own` fetch-family (`*_fetch_optional`) and `install_nemochonk` fetches companions the
same way — the judgement must sit **before** any of these run, not inside each fetch.

## Architecture: one judgement, four call sites, one new hook plumbing

### The file judgement (shared helper in `train_policy`)

A single helper, e.g. `file_refusal(family_id, path_or_folder, named_size=None) -> str | None` (name yours):

- No policy, or a policy with `start_excluded: "allow"` → `None` at once (a tree with no policy behaves as
  before; so does a train that lists these repositories — the policy's `repos` list is the switch).
- Collect candidate files: a file path is one candidate; a folder contributes the files the family's **original**
  file tables know plus any single-model fallback the family's own `local_model_in` would hand back (reuse
  `nemochonk_family.local_model_in` / `glimmer_family.local_model_in` rather than re-implementing the search —
  that keeps the "what would upstream adopt here" answer identical).
- Map each candidate with the original tables (`build_of_file` / the file-name dicts — both kept whole by Part
  A). A file that maps to a build with `size_allowed(family, build)` False → return the refusal sentence
  (`not_offered(...)` worded from the file's build, naming no left-out model). A file nothing maps to → `None`
  (unknown community files behave as today).

Judging the file, not only the name, is the point: upstream's tables are still in the tree (Part A kept them
whole on purpose so upstream's installer would know the names), so recognition costs nothing new.

### Call site 1 — the setup hook's installer wrapper (B1 a, b, f)

`_hook_setup` already wraps every `install_<family>(a, family, ...)` (train_policy.py 1403-1408, applied at
1541-1545). Extend `installer`: after the family check, when the args carry a local source (`--gguf-dir`, or the
family's models folder that upstream would adopt from), call the file judgement for `(family, path, a.model)` and
`stop(not_offered(...))` before `upstream()` runs. This sits ahead of every `*_fetch`/`*_fetch_optional`
shortcut, closing road (f) as a consequence — no edit inside `glimmer_fetch`/`nemochonk_fetch` needed.

### Call site 2 — the MCP `install_plan` wrapper (B1 d)

Extend the existing wrapper (1819-1832): judge `gguf_dir` (file or folder) and each `gguf_files` value with the
file judgement for the resolved family; refuse with `tool_error(not_offered(...))`, the same shape the wrapper
already uses for a refused family/size.

### Call site 3 — a new hook site on `adopt.py` (B1 c)

Add `{"file": "terminal/strata_cli/launch/adopt.py", "where": "eof", "hook": "adopt"}` to `HOOK_SITES`,
`HOOK_NEEDS["adopt"] = ("plan",)`, `_hook_adopt`, and the `_HOOKS` entry. The hook wraps `plan`: after upstream
resolves the native file (or in front of it — judge the same way upstream would: the file named by
`--model-path` / the first shard `model_files` finds), run the file judgement and return
`(None, [not_offered(...)])` in upstream's `(cfg, problems)` shape. The baked `adopt.py` must still import
`strata_control` — follow the pattern of the other `strata_cli` sites (they carry `"path"` only when run as a
program; `catalog.py` is the nearest example).

### Call site 4 — the scan (B1 e)

Extend `_hook_model_scan`: any build row whose family is allowed but whose `model` maps to a non-offered
repository (via the original tables) gets the left-out-family treatment `_generic_sets` already gives:
`can_start = False`, sources/bytes blanked on missing entries, `note = sentences()["ROW"]`. Cover the
registry-set rows and the `_unpinned_models`/generic rows; write the tests first to learn which roads are still
red after Part A and only add what they show.

### B2 — `config_refusal` gains "train-size"

In `config_refusal` (after the existing engine/family reasons so a refused family keeps answering
`train-family`/`train-engine` first — the order test at test_fork_train_policy.py 574 depends on that): resolve
the config's family (`cfg.get("family")` or `config_family(cfg)`); when it is `nemochonk` or `glimmer`, find the
model path in `args` (the `--model` value; for glimmer take the path where `glimmer_fit.launch_plan` puts the
model — confirm against `adopt.py` 350-379), map with the family's original tables, and return `"train-size"`
when `size_allowed` is False. Files stay untouched. Add `"train-size": "its model file is not one of this
release's"` to `WHY` (must not name a left-out model: the `names_left_out(server_line(why))` test checks that).
`RunConfigs.REFUSED` gains the two rows from requirements.md — the looping tests then cover refusal, wording and
server line.

This also second-lines B1(c): a config written before this change (or by another non-Wolf Terminal sharing the
data folder) is refused again at `strata serve`.

### B3 — the discovery hook

- `HOOK_SITES` gains `{"file": "terminal/strata_control/discovery.py", "where": "eof", "hook": "discovery"}`;
  `HOOK_NEEDS["discovery"] = ("find_in_hf_cache",)`; `_hook_discovery` wraps `find_in_hf_cache`:
  `return None if url_reason(url) is not None else upstream(url, **kwargs)` — per the ticket, the wrap consults
  `url_reason` (the raw rule), not `check_url`. Rationale: a cache copy arrives with no request, so there is no
  log-only softening to give it; in network mode `off` the wrap is stricter than a download would be, which is
  the deliberate reading of the ticket (record it in the PR). With no policy `url_reason` is always `None`, so
  behaviour is unchanged.
- Add `"discovery"` to the self-test's hooked-file lists in `test_fork_train_policy.py` (`APPLIED_IN_BAKED`
  line 1655 and `HOOKED` line 1685). `HOOK_SITES` itself is the pin list the bake and the self-test iterate —
  no other pin edits.
- Both twins are covered by the one wrap: setup.py's `download` (4099-4117) and `transfer` (423-435) reach the
  function through the module object.

### B4 — the bake

- `_switch_sources`: accept a rule with both keys — apply `set` first, then filter by `keep_hosts`. Keep the
  `set`-key validation (every key must exist in the file, fail closed on an upstream change). A file without a
  `sources` list is fine as long as its rule has no `keep_hosts` (glimmer's file has none). Update the
  validation at fork_release.py ≈269 and the `sources_note` in wolf.json.
- `wolf.json`: move `terminal/data/glimmer-sources.json` from `keep` to `sources` with
  `{"set": {"kujirachan_gsq_repo": "", "kujirachan_gsq_revision": "", "kujirachan_unsloth_repo": "",
  "kujirachan_unsloth_revision": "", "note": "<the note without the Kujirachan sentence>"}}`; change the
  nemochonk rule to both keys with `"chips_released": false`, `"chips_sources": []` and a reworded `note`.
  Rewording the notes via `set` keeps the strict "no kujirachan under the package's data folder" test passing
  (open question 2 in requirements.md).
- The recognition does **not** depend on the shipped keys: `glimmer_family.kujirachan_*()` fall back to the
  built-in module constants on empty values, so `build_repo()` still names the third-party repositories and
  `size_allowed("glimmer", "CHiPS-NVFP4")` stays False on the baked copy — the caution test proves it on the
  baked tree (same way the existing wolf-release tests load it).
- `nemochonk_family.chips_released()` then reads `false` from the baked file, so upstream's own offer paths for
  the packs switch off too — belt and braces beside the policy's repo list.

## Docs

- `docs/WOLF.md`, in "What a Wolf Terminal does differently": a new short block — a pack file the Terminal can
  recognise as a third party's (by its file name against the family's file tables) is left alone and the install,
  the `--model-path` start, the MCP install and the scan stop with the train's sentence; a run config of one is
  refused at serve with exit 2 and the files stay untouched; a pinned file of a non-listed repository is not
  copied out of the Hugging Face cache, and the fetch then answers to the network rule; renaming a file defeats
  the recognition — "a filter, not a lock". Known gaps gains the dsv41 `sources_doc()` sentence.
- `docs/FORK.md` v0.2.41 entry: drop the "still open (Part B ...)" sentence and the "No Wolf tag may be cut from
  this base until ..." sentence when every B item is closed or named as a known gap beside the owner's rule.

## Order of work (the ticket's contract)

1. Rebase on main, read Part A's diff (it filters `glimmer_family`/`nemochonk_family` public size lists at the
   end of each module and keeps upstream's originals).
2. Write the failing tests first; run them on main to record which roads Part A already closed (the multi-file
   folder case in B1(b) may be closed; the single-file fallback and the other roads should be red).
3. Implement; make the tests green; keep upstream's `test_kujirachan_chips.py` and all no-policy behaviour
   untouched and green.
4. Bake/policy JSON last (B4), then the baked-package tests, then docs.

## Notes for the implementer (learnings)

- Hooks are one `hook_line` per file written by the bake; a hook function must work in two modes — module copy
  loaded for its tables (no `sys.argv`, must return at once without a policy) and run as a program. Follow
  `_hook_catalog`/`_hook_mcp` for the pattern and the `HookError` fail-closed checks; every name in `HOOK_NEEDS`
  is also checked in the file text by the bake, so name upstream's functions exactly, never loosely.
- The Wolf tests drive setup as a program in a child process with the hook line applied (see
  `test_fork_train_policy.py` 1954-1970: `ns["install_glimmer"]` with an `a(...)` args stand-in, `ask` stood in
  to catch the menu). Reuse that harness for the install tests.
- `sentences()["ROW"]` is the train's scan note; `not_offered(what)` is the one-sentence refusal used everywhere
  (setup, MCP, launch) — reuse it rather than new words, except the `WHY` entry for run configs.
- The GPU is shared and this ticket needs none of it; everything here is CPU/test work.
- Scratch under `.scratch/`; do not regenerate `terminal/data/settings-register.json` in the sandbox.
