# Implementation Tasks: Wolf — a size of a model is offered only when the policy names it

## Policy file

- [ ] Add `"sizes"` and `"sizes_left_out"` to every family entry of `tools/fork/trains/wolf.policy.json`, filled exactly as requirements.md AC1 lists them (inkling-2-mini 5, nemochonk 2, cascade-3 1, glimmer 21; left out: nemochonk 5, glimmer 20), with a few-words reason per left-out build that names no model beyond its key
- [ ] Extend the file's top `"note"` with one sentence: the sizes a Wolf Terminal offers are the ones `"sizes"` names, and the bake and the self-test compare the lists with the family modules at every sync

## Runtime rules (terminal/strata_control/train_policy.py)

- [ ] `_check()`: per family, validate `"sizes"` (required, non-empty list of non-empty strings via `_strings(..., need=True)`; a doubled name — case-insensitive — is a `PolicyError` naming the first double) and `"sizes_left_out"` (optional object, non-empty text keys and reasons; a name in both lists is a `PolicyError` naming it); every message carries the family's `fid`
- [ ] `family()` entries carry `"sizes"` (tuple) and `"sizes_left_out"` (dict); keep `repos_as_written` and the rest unchanged
- [ ] Add `size_build_known(family_id, size) -> str | None`: resolver first (`nemochonk_family.resolve_build`, `glimmer_family.resolve_build`), else case-insensitive match against the family's catalog about table (`inkling_family.BUILD_ABOUT`, `nemochonk_family.ALL_BUILD_ABOUT`, `glimmer_family.BUILD_ABOUT`, `cascade3_family.BUILD_ABOUT`); `HookError` with the "looked at again" wording when upstream renamed what is read; `None` for a name no catalog holds
- [ ] `size_allowed()`: with a policy, refuse a known build whose canonical name is not in the family's `"sizes"` before today's repository rule; without a policy, unchanged; update the docstring (the list and the repository rule both hold, aliases resolved as `size_repository` does)
- [ ] `_prune_tables()`: also take the refused sizes out of a kept family's `"models"` and `"legacy_models"` (in place, both modes — the family ids stay; record what was taken in `_left_out_sizes[fid]` like the family hooks do); update the docstring
- [ ] Self-test: add the two-sides check (catalog from the family modules' about tables vs `"sizes"` ∪ `"sizes_left_out"`, both directions, family and build named) and make sure the existing `_families`/`_family_lists` checks cover the pruned tables

## Bake comparison (tools/fork/fork_release.py)

- [ ] Add `FAMILY_MODULES` / `FAMILY_CATALOGS` constants (family id → module file → catalog table names, per design.md Key decision 5)
- [ ] Add the fresh module loader (importlib, throwaway spec name, `tree/terminal` temporarily on `sys.path`, "upstream moved or removed it" wording for a missing file or table)
- [ ] Add the comparison step in `_bake_train()` right after `load_policy(train)`, both directions, with the `terminal/data` ruling wording quoted in design.md; a family id with no known module stops with its name and the constant's location

## Documentation (docs/WOLF.md)

- [ ] Extend the third-party-packs bullet in "What a Wolf Terminal does differently" with the plain-words rule: the sizes a Wolf Terminal offers are the ones the policy names; a build upstream adds is offered nowhere until the owner has ruled on it
- [ ] Add one bullet under "What stops by itself" for the new stop (a size the policy offers that upstream's module no longer has, or a build it neither offers nor leaves out — the bake and the self-test stop and name it)
- [ ] Add one step to the sync checklist: rule on the sizes the bake names (add to `"sizes"` or `"sizes_left_out"` in the policy file)

## Tests (each new test must fail before the change)

- [ ] `test_fork_train_policy.py`, `Names`/`PolicyFile`: the validation cases of AC3 (no `"sizes"`, empty, doubled — also case-doubled —, non-string, a name in both lists, a non-text reason), each asserting the family's id in the message
- [ ] `test_fork_train_policy.py`, `Names`: the comparison pin — each family's `"sizes"` equals the catalog builds `size_allowed()` says yes to, computed from the modules (never typed)
- [ ] `test_fork_train_policy.py`, `BakedCopy`: the made-up-build tests for nemochonk, glimmer and inkling (bake first, then edit the baked copy's family module(s) under a new constant the way upstream would, made-up repository in its own words, not wired into the file tables `size_repository()` reads); assert the name is in no size list, the install tool enum, refused by `--model` (setup program mode and the catalog), and the self-test exits 1 naming it
- [ ] `test_fork_wolf_release.py`, `BakeStops`: the same three made-up builds through the bake — it stops, names the build and the family, writes nothing
- [ ] `test_fork_wolf_release.py`, `BakeStops`: a size taken out of upstream's table (`Compact` from `nemochonk_family.OFFICIAL_BUILDS`/catalog) — the bake stops saying the train offers a size upstream's module no longer has
- [ ] Run, one file at a time, and record the counts for the PR body: `python -m pytest terminal/tests/terminal/test_fork_train_policy.py -q`, then `test_fork_wolf_e2e.py`, `test_fork_wolf_release.py`, `test_kujirachan_chips.py` (~7 minutes together); the existing pins (the four families' lists, `len(sizes) == 18`, REACHED/REFUSED, `without["sizes"] == tree["sizes"]`) must hold unchanged
- [ ] `python3 tools/check_no_ggml.py --sources` (must report 0 problems); keep scratch artifacts under `.scratch/` and clean up before committing

## Pull request

- [ ] Rebase onto `main` (note the commit), push a branch, keep the filled template draft (see `pr-draft.md` in this folder) with the exact commands, machines and counts, and a "Not run" list (Metal build, the real 30B pack, sm_120 on hardware); PR title starts with `[Other]`; the coordinator opens the pull request
