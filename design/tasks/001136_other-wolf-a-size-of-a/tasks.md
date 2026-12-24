# Implementation Tasks: Wolf — a size of a model is offered only when the policy names it

## Policy file

- [x] Add `"sizes"` and `"sizes_left_out"` to every family entry of `tools/fork/trains/wolf.policy.json`, filled exactly as requirements.md AC1 lists them (inkling-2-mini 5, nemochonk 2, cascade-3 1, glimmer 21; left out: nemochonk 5, glimmer 20), with a few-words reason per left-out build that names no model beyond its key (the GSQ-RCO reason is the reviewer's words: "not published by upstream yet; to be ruled on when it is")
- [x] Extend the file's top `"note"` with one sentence: the sizes a Wolf Terminal offers are the ones `"sizes"` names, and the bake and the policy's self-test compare the lists with the family modules at every sync

## Runtime rules (terminal/strata_control/train_policy.py)

- [x] `_check()`: per family, validate `"sizes"` (required, non-empty list of non-empty strings via `_strings(..., need=True)`; a doubled name — case-insensitive — is a `PolicyError` naming the first double) and `"sizes_left_out"` (optional object, non-empty text keys and reasons; a name in both lists is a `PolicyError` naming it); every message carries the family's `fid`
- [x] `family()` entries carry `"sizes"` (tuple) and `"sizes_left_out"` (dict); keep `repos_as_written` and the rest unchanged
- [x] Add `size_build_known(family_id, size) -> str | None`: resolver first (`nemochonk_family.resolve_build`, `glimmer_family.resolve_build`), else case-insensitive match against the family's catalog about table (`inkling_family.BUILD_ABOUT`, `nemochonk_family.ALL_BUILD_ABOUT`, `glimmer_family.BUILD_ABOUT`, `cascade3_family.BUILD_ABOUT`); `HookError` with the "looked at again" wording when upstream renamed what is read; `None` for a name no catalog holds
- [x] `size_allowed()`: with a policy, refuse a known build whose canonical name is not in the family's `"sizes"` before today's repository rule; without a policy, unchanged; update the docstring (the list and the repository rule both hold, aliases resolved as `size_repository` does)
- [x] `_prune_tables()` (with `_prune_sizes`): also take the refused sizes out of a kept family's `"models"` and `"legacy_models"` (in place, both modes — the family ids stay; record what was taken in `_left_out_sizes[fid]` like the family hooks do); update the docstring. The reviewer's round-turn: a name in `"models"` or a public list is a build by definition — judged by the list itself (`_size_judged` with the name as the build), `"legacy_models"` keeps the plain `size_allowed()` judgment
- [x] Self-test: add the two-sides check `_sizes_ruled` (catalog = about table ∪ public size lists ∪ file-table keys, per family, vs `"sizes"` ∪ `"sizes_left_out"`, both directions, family and build named) and keep the existing `_families`/`_family_lists` checks green

## Bake comparison (tools/fork/fork_release.py)

- [x] Add `FAMILY_TABLES` constants (family id → module file → about table, public size lists, file-table keys — the union the reviewer asked for) and the `_BAKE_SIZE_READ` child script
- [x] Add the child-process reader (`sys.executable -I -B -c`, the tree's terminal/ first on sys.path, one JSON object out, a failing child stops the bake with its last line, no `__pycache__` in the tree that is packed) and `_train_sizes` with the two stop messages in the `terminal/data` ruling wording; a family id with no known module stops with its name and the constant's location
- [x] Call `_train_sizes(tree, policy, train)` in `_bake_train()` right after `load_policy(train)`

## Documentation (docs/WOLF.md)

- [x] Extend the third-party-packs bullet in "What a Wolf Terminal does differently" with the plain-words rule: the sizes a Wolf Terminal offers are the ones the policy names; a build upstream adds is offered nowhere until the owner has ruled on it
- [x] Add one bullet under "What stops by itself" for the new stop (a size the policy offers that upstream's module no longer has, or a build it neither offers nor leaves out — the bake and the self-test stop and name it)
- [x] Add one step to the sync checklist: rule on the sizes the bake names (add to `"sizes"` or `"sizes_left_out"` in the policy file)

## Tests (each new test must fail before the change)

- [x] Update the existing tests the new semantics legitimately move: `test_defaults_of_a_short_file` (sizes now required), `test_it_is_the_policys_list_that_decides_those_sizes` and `test_a_train_that_lists_the_repository_starts_its_packs` (the repository listed alone is no longer enough; the size named with it is), the Hooks `with_them` and BakedCopy `test_4` policies (added families need `"sizes"`), the self-test check count (23 → 24), and the cleanroom pin in `test_fork_wolf_release.py` (two programs started now: `git status` and the isolated reader child; `make_tree` copies the four family modules and `inkling_fit.py`)
- [~] `test_fork_train_policy.py`, `Names`/`PolicyFile`: the validation cases of AC3 (no `"sizes"`, empty, doubled — also case-doubled —, non-string, a name in both lists, a non-text reason), each asserting the family's id in the message
- [ ] `test_fork_train_policy.py`, `Names`: the comparison pin — each family's `"sizes"` ∪ `"sizes_left_out"` equals the union of the module's about table, public size lists and file-table keys, computed from the modules (never typed)
- [ ] `test_fork_train_policy.py`, `BakedCopy`: the made-up-build tests for nemochonk, glimmer and inkling (bake first, then edit the baked copy's family module(s) under a new constant the way upstream would, made-up repository in its own words, not wired into the file tables `size_repository()` reads); assert the name is in no size list, the install tool enum, refused by `--model` (setup program mode and the catalog), and the self-test exits 1 naming it
- [ ] `test_fork_train_policy.py`, `BakedCopy` (reviewer 4): a made-up build in NemoChonk's `BUILDS` only, with no about entry — it is on no menu; the self-test's comparison stops and names it (the bake side is test 2's variant)
- [ ] `test_fork_wolf_release.py`, `BakeStops`: the same three made-up builds through the bake — it stops, names the build and the family, writes nothing
- [ ] `test_fork_wolf_release.py`, `BakeStops`: a size taken out of upstream's table (`Compact` from `nemochonk_family.OFFICIAL_BUILDS`/catalog) — the bake stops saying the train offers a size upstream's module no longer has
- [ ] `test_fork_wolf_release.py`, `BakeStops` (reviewer 5): with a different `strata_control` already imported in the parent, the bake still sees the tree's own build (the child process is the tree's)
- [ ] `test_fork_train_policy.py`, `BakedCopy` (reviewer 6): in the baked copy, for every entry of upstream's alias tables whose target is a left-out build, `size_allowed()` says no — loop over `glimmer_family.BUILD_ALIASES`, do not type the spellings
- [ ] Run, one file at a time, and record the counts for the PR body: `python -m pytest terminal/tests/terminal/test_fork_train_policy.py -q`, then `test_fork_wolf_e2e.py`, `test_fork_wolf_release.py`, `test_kujirachan_chips.py` (~7 minutes together); the existing pins (the four families' lists, `len(sizes) == 18`, REACHED/REFUSED, `without["sizes"] == tree["sizes"]`) must hold unchanged
- [ ] `python3 tools/check_no_ggml.py --sources` (must report 0 problems); keep scratch artifacts under `.scratch/` and clean up before committing

## Pull request

- [ ] Rebase onto `main` (note the commit), push a branch, keep the filled template draft (see `pr-draft.md` in this folder) with the exact commands, machines and counts, and a "Not run" list (Metal build, the real 30B pack, sm_120 on hardware); PR title starts with `[Other]`; the coordinator opens the pull request
