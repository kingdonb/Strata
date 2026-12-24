# Requirements: Wolf — a size of a model is offered only when the policy names it

## Background

Wolf is the fork's release train that offers only models from sources the owner has vetted. Parts A (#212) and B (#222)
gave it `size_allowed()` (in `terminal/strata_control/train_policy.py`): with a policy, a size is offered only when the
repository `size_repository()` names for it is listed under the family's `"repos"`. That rule allows by default: it
knows two cases only (NemoChonk's CHiPS packs via `is_chips_build`, every Muse-Glimmer build via `build_repo`). Any
build whose repository the family module does not name — a new NemoChonk build, anything of Inkling-2-Mini or
Cascade-3, a Muse-Glimmer build whose file table `build_repo` does not know — passes, and the family hooks
(`_sizes_offered`) leave it on every menu until somebody edits the code. The download guard would refuse the file, so
the person is offered something that cannot be fetched. Upstream has done this once (0.2.41, the third party's packs)
and carries one more switched-off sub-build today (`GSQRCO_BUILDS`, `GSQRCO_RELEASED = False`).

Decided direction (not to be chosen again): an **explicit list** in `tools/fork/trains/wolf.policy.json`. Working the
answer out from the download addresses was looked at and dropped: mirrors, source overrides and four families with four
different address functions make a rule nobody can read.

## User stories

1. **As a Wolf user**, every size any menu, `--model` or the MCP install tool offers me is one the policy names. If
   upstream adds a build under a new constant at the next sync, my Terminal does not offer it until the owner has
   ruled on it.
2. **As the owner releasing Wolf**, every upstream sync makes me look at what changed in the four families' build
   catalogs: the bake and the self-test stop and name any build the policy neither offers nor leaves out, and any
   listed size upstream no longer has. I decide, in the policy file, and nothing shifts for users by accident.
3. **As a Wolf user with an installed pack of a size no longer offered** (an old Unsloth Inkling quant, a Muse-Glimmer
   extended Unsloth quant), my install keeps working and the build stays usable exactly as it is today.

## Acceptance criteria

### AC1 — The policy lists the sizes, per family

`tools/fork/trains/wolf.policy.json` gives every family `"sizes"`, written as upstream writes the names, filled with
exactly what a Wolf Terminal offers and keeps usable today — nothing may appear or disappear for a person. The lists
(computed from the modules of the current tree, not typed from memory):

- `inkling-2-mini` — `"sizes"`: `SQ-20`, `SQ-15`, `SQ-10`, `GSQ-RCO-IQ3_S`, `UD-Q4_K_XL`
  (= `inkling_family.BUILD_ABOUT` keys = `inkling_fit.ORDER`; the whole catalog passes today). `"sizes_left_out": {}`.
- `nemochonk` — `"sizes"`: `Ultra`, `Compact` (= `nemochonk_family.OFFICIAL_BUILDS`). `"sizes_left_out"`:
  `CHiPS-Ultra`, `CHiPS-Compact`, `GSQ-2.75`, `GSQ-3.0`, `GSQ-3.25` (= everything else of
  `nemochonk_family.ALL_BUILD_ABOUT`).
- `cascade-3` — `"sizes"`: `Q4G32` (= `cascade3_family.BUILD_ABOUT` keys = `cascade3_family.BUILDS`).
  `"sizes_left_out": {}`.
- `glimmer` — `"sizes"`: `GSQ-RCO-IQ2_XS`, `GSQ-RCO-IQ2_S`, `GSQ-RCO-IQ3_XXS`, `GSQ-RCO-IQ3_S`, `NVFP4`,
  `UD-Q4_K_XL`, `UD-IQ4_XS`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `Q8_0`, `BF16` (= `GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS`),
  `INT4-Q4_K` (= `META_BUILDS`), and `UD-Q5_K_L`, `UD-Q5_K_M`, `UD-Q3_K_XL`, `UD-IQ3_M`, `UD-IQ3_XXS`, `UD-Q2_K_XL`,
  `UD-IQ2_M`, `UD-IQ2_XS`, `UD-IQ2_XXS` (= `UNSLOTH_EXTENDED_BUILDS` — upstream keeps them as `legacy_models`:
  off the menu, kept working for an install that has one, and reachable by `--model` today, which the pin at
  `test_fork_train_policy.py` REACHED `["--family", "glimmer", "--model", "UD-Q5_K_L"]` holds). `"sizes_left_out"`:
  the 20 Kujirachan builds (`GSQ-RCO-CHiPS-IQ2_XS`, `GSQ-RCO-CHiPS-IQ2_S`, `GSQ-RCO-CHiPS-IQ3_XXS`,
  `GSQ-RCO-CHiPS-IQ3_S`, `CHiPS-NVFP4`, `CHiPS-UD-Q4_K_XL`, `CHiPS-UD-IQ4_XS`, `CHiPS-UD-Q5_K_XL`,
  `CHiPS-UD-Q6_K_XL`, `CHiPS-Q8_0`, `CHiPS-BF16`, `CHiPS-UD-Q5_K_L`, `CHiPS-UD-Q5_K_M`, `CHiPS-UD-Q3_K_XL`,
  `CHiPS-UD-IQ3_M`, `CHiPS-UD-IQ3_XXS`, `CHiPS-UD-Q2_K_XL`, `CHiPS-UD-IQ2_M`, `CHiPS-UD-IQ2_XS`,
  `CHiPS-UD-IQ2_XXS`).

Totals: 29 names in `"sizes"`, 25 in `"sizes_left_out"` — exactly the CHiPS packs (22 across the two families) and the
NemoChonk GSQ-RCO builds (3). Nothing else was found to rule on: the Inkling legacy quants (`LEGACY_BUILD_ABOUT`, 9),
NemoChonk's community sizes (`COMMUNITY_SIZES`, 16) and the Muse-Glimmer extended builds all pass `size_allowed()`
today and must keep passing (the REACHED pin above; `test_fork_train_policy.py` L401 also requires all of
`glimmer_family.UNSLOTH_BUILDS` — primary plus extended — to stay allowed).

Each family's **build catalog** (what the policy must rule on) is the about table upstream keeps its builds in, which
no hook filters: `inkling_family.BUILD_ABOUT`, `nemochonk_family.ALL_BUILD_ABOUT`, `glimmer_family.BUILD_ABOUT`,
`cascade3_family.BUILD_ABOUT`. Where upstream split a family's builds across an offered and a legacy/community table
(`LEGACY_BUILD_ABOUT`, `COMMUNITY_SIZES`), the legacy table stays outside the catalog: those names are not offered, so
they cannot leak into a menu, and they are judged by the repository rule of today, exactly as now.

### AC2 — size_allowed() honours the list

With a policy, `size_allowed()` says yes to a size **only when both** hold:

- the size is one the family's own module knows as one of its builds (its catalog), and its canonical name — resolved
  with upstream's own resolver (`nemochonk_family.resolve_build`, `glimmer_family.resolve_build`, which cover the
  alias tables) or, for the two families without a resolver, matched case-insensitively against the catalog's keys —
  is in that family's `"sizes"`;
- the repository rule of today passes (`size_repository()` returns None, or a repository the policy lists).

The list does not open what the repository rule closes, and the repository rule does not open what the list closes.
A name the family's module does not know as one of its builds is the person's own file, as today: not judged by the
list (`file_refused()` does its part). Without a policy file, everything behaves exactly as today.

### AC3 — A bad list is refused at load

`_check()` refuses the policy, with the family's name in the message, when a family has no `"sizes"`, an empty one, a
name twice (letter case does not count), or a non-string / blank entry. `"sizes_left_out"`, when present, must be a
JSON object of non-empty text names with non-empty text reasons; a name in both lists is refused. A tree with no
policy file behaves exactly as today.

### AC4 — The menus stay the policy's

The existing size filtering is extended so that the list decides every surface, not just the two families that have
module hooks today:

- the family hooks (glimmer, nemochonk) already filter the modules' public lists through `size_allowed()` — the new
  rule feeds them;
- `_prune_tables()` also takes the sizes a kept family's table holds that `size_allowed()` refuses out of that
  table's `"models"` and `"legacy_models"`, recorded like the family hooks record theirs, so that the catalog's size
  lists, the MCP install tool's choices and setup's size menu (module mode and program mode; the family ids stay,
  because program mode indexes them by name) never offer a size the policy does not name;
- `Catalog.resolve` and setup's `main()` already judge the resolved pair with `size_allowed()` — the new rule feeds
  them.

### AC5 — The bake makes a person decide at every sync

`tools/fork/fork_release.py bake` compares the policy's two lists against the build catalogs of the family modules
**in the tree that is baked** (loaded fresh from the tree's files, never a copied list), and stops:

- when a size in `"sizes"` is a name upstream's module no longer has;
- when a build of the module's catalog is in neither `"sizes"` nor `"sizes_left_out"`, naming the build and the
  family, with the words of the `terminal/data` ruling check ("read what it is, then add it to ...").

The bake writes nothing when it stops (it already stages every write).

### AC6 — The self-test compares the two sides too

`python -m strata_control.train_policy --selftest --expect wolf` gains the same comparison, reading the family
modules' catalogs (the about tables, which no hook filters) in the running Terminal, and fails with the family and the
build named, in either direction.

### AC7 — docs/WOLF.md says the rule

Where the size rule is described ("What a Wolf Terminal does differently", the third-party-packs bullet), the rule in
plain words: the sizes a Wolf Terminal offers are the ones the policy names, and a build upstream adds is not offered
until the owner has ruled on it. One bullet under "What stops by itself" for the new stop. One step in the sync
checklist: rule on what the bake names. The page's style (plain words, short sentences).

### AC8 — Tests

Each new test must fail before the change. The six tests of the request (see design.md "Test plan" for where and how):

1. A made-up build with a made-up repository is added to NemoChonk's, Muse-Glimmer's and Inkling's tables in a baked
   copy, each the way upstream would do it under a new constant, with no change to `train_policy.py` in the test: the
   Wolf policy does not offer it — not in the size lists, not by `--model`, not in the MCP install tool.
2. The same tree through the bake: it stops, and the message names the build and the family.
3. A size taken out of upstream's table: the bake stops.
4. A policy without `"sizes"` (and with an empty, doubled or non-string one): refused at load, with the family's name.
5. The existing pins hold: the four families' lists (`baked["sizes"]`), `len(sizes) == 18` in `test_fork_wolf_e2e.py`,
   the REACHED/REFUSED command lines.
6. Without a policy file, the size lists of all families are what upstream gives — compared, not typed in (the
   `BakedCopy.test_1` pin exists; it stays green).

## Constraints and rules (from the request)

- Files: `terminal/strata_control/train_policy.py`, `tools/fork/fork_release.py`,
  `tools/fork/trains/wolf.policy.json`, `docs/WOLF.md`, the tests. No line in upstream's own files (the hook lines the
  bake writes at build time are the established pattern and are not committed); no engine code;
  `terminal/data/settings-register.json` is not regenerated.
- No sentence a person reads may name a left-out model. The bake's messages are for the maintainer and may. The
  `"sizes_left_out"` reasons name no model beyond the key that already holds it.
- Under 600 changed lines if possible; say the number and why otherwise.
- PR title starts with `[Other]`; `.github/pull_request_template.md` filled in order (draft kept in the specs folder);
  push a branch; the coordinator opens the pull request.
- The Wolf release cadence policy is out of scope: no tags, no releases, no new sizes, not the default `-mbp.rtx`
  train, nothing Parts A and B already cover.

## One intended behaviour change (documented, pinned nowhere)

`--model GSQ-2.75 / GSQ-3.0 / GSQ-3.25` (and alias spellings) for NemoChonk now answer the train's not-offered line
instead of walking into upstream's not-released gate. They were never on a menu (`GSQRCO_BUILDS` is not in
`BUILDS`, and `GSQRCO_RELEASED = False` switches them off), upstream refuses the fetch either way, and no existing pin
covers these names (checked: no `GSQ-2.75`/`GSQ-3.0`/`GSQ-3.25` in the fork's test files). Everything else keeps
today's answers exactly.

## Open Questions

1. **The Inkling legacy quants and the Muse-Glimmer extended builds are in `"sizes"`, not in `"sizes_left_out"`.**
   They pass `size_allowed()` today (their repositories are listed) and must keep passing ("nothing may appear or
   disappear for a person"; the REACHED pin holds `--model UD-Q5_K_L`). So the list of offered-and-kept-usable sizes
   is 29 names, of which 20 are not on a fresh menu. If you would rather have `"sizes"` hold only the 20 menu names
   and put the 18 legacy/extended names in `"sizes_left_out"`, they would be refused at runtime — an installed pack of
   one would stop starting and drop out of menus — which reads as a regression to me. Confirm the 29-name reading?
2. **NemoChonk's GSQ-RCO builds (3) are in `"sizes_left_out"`, so they become refused by name.** They pass today's
   `size_allowed()` (the repository rule does not know them) but were never offered, and upstream's release switch
   keeps them unfetchable. This is the one behaviour change (above). Confirm it is wanted, per the fill list ("the
   GSQ-RCO builds")?
3. **`"sizes_left_out"` is written for every family** (empty `{}` where nothing is left out) so the ruling is visible
   at a glance. If you prefer the key only where it is non-empty, that is a two-line change in the file.
