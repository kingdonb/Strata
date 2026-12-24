# Design: Wolf — a size of a model is offered only when the policy names it

## The one idea

Today the Wolf policy rules on **repositories**; the sizes are whatever the family modules put on their lists, minus
the sizes whose repository the policy does not list. This design adds an **explicit list of sizes** per family to the
policy, and makes every judgment — `size_allowed()`, the menu pruning, the bake, the self-test — consult it. The list
is filled with exactly what a Wolf Terminal offers and keeps usable today, so the change is invisible to a person; its
effect is that the *next* build upstream adds under a new constant is offered nowhere until the owner has ruled.

```mermaid
graph TD
    A[Upstream sync adds a build under a new constant] --> B{Bake: is it in<br/>sizes or sizes_left_out?}
    B -- no --> C[Bake stops, names build + family<br/>maintainer rules in the policy]
    B -- yes --> D[Bake proceeds]
    C --> E[Person decides: sizes / sizes_left_out]
    E --> D
    D --> F[Baked Terminal]
    F --> G{size_allowed: known build,<br/>in sizes, repo listed?}
    G -- all --> H[Offered: menus, --model, install tool]
    G -- not in sizes --> I[Refused: the ordinary not-offered line]
```

## Key decision 1 — what "the family's own build catalog" is

The decided rule needs one well-defined set per family: "a size that the family's own module knows as one of its
builds" (runtime) and "its whole table, switched on or off" (bake). Chosen: **the about table upstream keeps its builds
in**, because it has three properties the alternatives lack:

- **It is never filtered by a hook.** The glimmer/nemochonk hooks rewrite `BUILDS`, `ALL_BUILDS` and
  `EXTENDED_BUILDS` at import (`_sizes_offered`); the about tables are untouched, so a judgment that reads them stays
  correct after the hooks have run — reading `ALL_BUILDS` post-hook would miss exactly the made-up builds the rule
  exists to catch, because the hook already removed them.
- **Upstream fills it for every build it adds.** 0.2.41's addition came with `BUILD_ABOUT` entries; a new build "the
  way upstream would do it" lands in the about table, so the rule catches it.
- **It holds offered, staged and (per family) kept-working builds together** — `nemochonk_family.ALL_BUILD_ABOUT`
  (7 keys) holds the menu builds, the CHiPS packs and the switched-off GSQ-RCO builds in one table, which is why
  "switched on or off" describes it.

Per family (verified by loading the modules in a child process):

| Family | Catalog (about table) | Keys | In `"sizes"` | In `"sizes_left_out"` |
| --- | --- | --- | --- | --- |
| `inkling-2-mini` | `inkling_family.BUILD_ABOUT` | 5 | 5 | 0 |
| `nemochonk` | `nemochonk_family.ALL_BUILD_ABOUT` | 7 | 2 | 5 |
| `cascade-3` | `cascade3_family.BUILD_ABOUT` | 1 | 1 | 0 |
| `glimmer` | `glimmer_family.BUILD_ABOUT` | 41 | 21 | 20 |

`glimmer_family.BUILD_ABOUT` has 41 keys = exactly `ALL_BUILDS` (the extended Unsloth builds and the Kujirachan builds
live in the same about table). `nemochonk_family` builds `ALL_BUILD_ABOUT = {**BUILD_ABOUT, **GSQRCO_BUILD_ABOUT}` at
module level.

**Deliberately outside the catalog:** `inkling_family.LEGACY_BUILD_ABOUT` (9 quants "no longer offered; an install
that has it keeps working") and `nemochonk_family.COMMUNITY_SIZES` (16, "your own file (a community build)"). Upstream
itself splits these off into separate legacy/community tables and never offers them, so they cannot leak into a menu;
they keep today's judgment (the repository rule, which passes for both). Putting them in `"sizes_left_out"` would make
`size_allowed()` refuse them — an installed pack of one would stop starting and vanish from menus, a regression the
request forbids ("nothing may appear or disappear for a person"). The existing suite requires this reading:
`test_fork_train_policy.py` L401 requires every name of `glimmer_family.UNSLOTH_BUILDS` (primary + extended) to stay
allowed, and REACHED holds `--family glimmer --model UD-Q5_K_L`.

## Key decision 2 — the runtime rule, resolver first

`size_allowed()` gains one line of logic before today's repository rule (train_policy.py L353-365):

```python
known = size_build_known(entry["id"], size)          # canonical build name, or None
if known is not None and known not in entry["sizes"]:
    return False
repo = size_repository(entry["id"], size)            # today's rule, unchanged
return repo is None or repo.lower().strip("/") in entry["repos"]
```

`size_build_known(family_id, size) -> str | None` is the mirror of `size_repository()` (L329-350), same shape:

- imports the family modules the same way, raises the same kind of `HookError` ("... has to be looked at again before
  a release of this train") when upstream renames what is read;
- for `nemochonk` and `glimmer`, asks upstream's own resolver first (`resolve_build`) so aliases and other spellings
  are resolved exactly as `size_repository` does; a resolver answer is always a catalog name;
- for all four families, falls back to a case-insensitive match against the catalog's keys (the resolvers'
  `ALL_BUILDS` is hook-filtered in a baked tree, so the about tables are the reliable reader); the matched key is the
  canonical name;
- `None` for a name no catalog holds — the person's own file, not judged by the list.

Order of the two checks does not matter for the answer (allowed iff both pass); the list check first keeps the
refusal cheap. `family()` entries gain `"sizes"` (tuple) and `"sizes_left_out"` (dict).

## Key decision 3 — the menus: feed the hooks, prune the tables

No new mechanism is invented; the existing ones are fed:

- The glimmer/nemochonk family hooks (`_hook_glimmer_family`, `_hook_nemochonk_family`) already filter the modules'
  public size lists through `size_allowed()` — under the new rule they now also drop a made-up build. The self-test's
  `_family_lists` check keeps asserting the lists hold no refused size.
- `_prune_tables()` (L846-856) today removes whole left-out *families* from every `*FAMILIES` dict, module mode only
  (program mode keeps the tables whole because `main()` indexes them by family id). It is extended to also take the
  sizes out of a kept family's `"models"` and `"legacy_models"` that `size_allowed()` refuses, in both modes — the
  family ids stay, so the documented program-mode hazard (`HY4_FAMILIES["hy4-flash"]`) is untouched. What is taken out
  is recorded in `_left_out_sizes[fid]`, the same record the family hooks use. This closes the two families without a
  module hook: `INKLING_FAMILIES["models"]` (= `inkling_fit.ORDER`) and `CASCADE3_FAMILIES["models"]`, which setup.py,
  the MCP server, the catalog, the updater and the scan all read.
- `Catalog.resolve` (catalog hook) and setup's `main()` wrapper already judge the resolved pair / the named `--model`
  with `size_allowed()` — nothing to add there.

Surfaces that therefore honour the list: the family modules' public lists, setup's size menus and argparse choices,
`strata launch`'s catalog (including its "Models: ..." refusal list), the MCP server's size lists and the install
tool's `model` enum (both built from the pruned tables), and `file_refused()`/`folder_refused()` (both call
`size_allowed()` on the build a file name resolves to).

## Key decision 4 — the policy file's shape and validation

In `tools/fork/trains/wolf.policy.json`, inside each family entry, beside `"repos"`:

```json
"sizes": ["Ultra", "Compact"],
"sizes_left_out": {
  "CHiPS-Ultra": "a third party's packs of this family; the maker is not on the owner's list",
  "CHiPS-Compact": "a third party's packs of this family; the maker is not on the owner's list",
  "GSQ-2.75": "upstream keeps these unreleased (the release switch is off); this release carries nothing to fetch them with",
  "GSQ-3.0": "...same words...",
  "GSQ-3.25": "...same words..."
}
```

Reasons are a few words, name no model and no maker beyond the key (the person-facing rule), and follow the file's
existing note style. `_check()` (L203-260) validates, per family, with the family's `fid` in every message:

- `"sizes"`: required, a non-empty list of non-empty strings (reuse `_strings(..., need=True)`); a name twice — letter
  case does not count — is a `PolicyError` naming the first double;
- `"sizes_left_out"`: optional, a JSON object with non-empty text keys and non-empty text values; a name in both lists
  is a `PolicyError` naming it.

A tree with no policy file is untouched (`load()` already returns None).

## Key decision 5 — the bake reads the tree's own modules

In `fork_release.py`, a new step right after `load_policy(train)` (before any rewriting; `_Checkout` stages every
write anyway, so a stop leaves the tree as it was):

- `FAMILY_MODULES` / `FAMILY_CATALOGS`: fork constants mapping family id → module file → the names of its catalog
  tables (`{"inkling-2-mini": ("inkling_family", ("BUILD_ABOUT",))}`, `{"nemochonk": ("nemochonk_family",
  ("ALL_BUILD_ABOUT",))}`, `{"cascade-3": ("cascade3_family", ("BUILD_ABOUT",))}`, `{"glimmer": ("glimmer_family",
  ("BUILD_ABOUT",))}`). The *lists* come from the modules; only the mapping is fork code, like `HOOK_SITES`.
- The loader reads `tree/terminal/strata_control/<module>.py` with `importlib.util.spec_from_file_location` under a
  throwaway name, with `tree/terminal` temporarily first on `sys.path` (the tree is guaranteed unbaked at that point —
  the existing `POLICY_FILE` check refuses a twice-baked tree — so the hook lines are not there yet and the modules
  load whole). A unique spec name keeps repeat bakes in one process (the release tests) from reading a stale module.
  `inkling_family`'s sibling import (`from strata_control import inkling_fit`) resolves from the path insert; the
  comparison reads only the about tables, which are literal in the family module.
- The comparison, per family, both directions, in the words of the `terminal/data` ruling check ("the {name} train has
  no ruling on {rel}: read what it is, then add it to package.keep or package.remove in tools/fork/trains/{name}.json"):
  - a `"sizes"` name the catalog does not hold → `SystemExit`: `the {name} train offers {size} of {fid}, which
    upstream's module no longer has: take it out of "sizes" in tools/fork/trains/{name}.policy.json`;
  - a catalog build in neither list → `SystemExit`: `the {name} train has no ruling on the size {build} of {fid}:
    read what it is, then add it to "sizes" or "sizes_left_out" in tools/fork/trains/{name}.policy.json (a build a
    third party made is left out with a reason in a few words)`;
  - a family id with no known module → `SystemExit` naming it and `FAMILY_MODULES` (a new family is a person decision
    anyway).

`load_policy()` needs no change (it checks `train`, titles and shapes; extra keys pass through); neither do `notes`,
`audit` or `carry`.

## Key decision 6 — the self-test compares the same two sides

A new check in `_selftest_checks()` (after the `_families` check): imports the four family modules (in the running
Terminal the hooks run at import and filter the public lists — the about tables stay whole), builds each family's
catalog from the about tables, and compares against the policy's `"sizes"` ∪ `"sizes_left_out"`; either direction
fails with the family and the build named. This is the release gate's copy of the bake's comparison: the Control
package's self-test runs it again inside the packed archive, so a policy that drifted from its modules cannot ship
even if the bake ran on an older tree.

## The GSQ-RCO behaviour change, restated

With the GSQ-RCO builds in `"sizes_left_out"`, `size_allowed(NEMOCHONK, "GSQ-2.75")` turns False (today True — the
repository rule does not know them). Observable only on `--model`/`--check` with the name typed by hand: today the
line walks into upstream's not-released gate (`gsqrco_released()` is False and the bake's data switch keeps it so);
after, the train's not-offered line answers. The GSQRCO show env (`STRATA_NEMOCHONK_GSQRCO_SHOW`) no longer surfaces
them on a Wolf Terminal — consistent with a release that carries no feed entry for them. No existing pin covers these
names.

## Test plan

Harness facts this plan relies on: `PolicyCase` gives each test a private `train_policy` copy reading a policy file in
a temp folder (`use()` swaps it); `BakedCopy` bakes a copy of `terminal/` and runs child processes (hooks change their
module for the whole process, so in-process assertions cannot be reused); `test_fork_wolf_release.py` has `Scratch`
/ `make_tree` / `BakeStops.stops()` (asserts `SystemExit` words and that nothing was written).

1. **Made-up builds (test_fork_train_policy.py, new BakedCopy tests, one per family — nemochonk, glimmer,
   inkling).** Bake the scratch copy; *then* edit the baked copy's family module(s) the way upstream would, under a
   new constant: a made-up build (e.g. `Acme-Ultra`) with a made-up repository named in its own about/credit words.
   NemoChonk: new constant into `BUILDS`/`ALL_BUILDS` + `ALL_BUILD_ABOUT` entry. Glimmer: into `BUILDS`/`ALL_BUILDS` +
   `BUILD_ABOUT`. Inkling: `inkling_fit.BUILDS["Acme-Ultra"]` (a `footprint_gb`, the table builder reads it) +
   `ORDER` + `inkling_family.BUILD_ABOUT` + `BUILD_CREDIT`. The made-up build is **not** wired into the file tables
   `size_repository()` reads, so the case fails before the change: with a wired made-up repository, Muse-Glimmer's
   repository rule would already refuse it and the test would not be testing the new list (NemoChonk's repository
   rule never knows a non-CHiPS build, Inkling's no build at all). Child-process assertions: the made-up name is in
   none of the size lists the MCP server gives (`sizes_of` per family, the install tool's `model` enum), `setup.py
   --model Acme-Ultra` (and `strata launch` by catalog) is refused with the ordinary line, and
   `python -m strata_control.train_policy --selftest --expect wolf` exits 1 naming the build and the family. No
   change to `train_policy.py` in the test.
2. **The same edits through the bake** (test_fork_wolf_release.py, `BakeStops`): edit the tree *before* baking; the
   bake stops naming the build and the family; `stops()` asserts nothing was written. One test per family (three
   subTests or three tests).
3. **A size upstream removed** (test_fork_wolf_release.py, `BakeStops`): take `Compact` out of `OFFICIAL_BUILDS`
   (and the catalog) in the tree; the bake stops saying the train offers a size upstream's module no longer has.
4. **Policy validation** (test_fork_train_policy.py, `PolicyFile`/`Names`): `use()` a doctored `wolf()` per case —
   no `"sizes"`, empty, a doubled name (also case-doubled), a non-string, a name in both lists, a
   non-text reason — each a `PolicyError` whose text holds the family's id.
5. **The pins hold**: run the four test files; no existing assertion changes. The fill lists are additionally pinned
   by a *comparison* test (Names or TrainFile): for each family, the policy's `"sizes"` equals the catalog builds
   `size_allowed()` says yes to today — computed from the modules, never typed.
6. **No policy file** (existing `BakedCopy.test_1`): `without["sizes"] == self.tree["sizes"]` — computed both sides,
   not typed. Stays green.

Run one file at a time: `python -m pytest terminal/tests/terminal/test_fork_train_policy.py -q`, then
`test_fork_wolf_e2e.py`, `test_fork_wolf_release.py`, `test_kujirachan_chips.py` (~7 minutes together). Per the
project rules: no full `tools/check` for a Python/Control change — targeted pytest; `python3 tools/check_no_ggml.py
--sources` before pushing (trivially clean: no engine file touched).

## Learnings for the implementer

- `_sizes_offered` (train_policy.py L1199-1210) is the single filter the family hooks use; `_left_out_sizes` is its
  record. Reuse it for the table pruning so one record serves `--show`, the self-test and the tests.
- In a **baked** tree, `glimmer_family.ALL_BUILDS`/`BUILDS`/`EXTENDED_BUILDS` and `nemochonk_family.BUILDS`/
  `ALL_BUILDS` are already filtered — any new judgment must read tables the hooks do not touch (the about tables) or
  tables `size_repository()` already reads (`CHIPS_BUILDS`, `BUILD_ALIASES`, the file tables). This is why
  `size_repository()` works today and why the catalog is the about table.
- `nemochonk_family.BUILD_ABOUT` is `update()`d in place with `GSQRCO_BUILD_ABOUT` (L150), so both spellings hold 7
  keys; the spec pins `ALL_BUILD_ABOUT` (explicit, not order-dependent).
- `_prune_tables` runs module-mode only today, at `_hook_setup` L1751-1754 and `_hook_mcp` L1883/L1902. The
  size-level extension runs in both modes; the family-id pruning keeps its mode restriction (the program-mode
  KeyError hazard is about family ids, not sizes).
- The e2e's `len(sizes) == 18` counts the dedup union of the four families' *menu* lists (fresh install): 20 catalog
  menu names minus the 2 names Inkling shares with Muse-Glimmer (`UD-Q4_K_XL`, `GSQ-RCO-IQ3_S`). It pins menus, not
  the policy lists — the 29-name `"sizes"` does not disturb it.
- `test_kujirachan_chips.py` pins the data switches (`gsqrco_released` False, the CHiPS repos routed) — untouched by
  this change; run it to prove it.
- The bake's stop messages follow `terminal/data` ruling wording; the release tests' `BakeStops.stops(tree, *words)`
  asserts the words and that the snapshot is unchanged — write the messages so their stable parts are assertable.
