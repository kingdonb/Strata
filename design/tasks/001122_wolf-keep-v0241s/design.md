# Design: Wolf keeps v0.2.41's Kujirachan CHiPS-Abliterated packs out (Part A)

Reviewed design (2026-12-23): **filter at the source, not at each reader.** An end-of-file hook for `terminal/strata_control/glimmer_family.py` and for `terminal/strata_control/nemochonk_family.py` (HOOK_SITES already has the "eof" kind) rebinds the module's public size lists under a policy. This replaces the old D1 catalog wrap and the D3.2 fail wrapper. The old D3.1 exact-text reword pins and the scan filter stay.

## The change of design (replaces the old D1 / most of D2 and D3)

Under a policy, rebind the public size lists to the sizes `size_allowed()` passes:
- `nemochonk_family.BUILDS`
- `glimmer_family.BUILDS`, and for Glimmer also `ALL_BUILDS` and `EXTENDED_BUILDS`

Everything that leaks today reads those names: setup's size menu (setup.py ~16659), the two "choose: ..." hints (~16653, ~17099), setup's argparse choices and --help, `Catalog.resolve` (catalog.py ~759-771), `model_scan.build_sets` (~263-268), `launch/settings.py` ~605, `runner.py` ~1962. One change closes them together, in module mode and in program mode.

Three cautions (from the reviewer):
1. **`size_repository()` must keep judging with upstream's originals.** It calls `nemochonk_family.resolve_build` / `is_chips_build` and `glimmer_family.build_repo`. Rebind only the public lists; leave `CHIPS_BUILDS`, `KUJIRACHAN_*` and the file-name tables alone. Prove with a test that `size_allowed("nemochonk", "kujirachan-ultra")` and `size_allowed("glimmer", "CHiPS-NVFP4")` are still False after the hook ran.
2. **Do not assume a reader uses the list.** `glimmer_family.resolve_build` may answer from a table of aliases and not from `ALL_BUILDS`; `Catalog.resolve` returns whatever it gives. Tests pin the outcome at each surface. Only if one is still red after the source filter, add the old D1 `Catalog.resolve` wrap for that surface, and say in the PR why it was needed.
3. **With the lists filtered at import, `_prune_tables()` may find nothing left to prune**, so `pruned_sizes()` and the BakedCopy pins from cbc815d31 move. Update them exactly (say what each side is now), do not loosen. If `pruned_sizes()` becomes dead, remove it with its tests in the same PR and say so.

## A4 — the train's words

- **`glimmer_family.BY` (~21) and `GLIMMER_FAMILIES['glimmer']['about']` (setup.py ~16282)**: exact old-to-new pins as in the old D3.1, applied under a policy, failing closed (`HookError`) when upstream's text is no longer the pinned one. setup prints both on every Glimmer install (~16626) and the MCP model table gives `about` to an assistant (strata_mcp.py ~702 and the model_table rows). Take the "up to 119 GB UMA" range out unless the offered builds' pinned byte sizes support it.
- **`nemochonk_family.CHIPS_GGUF_UNSUPPORTED_WORDS` (~994-999)**: `gguf_unsupported_words()` returns it for a file name holding chips/abliterated/kujirachan (callers setup.py ~17092, adopt.py ~320, models.py ~1332). Under a policy it returns `GGUF_UNSUPPORTED_WORDS` always (a function rebind, not a prose parse).
- **setup.py ~17092's fixed hint** "install Compact, Ultra, CHiPS-Compact, or CHiPS-Ultra (.strata) instead": an exact-text pin that fails closed, or a `replace` row in `tools/fork/trains/wolf.json` if that is the pattern the bake already uses for prose. Do NOT write a wrapper that parses lists of names out of prose.
- **"Kujirachan"** onto `wolf.policy.json` `not_named` and onto `LEFT_OUT_NAMES` in test_fork_wolf_e2e.py (~73). "CHiPS" stays off (a refusal echoes the name the person typed). With the word on the list, the e2e check `left_out_names_in(json.dumps(table)) == []` should go red on main by itself: show that run.

## A3 — the scan sets

`model_scan.build_sets` reads `mod.BUILDS` / `mod.ALL_BUILDS` (~263-268), so the source filter closes it. The baked child's scan test (e) pins: every (family, model) pair of `build_sets()` passes `size_allowed`, and no pin's source holds "Kujirachan". What happens to a pack FILE found on the disk is Part B.

## A5 — the audit's tests (fields from reading only — try them, adapt if they do not exist)

- **(a) Menu, PROGRAM child** beside the `install_` loop (~1846 at cbc815d31): `ns["ask"]` = a function that records (question, choices) and raises `SystemExit("asked")`; call `ns["install_glimmer"]` with family="glimmer", model=None, yes=False, gguf_dir=None. Assert nothing said holds "chips" or "kujirachan" (lower case) and the choices are exactly one number per offered size (GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS + META_BUILDS). The same call with model="SQ-15", yes=True must name no CHiPS size in its "choose:" hint.
- **(c) Resolve, baked child**: the pairs of A2, each carrying "error".
- **(e) Scan, baked child**: `out["scan_sizes"] = sorted({(s["family"], s["model"]) for s in model_scan.build_sets()})`; every pair passes `size_allowed` and no pin's source holds "Kujirachan".
- **(h) e2e**, beside the `--plan --model Q4_K_M` case (~857): `strata.py launch --plan --family nemochonk --model CHiPS-Ultra` and the same for (glimmer, chips-nvfp4): return code 2, no "Plan for", `left_out_names_in(output) == []`.
- **(j) Program mode**: `setup.py --setup --yes --help` on the baked copy names no CHiPS size among the --model choices (if the source filter closes it; if not, say so under Limits — WOLF.md already lists --help as a known gap).
- Strip `STRATA_GLIMMER_` variables in the test child's environment, as it already does for `STRATA_INKLING_` and `STRATA_NEMOCHONK_` (audit W9).

## A6 — docs

- `docs/FORK.md`, the v0.2.41 entry: say what Part A closed; keep one sentence on what is still open (Part B, Helix `spt_01majmv91qdmxjvhm4j31ec8vw`); keep "No Wolf tag may be cut from this base until ..." pointing at Part B.
- `docs/WOLF.md`: in plain words, a Wolf Terminal does not know the third-party packs, so it neither lists nor offers them. Nothing yet about a pack file on the disk.

## Discipline

- Reproduce every audit finding before fixing; say in the PR which reproduced and which did not.
- The two new hook sites move `APPLIED_IN_BAKED`, `HOOKED` and the table-driven hook-place lists: update exactly, do not loosen.
- No-policy behaviour unchanged; `size_repository` keeps upstream's originals; the no-policy fingerprint comparisons still agree.
- Do not regenerate `terminal/data/settings-register.json` in the sandbox.
- Commands under `timeout`; scratch under `.scratch/`; `python3 -m py_compile` after every edit; targeted pytest of the three fork test files, not the whole suite.

## Notes for implementers (learnings from the discovery pass)

### The second verifier's six points (2026-12-24) and what was decided

1. **The source filter was not enough for Muse-Glimmer by itself.** `BUILD_ALIASES` gains the third-party alias spellings (`GSQ-RCO-CHIPS-ABLITERATED-<iq>`, `CHIPS-ABLITERATED-<q>`, glimmer_family.py ~231-235) and `resolve_build` returns the alias result without an ALL_BUILDS check, so `Catalog.resolve` returned any truthy result. Reproduced (`strata launch --plan` printed a Plan for `CHIPS-ABLITERATED-NVFP4`). **Decision: the reviewer's option 2 — judge where the name is resolved.** A third hook site (`catalog`) wraps `Catalog.resolve` and raises the ordinary line for a pair `size_allowed` refuses; `BUILD_ALIASES` stays whole so `size_repository()` keeps judging through it (filtering it would have turned `size_allowed("glimmer", "CHiPS-NVFP4")` True and broken the cbc815d31 pins), and `MODEL_FILES`/`build_of_file`/`local_model_in` stay upstream's for Part B's file recognition.
2. The menu heading is pinned with the choices in test (a) — with the list filtered the heading is true again.
3. The `glimmer_fetch` "already downloaded" route (~16569) is named as open in docs/FORK.md; Part A not widened.
4. "Abliterated" went onto not_named beside "Kujirachan" — nothing tripped (the about/BY pins match first, the echoed typed names are not left-out-checked where it would matter). The case-insensitive substring risk of a bare "CHiPS" stays avoided.
5. The self-test's family-list check now also judges `resolve_build` of every third-party name and alias (data-driven from BUILD_ALIASES for glimmer, literal for nemochonk's hardcoded two). `--show` names the left-out sizes on one line — the family hooks record what the lists lose (`left_out_sizes()`), and show() imports the family modules itself so a bare `--show` process reports them.
6. The `--family nemochonk --model SQ-15` path is pinned end to end: the "choose:" hint lists only Ultra, Compact.

### The first pass (discovery learnings)

- The launch catalog reads setup.py's tables through the MCP module's `Strata` object, so a mutation at the source covers `strata launch`, the MCP server and the app at once.
- `Catalog.resolve` leaks only when `--family` names the family; without a family, `CHiPS-Ultra` already falls through to the pruned models list ("There is no model called ...").
- A new `HOOK_SITES` entry is table-driven everywhere except `APPLIED_IN_BAKED` and `HOOKED` in `test_fork_train_policy.py`.
- In program mode setup's tables are NOT pruned at all (train_policy.py ~1408-1411) — that is why the menu and argparse still hold the third-party sizes: the filter must be at the family modules, which are imported by both modes.
- The refusal sentence echoing the refused size's name is the established shape (e.g. `q2_0`); `not_named` holds model/maker names, never size ids.
- All audit findings are from reading only; treat every "this surface reads X" claim as a hypothesis until the reproduction runs.
