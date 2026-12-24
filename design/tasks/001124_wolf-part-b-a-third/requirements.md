# Requirements: Wolf Part B - Keep Out a Third-Party Pack Already on the Machine

## Summary

Part A (PR #212, merged; main `ea699755b`) stops a Wolf Terminal from *offering* upstream v0.2.41's Kujirachan
CHiPS-Abliterated packs: it filters the family modules' public size lists, judges a named `--model` size in setup,
launch (`Catalog.resolve`), and the MCP install tool, and the network rule already refuses the download.

Part B closes the roads where the pack **reached the machine some other way** — a file on the disk, a run config,
the packaged data files, the Hugging Face cache — so no Wolf Terminal sets up, lists as startable, or starts one.

**The rule (reviewer's reading of the owner's rule, the stricter of the two readings):** a Wolf Terminal does not
set up, list as startable, or start a pack that it can recognise as coming from a repository the policy does not
list. It leaves the file alone, says the train's sentence, and stops. An unknown community file that Strata does
not recognise behaves as it does today. `docs/WOLF.md` says both halves in plain words and says that renaming a
file defeats the recognition ("a filter, not a lock").

## Acceptance criteria

Every criterion is shown by a test that fails on main (after Part A) and passes after the change.

### B1 — a pack file on the disk is judged, not adopted (audit W2)

- **(a) NemoChonk setup:** `install_nemochonk` (setup.py ≈17121) lets the file on the disk decide the build before
  the named size does (`local = nemochonk_family.local_model_in(p, build=a.model)` then
  `model = build_of_file(local) or ...`). A folder holding `nemochonk_family.CHIPS_MODEL_FILES["CHiPS-Ultra"]`
  with an allowed size named must stop with exit 2 and "is not part of the Wolf release".
- **(b) Glimmer setup:** `install_glimmer` (setup.py 16681) resolves the local file the same way
  (`glimmer_family.local_model_in` ≈486-501 falls back to any single `.gguf` in the folder when the named build's
  file is absent). A temp folder with an empty file named
  `glimmer_family.KUJIRACHAN_GSQ_FILENAMES["GSQ-RCO-CHiPS-IQ3_S"]` plus
  `ns["install_glimmer"]` with `model="GSQ-RCO-IQ3_S"`, `yes=True`, `gguf_dir=<folder>` must give exit 2 and
  "is not part of the Wolf release".
- **(c) `--model-path`:** `terminal/strata_cli/launch/adopt.py` `plan()` (nemochonk branch 308-349, glimmer
  350-379) builds a run config for a found file with no policy hook today. `strata launch --model-path
  <CHiPS file> --family nemochonk` (and the glimmer twin) must be refused with the train's sentence, before a run
  config is written.
- **(d) MCP install:** the `install_plan` wrapper (train_policy.py 1819-1832) judges `family` and `model` only;
  the tool also takes `gguf_dir` and `gguf_files` (strata_mcp.py ≈3992). A `gguf_dir`/`gguf_files` entry whose
  files map to a not-allowed build must raise `tool_error(not_offered(...))`.
- **(e) Scan:** a found pack is not listed as startable with a source. After Part A the registry sets no longer
  hold the third-party builds; check what a found file becomes now (registry rows vs `_unpinned_models`'s
  `"custom": true, "can_start": true` row). The scan marks such a file not startable, with no source and the
  train's own note (`sentences()["ROW"]`, the shape `_generic_sets` already gives a left-out family's files).
- **(f) the fetch shortcut:** `glimmer_fetch` (setup.py 16628-16643) hands back a file that is already in the
  models folder ("already downloaded") without any network call, so the network rule never speaks. Judge it like
  the others, with its own test (see design.md for where the judgement lands).
- **One test** that an allowed pack in the same folder still sets up.
- **One test** that a file Strata does not recognise behaves as before.
- FIRST write the tests and see what is still red: Part A's filtered lists may already have closed parts of
  (a), (b) and (e) (for example the multi-file folder case); the single-file fallback (`ggufs[0]`,
  `is_file()`-based `local_model_in`) still adopts the third-party file today.

### B2 — a run config of a third-party pack is refused (audit W3)

- `config_refusal` (train_policy.py ≈440-475) reads arch, exe, family, split_fallback, scripted_refusal and
  vision — never the model file in `args`. A CHiPS run config (`arch: nemochonk`,
  `exe: component:strata-nemochonk`, `family: nemochonk`) passes every field and would be started.
- Add reason **"train-size"** to `WHY` (wording that names no left-out model, e.g. "its model file is not one of
  this release's"): when the config's family is `nemochonk` or `glimmer`, take the model path from `args`
  (`--model` value; the glimmer row's path where its plan puts it), map it with the family's **original** file
  name tables (kept whole by Part A), and refuse when `size_allowed(family, build)` is False. The files stay
  untouched, as for a left-out family's config.
- Test (audit d): `RunConfigs.REFUSED` gains
  `("train-size", {"arch": "nemochonk", "exe": "component:strata-nemochonk", "family": NEMOCHONK, "model_name":
  "nemochonk-chips-ultra", "args": ["--model", "/m/NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata"]})`
  and a Glimmer row built from `KUJIRACHAN_UNSLOTH_FILENAMES`; the four tests that loop over `REFUSED` then cover
  `config_refusal`, the wording, and the server line.

### B3 — the Hugging Face cache is judged (audit W5)

- `download()` (setup.py 4099-4117) copies a pinned file of **any** repository out of the local HF Hub cache ahead
  of any request ("reused from Hugging Face cache"), so the network rule never judges it. The twin is
  `transfer.py` 423-435. New in upstream v0.2.39 (commit `954dd8b52`); `train_policy` has no hook on `download`,
  `transfer` or `discovery` today.
- Fix: an end-of-file hook on `terminal/strata_control/discovery.py` that wraps `find_in_hf_cache` to return
  `None` when `url_reason(url)` refuses the address. Both callers reach the function through the module
  (`from strata_control import discovery as _disc`), so one wrap covers both.
- Add `discovery` to the hook-site pins (`HOOK_SITES`, `HOOK_NEEDS`, `_HOOKS`) exactly, not loosened, and to the
  self-test's list of hooked files.
- Test (audit f): a `PolicyCase` with a temp `HF_HUB_CACHE` holding `models--Kujirachan--X/snapshots/<40
  hex>/f.bin`: the hooked `find_in_hf_cache` returns `None` for that repository and the path for a repository the
  policy lists.
- This is a hole in the network rule for **every** repository the policy does not list, not only Kujirachan's;
  say that in the PR.

### B4 — the baked package stops carrying the third-party pack (audit W6)

- Today a baked Wolf package ships `chips_released: true` with the Kujirachan address
  (`tools/fork/trains/wolf.json` gives `nemochonk-sources.json` only `{"keep_hosts": ["huggingface.co"]}`), and
  ships `glimmer-sources.json` whole (it is in `package.keep`; it holds `kujirachan_gsq_repo`,
  `kujirachan_unsloth_repo` and a note naming Kujirachan, and has no `sources` list, so `_switch_sources`
  stops on it).
- A rule may carry both keys; write `{"keep_hosts": ["huggingface.co"], "set": {"chips_released": false,
  "chips_sources": []}}` (plus the note rewording) for NemoChonk, and give `glimmer-sources.json` a small rule
  that blanks the `kujirachan_*` keys.
- CAUTION: `glimmer_family` falls back to its built-in constants when those keys are empty (≈602-623), and the
  size rule reads the repository name through `glimmer_family.build_repo()` — prove with a test on the baked copy
  that `size_allowed("glimmer", "CHiPS-NVFP4")` is still False after the keys are blanked.
- Test (audit i): on the baked package, `nemochonk-sources.json` has `chips_released: false` and
  `chips_sources: []`, and no file under the package's data folder holds "kujirachan" in lower case (or the test
  names the one place that is left and why).
- Also from the audit (W10): the package removes `dsv41-sources.json` and `dsv41_family.sources_doc()` then
  answers `"released": True` (verified: the fallback dict at dsv41_family.py 341-354). Do **not** change it; one
  sentence in `docs/WOLF.md`'s known gaps.

### Docs

- `docs/WOLF.md`: what a Wolf Terminal does with a third-party pack file on the disk, a run config of one, and the
  Hugging Face cache, in plain words; both halves of the rule; renaming defeats the recognition ("a filter, not a
  lock"); the dsv41 known-gap sentence.
- `docs/FORK.md`, the v0.2.41 entry: remove the "Not done yet"-style sentence and the "No Wolf tag may be cut from
  this base until ..." sentence only when every B item is closed or named as a known gap with the owner's rule
  beside it.

## Verification contract

- The Fork check passes; run its steps locally first. Per the fork's sandbox policy: the cleanroom check, the
  touched test files, and the Cascade-3 CPU CMake+CTest; skip the full `tools/check` Python suite unless asked.
- `python3 tools/check_no_ggml.py --sources` reports 0 problems.
- The hook-site pins are updated exactly (the bake's site check and the self-test both fail on a loosened pin).
- A tree with no policy behaves as before: the new hook lines return at once; upstream's
  `test_kujirachan_chips.py` passes untouched.
- PR title starts with `[Other]`; body uses `.github/pull_request_template.md`'s headings in order, with the exact
  command, machine and count per check and a plain "Not run" list. Compiling and running stay on separate lines.
- Do not regenerate `terminal/data/settings-register.json` in the sandbox.

## Not in scope

- Making the size rule fail closed for a future third-party sub-build (its own backlog ticket).
- The app under `app/host` (not in the Wolf package). The default mbp.rtx train. Engine code. A Wolf tag.

## Open Questions

1. **Road (f)'s distinct test.** In the current tree a menu-picked (allowed) size always fetches its own file
   name, so `glimmer_fetch`'s "already downloaded" shortcut only completes a third-party install when the build
   was adopted from the folder first — the same flow as B1(b) exercised through the fetch step. The spec tests it
   that way (a separate test that walks `install_glimmer` far enough to reach `glimmer_fetch` with the file in the
   models folder). If the verifier's traced scenario was something else, the test should follow it instead.
2. **The sources-file notes.** The design rewords both `*-sources.json` notes in the bake (via the rule's `set`)
   so the strict "no file under the package's data folder holds kujirachan" test passes; the alternative is to
   leave upstream's notes as-is and name them as the one place left in the test. The ticket allows either; the
   spec picks rewording because it keeps the test strict.
