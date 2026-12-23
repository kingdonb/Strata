# Implementation Tasks: Wolf keeps v0.2.41's Kujirachan CHiPS-Abliterated packs out (Part A)

- [ ] Branch setup: `feature/001122-wolf-keeps-v0241s` off main `6286538a8`, merged with origin/main `12921ec5f`
- [ ] Reproduce every audit finding before fixing (W1 menu, the resolve leak, the scan sets, the words W4, W9 env) and record which reproduced under `.scratch/`
- [ ] Write the new tests first and show each failing on main (save runs under `.scratch/`)
- [ ] A-source: eof hooks on `glimmer_family.py` and `nemochonk_family.py` (HOOK_SITES + HOOK_NEEDS + `_hook_glimmer_family`/`_hook_nemochonk_family`) rebind `BUILDS` (+ Glimmer's `ALL_BUILDS`, `EXTENDED_BUILDS`) to the sizes `size_allowed()` passes; `CHIPS_BUILDS`, `KUJIRACHAN_*`, file-name tables and `resolve_build`/`is_chips_build`/`build_repo` stay upstream's
- [ ] Update the hook-site pins exactly (`APPLIED_IN_BAKED`, `HOOKED`, table-driven lists); re-check `pruned_sizes()` and the cbc815d31 BakedCopy pins; if `pruned_sizes()` is dead, remove it with its tests in the same PR
- [ ] A1: menu test in the PROGRAM child (`ns["ask"]` records choices; install_glimmer offers exactly GSQ_BUILDS + UNSLOTH_PRIMARY_BUILDS + META_BUILDS, says no "chips"/"kujirachan"); the model="SQ-15", yes=True call names no CHiPS size in its "choose:" hint
- [ ] A2: resolve refusals — baked child pairs (c) each carrying "error"; pick the refusal wording, pin it
- [ ] A3: scan test (e) — every (family, model) of build_sets() passes size_allowed; no pin's source holds "Kujirachan"
- [ ] A4: the train's words — exact-text pins for glimmer_family.BY + GLIMMER_FAMILIES['glimmer']['about'] (fail closed, "119 GB UMA" out unless the offered sizes support it); `gguf_unsupported_words()` returns GGUF_UNSUPPORTED_WORDS under a policy; setup.py ~17092 fixed hint via exact-text pin (or bake replace row); "Kujirachan" onto not_named and LEFT_OUT_NAMES (show the e2e table check going red on main)
- [ ] A5: e2e launch tests (h) for (nemochonk, CHiPS-Ultra) and (glimmer, chips-nvfp4): exit 2, no "Plan for", no left-out name in the output; program-mode --help test (j); strip STRATA_GLIMMER_ in the test child's env (W9)
- [ ] A6: docs — FORK.md v0.2.41 entry (what Part A closed, one sentence pointing at Part B), WOLF.md plain words (no pack-file claims yet)
- [ ] Validation: targeted pytest of the three fork test files + self-test gate; upstream's test_kujirachan_chips.py untouched; `python3 tools/check_no_ggml.py --sources` = 0; no-policy fingerprint comparisons still agree; Fork check steps locally; no settings-register regen in the sandbox
- [ ] `python3 -m py_compile` on changed .py files after each edit; `git status` for stray files; scratch cleaned
- [ ] PR: title `[Other] ...`; body uses the template headings in order, each check with command + machine + count, a plain "Not run" list, and which audit findings reproduced
