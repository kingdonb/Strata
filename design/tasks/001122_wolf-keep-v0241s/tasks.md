# Implementation Tasks: Wolf keeps v0.2.41's Kujirachan CHiPS-Abliterated packs out (Part A)

- [x] Branch setup: `feature/001122-wolf-keeps-v0241s` off main `6286538a8`, merged with origin/main `12921ec5f`
- [x] Reproduce every audit finding before fixing (all reproduced: W1 menu 23 sizes via `setup.py --setup --family glimmer`; A2 all 5 spellings print a Plan rc 0; A3 scan sets 18 CHiPS + 3 Kujirachan pins; A4 BY/CHIPS_GGUF_UNSUPPORTED_WORDS name the third party; W9 STRATA_GLIMMER_ env not stripped) — `.scratch/repro/findings.json` (before) / `.scratch/repro.py` rerun after
- [x] Write the new tests first and show each failing on main (12 failed: `.scratch/fail-on-main.txt`); all pass after (261 passed: `.scratch/pass-after.txt`)
- [x] A-source: eof hooks on `glimmer_family.py` and `nemochonk_family.py` (HOOK_SITES + HOOK_NEEDS + `_hook_glimmer_family`/`_hook_nemochonk_family`) rebind `BUILDS` (+ Glimmer's `ALL_BUILDS`, `EXTENDED_BUILDS`) to the sizes `size_allowed()` passes; `CHIPS_BUILDS`, `KUJIRACHAN_*`, file-name tables and `resolve_build`/`is_chips_build`/`build_repo` stay upstream's
- [x] Update the hook-site pins exactly (`APPLIED_IN_BAKED` 9 entries, `HOOKED` 17, site count 15→17, self-test gate 1+17+23+1); `pruned_sizes()` was dead (always {}) — removed with `_pruned_sizes`, the per-size loop in `_prune_tables` and its tests, as the ticket allows
- [x] A1: menu test in the PROGRAM child — 12 offered sizes, no "chips"/"kujirachan" in what is said, the by-line is the train's, no "119 GB UMA"; the SQ-15 call's "choose:" hint holds only the train's sizes
- [x] A2: resolve refusals — all 8 spellings carry "error" with the ordinary "There is no model called ..." line; the e2e pins exit 2, no "Plan for", no left-out name
- [x] A3: scan test (e) — every (family, model) passes size_allowed; no pin source holds "Kujirachan" or "CHiPS"
- [x] A4: the words — exact-text pins for BY + about (fail closed, "119 GB UMA" dropped); `gguf_unsupported_words()` returns GGUF_UNSUPPORTED_WORDS under a policy (baked-child pin); setup.py ~17092 hint via a wolf.json package.replace row ("install Compact or Ultra (.strata) instead"); "Kujirachan" onto not_named and LEFT_OUT_NAMES — the e2e MCP-table check went red on main by itself
- [x] A5: e2e launch tests (h) for (nemochonk, CHiPS-Ultra) and (glimmer, chips-nvfp4); program-mode --help test (j); STRATA_GLIMMER_ stripped in the test child's env (W9)
- [x] A6: docs — FORK.md v0.2.41 entry (what Part A closed, Part B pointed at), WOLF.md (a table row for the packs + a plain-words bullet; no pack-file claims)
- [x] Self-test check added: the family modules' lists hold only offered sizes; BY and the about hold no left-out name
- [~] Validation: the three fork test files (policy 101, release 129, e2e 31) + upstream's test_kujirachan_chips.py 6/6 + check_no_ggml 0 problems + py_compile; the Cascade-3 CPU build step of the Fork check is next
- [ ] `python3 -m py_compile` on changed .py files after each edit; `git status` for stray files; scratch cleaned
- [ ] PR: title `[Other] ...`; body uses the template headings in order, each check with command + machine + count, a plain "Not run" list, and which audit findings reproduced
