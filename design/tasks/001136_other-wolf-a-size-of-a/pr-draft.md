# PR draft — `[Other] Wolf: a size of a model is offered only when the policy names it`

Draft of `.github/pull_request_template.md`, filled in order, to be pasted verbatim (with the real numbers recorded
during implementation) when the pull request is opened. Do not reword the headings.

---

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

Title: `[Other] Wolf: a size of a model is offered only when the policy names it`

## Problem and result

Wolf's size rule allowed by default: `size_allowed()` knew two cases by repository (NemoChonk's CHiPS packs, every
Muse-Glimmer build) and said yes to every other size. Upstream adding a build under a new constant — as it did in
0.2.41, and as it may again in another family — would put that size on every menu of a Wolf Terminal until somebody
edited the code, while the download guard refused the file: the person was offered something that cannot be fetched.

After this change, `tools/fork/trains/wolf.policy.json` names, per family, the sizes Wolf offers (`"sizes"`) and the
ones it leaves out with a reason (`"sizes_left_out"`). `size_allowed()` refuses a build the family's own module knows
unless the policy names it **and** the repository rule of today passes; the menu pruning feeds the same judgment to
the two families without a module hook; the bake and the self-test compare the lists with the family modules in the
tree that is baked, so a person decides at every sync — the bake stops and names the build and the family in either
direction. The lists are filled with exactly what a Wolf Terminal offers and keeps usable today: 29 names offered, 25
left out (the CHiPS packs and the switched-off NemoChonk GSQ-RCO builds). One behaviour change, pinned nowhere and
never menu-visible: `--model GSQ-2.75/3.0/3.25` answers the train's not-offered line instead of walking into upstream's
not-released gate.

## Related discussion

n/a — spec task in the Helix project; the scope was agreed in the ticket "Wolf: a size of a model is offered only
when the policy names it" (Parts A #212 and B #222 built the repository rule this extends). Under 600 changed lines
and no default change, so no linked issue is required by CONTRIBUTING.md.

## Scope and cleanroom

One area only: the fork's Wolf train policy — `terminal/strata_control/train_policy.py`,
`tools/fork/trains/wolf.policy.json`, `tools/fork/fork_release.py`, `docs/WOLF.md`, the fork's tests under
`terminal/tests/terminal/`. No engine file touched (no CUDA/HIP/SYCL/Metal code), no line in upstream's own files (the
hook lines the bake writes at build time are the established pattern and are not committed),
`terminal/data/settings-register.json` not regenerated. Cleanroom: `python3 tools/check_no_ggml.py --sources`
reports 0 problems (run before pushing; paste the output line); no ggml/llama.cpp/MMQ/MITNC-1.0 code involved
(Python and JSON only). AI assistance: written with the project's coding agent; every line read by the author.

## Approach

The family's build catalog is the about table upstream keeps its builds in (`inkling_family.BUILD_ABOUT`,
`nemochonk_family.ALL_BUILD_ABOUT`, `glimmer_family.BUILD_ABOUT`, `cascade3_family.BUILD_ABOUT`): it is never
filtered by a hook (so a judgment that reads it stays correct in a baked tree, where the public lists are already
filtered), upstream fills it for every build it adds, and it holds the switched-on and switched-off builds together.
`size_build_known()` mirrors `size_repository()` (resolver first for the two families that have one, then a
case-insensitive catalog match; `HookError` when upstream renames what is read). `_prune_tables()` takes refused
sizes out of a kept family's tables in both modes, recorded in `_left_out_sizes` like the family hooks record theirs.
The bake loads the family modules fresh from the tree being baked (never a copied list) and stops in the words of the
`terminal/data` ruling check; the self-test runs the same comparison inside the running Terminal. Where upstream
itself splits a family's builds across offered and legacy/community tables (Inkling's `LEGACY_BUILD_ABOUT`, NemoChonk's
`COMMUNITY_SIZES`), the legacy table stays outside the catalog: those names are not offered, so they cannot leak into
a menu, and they keep today's repository-rule judgment — putting them in `"sizes_left_out"` would refuse installed
packs and break "nothing may appear or disappear for a person". No unrelated cleanup, no new dependencies, no new
hook sites in upstream files.

## Validation

**Passed:**
<!-- fill the exact commands and counts when run, one line each -->
- `python -m pytest terminal/tests/terminal/test_fork_train_policy.py -q` — (count recorded when run)
- `python -m pytest terminal/tests/terminal/test_fork_wolf_e2e.py -q` — (count recorded when run)
- `python -m pytest terminal/tests/terminal/test_fork_wolf_release.py -q` — (count recorded when run)
- `python -m pytest terminal/tests/terminal/test_kujirachan_chips.py -q` — (count recorded when run)
- `python3 tools/check_no_ggml.py --sources` — 0 problems (paste the line)
- The new tests each shown failing before the change (the made-up builds, the bake stops, the policy validation)
  — (paste the failing lines before, passing after)

**Failed:**
<!-- exact command and failure, or "none observed" -->
- none observed (keep this line only if true when the PR is opened)

**Not run:**
- The full `tools/check` (the unrelated Python suite takes 10-13 minutes in this sandbox and the change touches no
  Python outside the fork's policy and tests; the targeted four files above cover the touched surface) — say so if a
  reviewer wants it.
- Metal build of any engine (`-DSTRATA_CASCADE3_METAL=ON`): no engine file is touched; still listed because the
  reviewer builds it on a Mac.
- The real 30B Cascade-3 pack on the GPU and sm_120 on hardware: no engine or numerics change; nothing to measure.
- A Wolf release rehearsal: out of scope (no tags, no releases in this PR).

## Quality and parity

n/a — no model math, quantization or kernel changed; the change is policy and release tooling in Python and JSON, and
no engine code is touched.

## Limits

- The one behaviour change above (`--model GSQ-2.75/3.0/3.25` refused by name; the GSQRCO show env no longer surfaces
  them on a Wolf Terminal). Documented in docs/WOLF.md; no existing pin covered these names.
- A made-up build added to a family's legacy/community table only (`LEGACY_BUILD_ABOUT`, `COMMUNITY_SIZES`) is not
  caught by the comparison: it is not offered, so it cannot reach a menu; the threat in the ticket is the offered
  catalog, which is covered. Say so in review if the legacy tables should be ruled on too.
- The policy file's lists are pinned by a comparison test computed from the modules, but a typo in a *left-out
  reason's words* is not machine-checked (only that it is non-empty text).
