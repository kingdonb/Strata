# Implementation Tasks: Sync Fork With Upstream v0.2.40

- [x] Fetch the upstream tag from GitHub (the sandbox `origin` mirror has no upstream tags): `git fetch https://github.com/Niko1221/Strata.git tag v0.2.40 --no-tags`; verify `v0.2.40` = `c4420c0d60`, `git rev-list --count main..v0.2.40` = 87, merge-base = `91eb3c22e` (done during planning; tag still present locally)
- [x] Branch `feature/001115-sync-fork-with-upstream` from current `main` (main moves — note the commit you branched from, rebase onto `main` before the PR) — branch was already at origin/main tip `ee831d34d` (PR #175, cascade-3 smaller-routed, landed)
- [x] `git merge v0.2.40` with message `Merge tag 'v0.2.40' into feature/001115-sync-fork-with-upstream`; expect exactly the 16 conflicts from design.md (none under `engine/src/cascade3`) — 16 confirmed; hunks: setup.py 10, settings-register.json 113 (regen, not hand-merged), all others 1-2
- [~] Resolve the 16 conflicts per the design.md table (upstream's side + re-apply the fork's delta; inspect the fork side with `git diff 91eb3c22e HEAD -- <file>` before staging)
- [ ] Resolve `engine/metal/src/mtl_rt.mm` carefully (take upstream's 635-line Metal work, re-apply the fork's Qwen3.6 dispatch-tally/serial-graphs additions, merge the `pipeline()` reflection hunks) — not compilable in this sandbox, flag in the PR
- [ ] Resolve `terminal/data/settings-register.json` by regen (take upstream's side, then `python tools/settings_register.py` on the merged tree), never by hand
- [ ] Resolve `terminal/setup.py` (upstream dsv41 integration + re-apply fork's `private_config` calls, `cascade3_family` import, `CASCADE3_FAMILIES` table, `special_fams`/`skip`, `--kv-dtype` plumbing) and `shape_engine.py` (union + renumber the ordinal comments)
- [ ] Verify no fork addition was lost: `git diff v0.2.40 HEAD` shows only fork additions; grep-verify the fork-only markers survived (`CASCADE3_FAMILIES`, `private_config`, `strata-cascade3`, `STRATA_Q36M_DISPATCH_LOG`, `CASCADE3_SHAPE`); byte-compile every changed `.py`
- [ ] Wolf verify-only: `deepseek41` still only in `excluded` (policy + `LEFT_OUT` test), `families`/`recommend` unchanged, `NEMOCHONK_GSQRCO_RELEASED` stays `false`, no GSQ-RCO repo entry; run the three Wolf test files; rule on `terminal/data/dsv41-sources.json` if the bake stops on it
- [ ] Cross-engine read (FORK.md): scan the 42 engine commits for Cascade-3-applicable fixes the 2026-12-23 session log missed; record candidates in the session log + PR as follow-up tickets (implement nothing)
- [ ] Docs: `docs/FORK.md` sync row (v0.2.39/v0.2.40) + pushed-tags list line; regen bench-results index; session log entry
- [ ] Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems (dsv41 files included)
- [ ] Cascade-3: standalone CMake + CTest on `engine/src/cascade3` → 14/14
- [ ] Targeted pytest: the Fork check's file list + `serve/test_family_name.py`, `serve/test_inkling_card_sampling_7092.py` (write counts to `.scratch/`)
- [ ] App host: `npm run typecheck` && `npm test` in `app/host`
- [ ] `python tools/check` in the sandbox (`--list` first; per-step `--only` with `timeout`, logs to `.scratch/`); name in the PR any step that could not run
- [ ] Fork check steps green locally (cleanroom + fork tests + Cascade-3 CTest); push branch, propose the PR against kingdonb/Strata `main` titled `[Other] Sync fork with upstream v0.2.40`; body lists every conflict + resolution, every check run with counts, and a Not-run list (Metal build, real-GPU anything)
- [ ] No tags, no release steps (cutting `v0.2.40-mbp.rtx.1` / `v0.2.40-wolf.1` is the follow-up; tagging stays the owner's)
