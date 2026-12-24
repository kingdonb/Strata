# Design: Refuse --family qwen36 Without a Size on a Mac

## Decision

Follow the fork's own in-repo precedent for exactly this situation — Cascade-3
("the family alone names it", and refused on computers whose engine cannot run
it, "never another model"): `terminal/strata_cli/launch/cmd.py:387-388` carries
the family, and `cmd.py:586-591` adds an **error** `Notice` in `apply_defaults`.
Only error-level notices stop the launch (`cmd.py:1209-1211` → `fail(text, 2)`,
exit 2 in both output modes), and `apply_defaults` runs before the plan prints,
before the screens open and before `Runner.run()` downloads anything
(`cmd.py:1204` before 1219/1276/1281). So two small edits in one file:

### Edit 1 — `settings_from_args`, after the cascade-3 elif (cmd.py ~388)

```python
    elif a.family == "qwen36" and not s.model_path:          # kingdonb fork: the family alone names it; a Mac is refused in apply_defaults
        s.family = a.family
```

- `not s.model_path` keeps the own-files road byte-identical (line 348-352
  clears the family when `--model-path` comes without `--model`; it must stay
  cleared).
- On a computer that is not a Mac, `s.family = "qwen36"` is immediately
  overwritten by the recommendation fall-through at `cmd.py:605` — net
  behaviour identical to today (verified by running the function pair before
  the change).
- The branch sits in the `if a.model: ... elif ...` chain, so it only fires
  when no `--model` was given; a named size keeps going through
  `catalog.resolve` exactly as today.

### Edit 2 — `apply_defaults`, after the cascade-3 branch (cmd.py ~591)

```python
    if s.family == "qwen36" and not s.model and not s.model_path:      # kingdonb fork: the person named Qwen3.6 and no size; the packaged Metal engine has no Qwen3.6 path (strata_control/mac_q36.py)
        if hw.get("mac"):
            from strata_control import mac_q36
            notices.append(S.Notice("error", "; ".join(mac_q36.SOURCE_ONLY)))
```

- `hw` is already in hand (`hw = comp.raw`, cmd.py:549); `hw.get("mac")` is the
  flag the sibling branches use (lines 565, 571) and what the launch tests set.
- The message is `"; ".join(mac_q36.SOURCE_ONLY)` — the exact two sentences the
  MCP install tool and setup.py's `mac_control_setup` print, so all roads say
  the same words.
- `Notice.line()` joins text and next; a single joined line matches how
  `fail(errors[0].line(), 2)` shows it.
- On a Mac the launch then ends at `cmd.py:1211` with exit 2 — for `--plan`
  (json: `{"ok": false, "error": {"code": 2, ...}}`; human: `strata: …` on
  stderr), for `--yes --no-tui`, and for the interactive road (apply_defaults
  runs before `_tui` opens, cmd.py:1204 → 1276), all before any download.

## Why not refuse in `settings_from_args` (raising ValueError there)

It would work (`run_launch` catches `ValueError` → `fail(str(e), 2)`,
cmd.py:1343-1344), but it would need the catalog's hardware read inside the
argument stage and would not follow the cascade-3 shape the fork already uses
for "family named, computer cannot run it". The Notice shape also keeps the
refusal next to the sibling per-family branches where a reader expects it.

## The four roads after the fix

| Road | Today | After |
| --- | --- | --- |
| `strata launch --plan --family qwen36` (Mac) | exit 0, picks qwen/Q2_0 | exit 2, SOURCE_ONLY sentence |
| `strata launch --yes --no-tui --family qwen36` (Mac) | picks qwen/Q2_0, downloads ~68.5 GB | exit 2, SOURCE_ONLY sentence, no download |
| MCP `strata_install(family="qwen36")` (Mac) | refuses SOURCE_ONLY | unchanged |
| App install (setup.py `mac_control_setup`, Mac) | refuses SOURCE_ONLY | unchanged |
| `strata_start` | starts an installed config by name, never picks a family | unchanged |

`strata_start` was checked too: it starts an existing run config
(`s.find_config(model)`), it never resolves families.

## Tests (new file `terminal/tests/terminal/test_launch_qwen36_mac.py`)

unittest, the `launch_support` fixtures (`HW_12`-style dicts + `Home` +
`run_cli`), `mock.patch.object(Catalog, "hardware", ...)` for the Mac dict, as
`test_fix_tui_0216.py` does:

1. Mac, `--plan --family qwen36 --output json` → exit 2, stdout json says
   `ok: false` and carries both SOURCE_ONLY sentences.
2. Mac, `--yes --no-tui --family qwen36 --output json` → exit 2, same words;
   `Runner.run` patched to fail the test if it is ever reached (pins "before
   anything is downloaded").
3. Mac, `--family qwen36 --model UD-Q2_K_XL --output json` (plan) → exit 2 with
   "has no size UD-Q2_K_XL" (named size, as before).
4. Mac, `--family qwen36 --model UD-Q4_K_XL --output json` (plan) → exit 0,
   plan model family `qwen36` model `UD-Q4_K_XL` (named size, as before).
5. Mac, `--family qwen36 --model-path <a file in the Home>` (plan) → no
   refusal, own files (named model file, as before).
6. PC, `--family qwen36 --output json` (plan) → exit 0, family `qwen`, the rec
   model, today's warn notice (non-Mac, as before).

## Test plan and counts

Baseline recorded on this checkout (65daf0ccb; none of the touched files
changed between 65daf0ccb and origin/main ffcbf92c7, so the numbers carry):

- `test_launch.py`: 136 passed, 40 subtests, **1 pre-existing failure**
  `CatalogRules::test_a_mac_is_judged_by_unified_memory_and_the_words_follow`
  (test_launch.py:151, a model-table row-set mismatch on this checkout — not
  caused by, and not fixed by, this ticket; re-check after the rebase onto
  newest main and leave it out of this PR's scope).
- `test_launch_qwen36_rows.py` + `test_cascade3_control.py` +
  `test_tui2_023_plan.py`: 54 passed, 25 subtests.

After the change, run (from the repo root):
`.venv/bin/python -m pytest terminal/tests/terminal/test_launch_qwen36_mac.py terminal/tests/terminal/test_launch.py terminal/tests/terminal/test_launch_qwen36_rows.py terminal/tests/terminal/test_cascade3_control.py terminal/tests/terminal/test_tui2_023_plan.py terminal/tests/terminal/test_qwen4_launch.py terminal/tests/terminal/test_launch_hy4_flash.py terminal/tests/terminal/test_nemochonk_launch_plan.py terminal/tests/terminal/test_inkling_default_context.py terminal/tests/terminal/test_backend_choice.py -q`
— these are the launch tests that read `settings_from_args`/`apply_defaults`
(15 files import them; the ones named cover every family branch and the
precedence rules). Record before/after counts with the commit.

## Implementation notes (what actually landed)

- The reviewer replaced the two-edit shape with **one refusal in `settings_from_args`, before the size is resolved** (cmd.py, after the Hy4-GGUF check, before `if a.model:`): `a.family == "qwen36" and not a.model_path and not a.preset and catalog is not None and catalog.hardware().get("mac")` → `raise ValueError("; ".join(mac_q36.SOURCE_ONLY))`. No carrying branch, no apply_defaults branch. Named sizes on a Mac refuse too (reviewer decision); a preset with a model and own files never refuse.
- Empirical roads on the branch (scratch run): own files on a Mac → exit 5 with the fingerprint words ("not a GGUF model file"), never the refusal; a saved preset with a model → plan ok, exit 0; `--yes --no-tui` on a Mac → exit 2 with the sentence, `Runner.run` never reached (sentinel).
- Branch: `feature/001140-refuse-family-qwen36` at ffcbf92c7 (origin/main tip); fix commit `3c6973e71` (3 lines), test commits `8e6253eea` + `0e889bbaa` (7 tests + 2 subtests, file `terminal/tests/terminal/test_launch_qwen36_mac.py`). Review round 2 (`0e889bbaa`): every test runs inside an isolated `Home()` (setUp + addCleanup — the launcher must never read the machine's real install folder or presets), and the PC family-only road is pinned against the same computer's plain plan (`--plan` without `--family`) instead of a named size, so an upstream sync cannot break the pin.
- Counts, same machine: launch set 190 passed/65 subtests → **197 passed/67 subtests** (the +7/+2 are the new file); neighbouring sets 259 passed/117 subtests before and after. Cleanroom `check_no_ggml.py --sources` → 0 problems.
- Two pre-existing failures on the base commit, both investigated, neither fixed (causes are not this PR's, reported in the PR draft):
  - `test_launch.py:151` Mac row-set: the actual list gained DeepSeek-V4.1 builds (`CHiPS-*`, `NVFP4`, `BF16`, `INT4-Q4_K`, `Q8_0`, `GSQ-RCO-CHiPS-*`) and Muse-Glimmer IQ2 builds (`GSQ-RCO-IQ1_M/IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S`) that the expected set lacks. **Not** the fork's Qwen3.6 row (`UD-Q2_K_XL` is already expected), so no expectation fix was made.
  - `test_qwen4_launch.py:535`: `cmd._effort` silently accepts "medium"/"med" (returns "medium") while `EFFORT_MODES = ("off", "low", "high", "xhigh")`, so argparse never raises SystemExit for `--effort medium`.
- `.scratch/repro_qwen36_mac.py` holds the whole reproduction (all four roads, function-level and through `cli.main`); it is gitignored and stays uncommitted.

## Learnings for the implementer

- The launch tests never patch `platform.system`; they pass a hardware dict
  into `Catalog(root=STRATA_INSTALL_DIR, hardware=hw)` (`Home()` isolates the
  environment). A Mac dict needs `"mac": True`, `"os": "macOS"` and one
  `{"vendor": "apple", "unified_gb": N, "usable": True}` GPU.
- `strata launch --plan --output json` is runnable head-less in tests via
  `launch_support.run_cli(argv)`; with the hardware patched the whole road runs
  offline (the plan's feed lookup and download counting are try/except-wrapped).
- Only `Notice(level="error")` stops a launch; warns never do (cmd.py:1209-1211).
- `mac_q36.SOURCE_ONLY` is the one wording; the MCP tool and setup.py join it
  with `"; "`.
- `sizes_of(models, "qwen36")` returns the shared table's PC sizes
  (UD-Q4_K_XL, UD-Q6_K_XL, Q8_0 from `OWN_PATH_FAMILIES`, setup.py:836-857),
  not the Mac sizes (`mac_q36.MAC_SIZES`, UD-Q2_K_XL only) — that is why the
  `UD-Q2_K_XL` refusal reads the way it does.
- Commit subjects must be `fix(launch): …` / `test(launch): …` (the hook
  refuses anything else; check the exit code, `| tail` hides refusals).
- Keep the scratch reproduction out of the commit (`.scratch/` is not committed).
