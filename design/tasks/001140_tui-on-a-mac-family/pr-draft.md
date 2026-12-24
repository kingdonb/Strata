# PR draft (filled from .github/pull_request_template.md, in order)

**Title:** `[TUI] refuse --family qwen36 on a Mac before a size is resolved`

## Problem and result

On an Apple Silicon Mac, `strata launch --family qwen36` with no `--model` did not refuse. `settings_from_args` honours a family-only flag for only five families (hy4-flash, nemochonk, glimmer, deepseek41, cascade-3), so `s.family` was never set from the flag, and `apply_defaults` replaced the empty family with the computer's recommendation: a person who asked for Qwen3.6-35B-A3B was handed a plan for Qwen3.8-Flash-Next Q2_0 (about 68.5 GB to download, measured on a faked 24 GB M2), and a `--yes --no-tui` start went on and downloaded it. Reproduced on Linux the way the launch tests fake a Mac (a hardware dict into `Catalog`; the plan road only, nothing downloaded).

After: the family a person names is never replaced. In `settings_from_args`, when `--family qwen36` is given with no `--model-path` and no preset and the computer is a Mac, the launch ends with the sentence of `mac_q36.SOURCE_ONLY` and exit 2 before a size is resolved or anything is downloaded — the same two sentences setup.py's `mac_control_setup` and the MCP install tool already print. Named sizes on a Mac (`UD-Q2_K_XL`, `UD-Q4_K_XL`) get the same refusal (reviewer decision: the sentence itself says `strata launch` does not set up Qwen3.6 on a Mac, the MCP install tool refuses every size, and a 32 GB download that cannot start is the same fault). On every other computer nothing changes: the family-only road still picks the recommendation (`qwen/IQ3_S` on the test PC), `UD-Q4_K_XL` still resolves, own files and saved presets are untouched, and the MCP install road, the app install road and `strata_start` behave exactly as before (they already refused or start by config name).

## Related discussion

n/a — a bug fix of 3 source lines + 104 test lines in 2 files (under the 15-file / 600-line threshold); the scope was agreed in the fork's Helix spec task (requirements/design/tasks in the specs folder).

## Scope and cleanroom

Python only, one area: `terminal/strata_cli/launch/cmd.py` plus the new test file `terminal/tests/terminal/test_launch_qwen36_mac.py`. No engine code, no other engine touched. Cleanroom: `python3 tools/check_no_ggml.py --sources` → "73 files carry provenance wording, 0 problem(s)" on this branch; no ggml/llama.cpp/MMQ/MITNC-1.0 code anywhere. `check_no_mmq`: n/a — no binary is produced by this change. An AI coding agent (GLM, in the fork's Helix sandbox) prepared the change; every line was read and every check below was run in the sandbox.

## Approach

One check in `settings_from_args` (`cmd.py`), placed before the `--model` resolution so a named size never resolves on a Mac: `a.family == "qwen36"`, no `--model-path`, no preset, and `catalog.hardware().get("mac")` — the hardware is read only when the family is qwen36 and the other two flags are absent (short-circuit). It raises `ValueError("; ".join(mac_q36.SOURCE_ONLY))`; `run_launch` catches ValueError → `fail(str(e), 2)`, so `--plan` (json and human), `--yes --no-tui` and the interactive road all end with the sentence and exit 2 before the plan prints, before the screens open, before any download. This follows the reviewer's single-place decision instead of the originally planned two-edit shape (carrying branch + `apply_defaults` error Notice): raising before resolution makes the size refusals fall out for free and needs no second branch. Kept out: the general fall-through fix (Limits), the two pre-existing failing tests (Validation → Failed), any change to the MCP install tool, setup.py, `strata_start` or the app.

## Validation

Machine: Helix sandbox, Linux (no GPU used; the plan road only — no model downloaded, no server started). Base `ffcbf92c7` (origin/main at branch time) → candidate `3c6973e71` (fix) + `8e6253eea`/`0e889bbaa` (tests; `0e889bbaa` adds an isolated `Home()` for every test and pins the PC family-only road against the same computer's plain plan instead of a named size, per review).

**Passed:**

- `.venv/bin/python -m pytest terminal/tests/terminal/test_launch_qwen36_mac.py -q` → **7 passed, 2 subtests** (`0e889bbaa`; every test runs inside an isolated `Home()`).
- The launch set that reads the changed functions: `test_launch_qwen36_mac.py test_launch.py test_launch_qwen36_rows.py test_cascade3_control.py test_tui2_023_plan.py` → **197 passed, 67 subtests**, after `0e889bbaa`; before, at `ffcbf92c7` without the new file: **190 passed, 65 subtests** (same single pre-existing failure, listed under Failed).
- The neighbouring launch sets: `test_qwen4_launch.py test_launch_hy4_flash.py test_nemochonk_launch_plan.py test_inkling_default_context.py test_backend_choice.py` → **259 passed, 117 subtests**, identical before (`ffcbf92c7`) and after (`0e889bbaa`) apart from the same pre-existing failure listed under Failed.
- `python3 tools/check_no_ggml.py --sources` → **0 problems**.
- End-to-end through `cli.main` with the hardware faked (scratch script under `.scratch/`, not committed): Mac `--plan --family qwen36 --output json` → exit 2, `{"ok": false, "error": {"code": 2, "message": <the SOURCE_ONLY sentence>}}`; Mac `--yes --no-tui` (Runner.run replaced by a sentinel) → exit 2, sentinel never reached; Mac with `UD-Q2_K_XL` and with `UD-Q4_K_XL` → the same refusal, nothing resolved; PC roads byte-identical to before (family-only → `qwen/IQ3_S` with today's warn notice, `UD-Q4_K_XL` → resolves, `UD-Q2_K_XL` → the shared table's "has no size" words); MCP `install_plan` on a Mac → SOURCE_ONLY for no model, `UD-Q2_K_XL` and `UD-Q4_K_XL` alike (unchanged); own files → the files' own words (exit 5), never the refusal; a saved preset with a model → plan ok (exit 0).

**Failed:**

- none observed for this change. Two failures exist on the base commit already and are unchanged by this PR (reported only, causes are not this PR's):
  - `test_launch.py::CatalogRules::test_a_mac_is_judged_by_unified_memory_and_the_words_follow` (`test_launch.py:151`): the Mac model list now carries DeepSeek-V4.1's builds (`CHiPS-*`, `NVFP4`, `BF16`, `INT4-Q4_K`, `Q8_0`, `GSQ-RCO-CHiPS-*`) and Muse-Glimmer's IQ2 builds (`GSQ-RCO-IQ1_M/IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S`) that the expected set lacks. Not the fork's Qwen3.6 row (`UD-Q2_K_XL` is already in the expected set). Not fixed here.
  - `test_qwen4_launch.py::Flags::test_bad_values_are_refused_in_plain_words` (`test_qwen4_launch.py:535`): `cmd.py`'s `_effort` accepts "medium"/"med" silently (returns "medium") while `EFFORT_MODES` is `("off", "low", "high", "xhigh")`, so argparse raises no SystemExit for `--effort medium`. Not fixed here.

**Not run:**

- A real Mac (no Apple hardware here): the refusal was verified on Linux with the launch tests' faking (a hardware dict into `Catalog`, `mac: True` and an Apple GPU with unified memory). Unverified on real hardware: the darwin hardware read feeding `catalog.hardware()` in a live install, and how the interactive screens' flow renders the refusal there (the refusal happens before the screens open).
- The engine: no engine code touched, so no CUDA/HIP/SYCL/Metal build applies.
- The full `tools/check` Python suite: per the fork's validation policy for Python changes, the targeted test files above were run instead.

## Quality and parity

n/a — no model math, kernels or numerics changed (a launcher refusal only).

## Limits

- The general fall-through stays as it is: any family named with only `--family` that is not in `("hy4-flash", "nemochonk", "glimmer", "deepseek41", "cascade-3")` is still replaced by the recommendation, on any system. Measured calls on a faked PC (same scratch run): `--family ornith`, `--family inkling-2-mini`, `--family ling-3.2-air`, `--family qwen4-35b-a3b` (no model) all pick `qwen/IQ3_S`. Fixing that would change upstream's behaviour for its own families, so it stays out; a follow-up ticket could take it with the maintainers' agreement.
- On a Mac, `--family qwen36 --model-path <files>` is not refused (the person's own files keep their own road), and a saved preset that carries a model is not refused.
- On a Mac whose Terminal carries no model list (`Catalog` unavailable), the launch already failed with exit 5 before this change; that road is unchanged (the refusal check is skipped when the catalog is None).
- The Mac test reads `hw.get("mac")`, the flag the sibling branches use; the shared hardware reader sets `mac` on darwin, so a darwin machine without the flag is theoretical.
