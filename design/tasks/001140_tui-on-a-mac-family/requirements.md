# Requirements: Refuse --family qwen36 Without a Size on a Mac

## Background

On Apple Silicon, Qwen3.6-35B-A3B runs only from the fork's source folder
(`./setup.sh --setup --family qwen36`); the packaged Metal engine that the app and
`strata launch` install has no Qwen3.6 path. The installer and the MCP install tool
already refuse (`mac_q36.SOURCE_ONLY` in `terminal/setup.py:15978-15980` and
`terminal/tools/strata_mcp.py:4086-4088`). The launcher does not: on a Mac,
`strata launch --family qwen36` with no `--model` silently picks the computer's
recommended model of another family and goes on to download tens of GB of it.

## Reproduction (done on Linux, 2026-12-24, the way the launch tests fake a Mac)

The launch tests fake a computer by passing a hardware dict to
`Catalog(root=..., hardware=hw)` (`terminal/tests/terminal/launch_support.py`);
`test_fix_tui_0216.py` builds a Mac dict the same way (`"mac": True`, an Apple GPU
with `unified_gb`). With a 24 GB M2-style Mac dict:

- `strata launch --plan --family qwen36 --output json` → exit **0**, plan ok,
  picks `family='qwen' model='Q2_0'` (Qwen3.8-Flash-Next), download ~68.5 GB
  (model 66.4 + picture reader 0.9 + drafter 1.2). The only notice is a warn:
  "No model was named, so Strata picked Qwen3.8-Flash-Next Q2_0 for this
  computer (...)" — but a family *was* named.
- `strata launch --yes --no-tui --family qwen36 --output json` → same pick
  (`qwen/Q2_0`), then goes on to `Runner.run()` — the download of the other
  family. (Verified with `Runner.run` replaced by a sentinel; nothing was
  downloaded.)
- MCP install road (`Tools.install_plan(family="qwen36", ...)`) → refuses with
  `mac_q36.SOURCE_ONLY` for no model, `UD-Q2_K_XL` and `UD-Q4_K_XL` alike.
  Already correct; no change.
- App install road → `mac_control_setup` (`terminal/setup.py:15948`) refuses
  qwen36 at 15978-15980 before anything is downloaded. Already correct; no change.

Where the choice falls through:

- `terminal/strata_cli/launch/cmd.py:383-388` — `settings_from_args` honours a
  family-only flag only for `hy4-flash`, `nemochonk`, `glimmer`, `deepseek41` and
  `cascade-3`; `qwen36` matches no branch, so `s.family` is never set from the flag.
- `terminal/strata_cli/launch/cmd.py:602-606` — `apply_defaults` then overwrites
  the unset family/model with the computer's recommendation (`rec`), which on a
  Mac is Qwen Flash-Next (`terminal/tools/strata_mcp.py:_mac_recommend`, 2341-2365).

Other calls checked (all on the Mac dict):
- `--family qwen36 --model UD-Q2_K_XL` → refused as today with
  "Qwen3.6-35B-A3B has no size UD-Q2_K_XL. It offers: UD-Q4_K_XL, UD-Q6_K_XL,
  Q8_0." (exit 2). Unchanged by this ticket.
- `--family qwen36 --model UD-Q4_K_XL` → resolves to `(qwen36, UD-Q4_K_XL)` and
  the plan is ok (exit 0) even on a Mac. Named sizes behave exactly as before;
  see Found, not changed.

## User stories

1. As a person on a Mac, when I type `strata launch --family qwen36` (no size), I
   want Strata to tell me Qwen3.6 is a source-folder setup — not to download tens
   of GB of Qwen3.8-Flash-Next I never asked for.
2. As a person on a Mac, when I add `--plan` to that command, I want the same
   refusal and a non-zero exit, not a plan for another model.
3. As a person who names a size, a model file, or who is not on a Mac, I want
   everything to behave exactly as it does today.

## Acceptance criteria

- [ ] On a Mac, `strata launch --family qwen36` with no `--model`, no
      `--model-path` and no preset model ends before anything is downloaded with
      the sentence of `mac_q36.SOURCE_ONLY` ("Qwen3.6 on a Mac is set up from the
      Strata source folder, not by the app or `strata launch`") and an exit code
      that is not 0. Same for `--plan`, in `--output json` and human output.
- [ ] The same command on a computer that is not a Mac behaves exactly as today
      (the recommendation is picked, with today's warn notice).
- [ ] `--family qwen36 --model <size>` resolves exactly as today (the
      `UD-Q2_K_XL` refusal and the `UD-Q4_K_XL` resolution both keep their words).
- [ ] `--family qwen36 --model-path <file>` is not refused (the person's own
      files are their own).
- [ ] A saved preset that carries a model is not refused.
- [ ] No engine code, no new modules, under 150 changed lines with tests.
- [ ] The MCP install road, the app install road and `strata_start` are not
      touched (they already behave correctly).

## Found, not changed (listed per the task's rule, each with the reason)

- The fall-through is general: any family named with only `--family` that is not
  in `("hy4-flash", "nemochonk", "glimmer", "deepseek41", "cascade-3")` is
  silently replaced by the recommendation — on any system. Measured on the PC
  dict: `--family ornith`, `--family inkling-2-mini`, `--family ling-3.2-air`,
  `--family qwen4-35b-a3b` (no model) all pick `qwen/IQ3_S`. `inkling-2-mini`,
  `ling-3.2-air`, `qwen4-35b-a3b` and `ornith` are upstream's own families, so a
  general fix (make every named family binding) would change upstream's
  behaviour for its own families. Only the fork's addition is fixed here
  (qwen36 on a Mac).
- On a Mac, `--family qwen36 --model UD-Q4_K_XL` (a shared-table size) still
  resolves and the plan is ok; the packaged Metal engine has no Qwen3.6 path, so
  this is expected to fail at engine start after the download. Not changed: the
  task's limits say a named size behaves exactly as before. Not measured.
- On a Mac, `--model UD-Q2_K_XL --family qwen36` is refused with the shared
  table's words ("has no size … It offers: UD-Q4_K_XL, UD-Q6_K_XL, Q8_0"),
  although the model list shows that size for the Mac (`_mac_qwen36`,
  `terminal/tools/strata_mcp.py:2571-2595`). The launcher's `resolve` only knows
  the shared table's sizes. Not changed: a named size behaves as before.
- The MCP install road refuses qwen36 on a Mac even when a size is named
  (`SOURCE_ONLY` check runs before the size check, strata_mcp.py:4086-4090).
  Not changed.

## Open Questions

1. On a Mac, should `--family qwen36 --model UD-Q4_K_XL` (a size the shared table
   offers, but the packaged Metal engine cannot run) also be refused before the
   ~32 GB download? The task's limits say a named size behaves exactly as
   before, so the plan keeps it as-is — say the word if you want it refused too.
