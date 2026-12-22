# Design: Cascade-3 Elastic Q8 KV Cache and 256K/512K Contexts in strata launch & setup

## Interface contract (from 001093, engine side)

- `--kv-dtype bf16|q8|fp8`, default `bf16`; dies on unknown value, `--backend cpu`, or combined with `--prefill-parity`.
- `--elastic-kv on|off|auto`, default `auto` (= on when `--ctx ≥ 65536`).
- `--ctx` accepted to **524288**; `> 131072` logs a trained-context note (NoPE/Mamba-2 ceiling), clamps to 524288.
- Byte rates: BF16 6,144 B/token/slot; **Q8 and FP8 both 3,120** (per-row scale layout shared by both).
- Host snapshot cache (`STRATA_C3_HOST_SNAP_MB`, MiB, default 2048, 0 = off): one snapshot = `kv_pos × rate + 49,930,240 B` (Mamba-2 state); a snapshot bigger than the whole budget is refused; LRU + budget, max 4 entries.

Python sizes this spec adds (per slot): 131,072 → 0.75/0.38 GiB (bf16/q8); 262,144 → 1.50/0.76; 524,288 → 3.00/1.52; snapshots at 512K ≈ 3,120 MiB (bf16) / 1,608 MiB (q8) — 2,048 MiB budget holds one q8 512K entry, 4,096 MiB holds either dtype and two q8 entries.

## Key decisions

### 1. Constants live in `cascade3_family.py` (pure data)
```python
MAX_CONTEXT = 524_288
MAX_CONTEXT_NEXT = 1_048_576   # one-word bump (here + CONTEXTS) when the engine's 1M paged KV lands
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)
TRAINED_CONTEXT = 131_072      # what quality is verified to; the note threshold
KV_BYTES_PER_TOKEN = 6144      # unchanged: the BF16 rate today's readers/tests expect
KV_DTYPE_RATES = {"bf16": 6144, "q8": 3120, "fp8": 3120}
KV_DTYPE_ALIASES = {"q8_0": "q8", "fp8": "fp8", "bf16": "bf16", "q8": "q8", "fp16": "bf16"}
```
`KV_BYTES_PER_TOKEN` stays so `plan_cascade3`'s default, `PINNED_EXPERTS_GIB` math and any untouched caller keep today's values.

### 2. One dtype rule in `cascade3_fit.py`
```python
AUTO_KV_DTYPE_MIN_CONTEXT = TRAINED_CONTEXT + 1   # 262144: the first context the auto rule fires on

def effective_kv_dtype(ctx, kv_dtype=None) -> str:
    """Explicit choice wins; else q8 above the trained context (BF16 KV would cost 1.5-3 GiB
    there), else bf16 (the shipped, measured default at 131,072 and below)."""
    want = KV_DTYPE_ALIASES.get(str(kv_dtype or "").strip().lower(), "")
    return want if want in KV_DTYPE_RATES else ("q8" if int(ctx) > AUTO_KV_DTYPE_MIN_CONTEXT else "bf16")
```
Rationale for the threshold (Open Question 1): the measured 32.85 tok/s @ 131K claim is BF16 KV and repo policy forbids silent default changes; at 262K/512K quantized KV is the whole point, so auto there is uncontroversial. `--kv q8` remains available at 128K.

### 3. `engine_args()` stays byte-compatible, gains two optional params
```python
def engine_args(pack_path, *, backend="cuda", ctx=F.DEFAULT_CONTEXT, slots=F.DEFAULT_PARALLEL,
                vram_experts_mb=None, cpu_fallback=False, kv_dtype=None, elastic_kv=None) -> list[str]:
```
- `kv_dtype` in `KV_DTYPE_RATES` → append `--kv-dtype <v>`; None → nothing appended (engine default bf16).
- `elastic_kv` in `("on", "off", "auto")` → append `--elastic-kv <v>`; None → nothing (engine `auto` covers ctx ≥ 65536).
- `ENGINE_FLAGS` gains `"kv_dtype": "--kv-dtype"`, `"elastic_kv": "--elastic-kv"` (validated against `c3_main.cpp`'s parser in the 001093 diff).
- The existing `test_engine_args` (ctx=65536, exact list) passes unmodified.

`plan_cascade3()` gains `kv_dtype: str = "bf16"` and picks the rate from `KV_DTYPE_RATES` (default keeps the pinned 15.48 GiB / 1,700-2,100 slots assertions).

### 4. `setup.py` `install_cascade3()` writes what the engine should run
- Context: existing clamp `max(4096, min(ctx, cascade3_family.MAX_CONTEXT))` automatically accepts 256K/512K once `MAX_CONTEXT` grows — no edit needed beyond the constant.
- Dtype: `dtype = cascade3_fit.KV_DTYPE_ALIASES.get(a.kv or "") or None`; `args = engine_args(..., ctx=ctx, kv_dtype=dtype or (AUTO if ctx > AUTO_KV_DTYPE_MIN_CONTEXT else None), elastic_kv="on" if that auto fired else None)`. Persist the resolved choice as `cfg["kv_dtype"] = effective` for display/round-trip.
- Snapshot budget: `snap = cascade3_fit.snap_mb_recommend(float(ram) or 0)`; when `snap` and `"STRATA_C3_HOST_SNAP_MB" not in os.environ`, `cfg.setdefault("env", {})["STRATA_C3_HOST_SNAP_MB"] = str(snap)`. Follows the `setup_lanecell_dropped` precedent (run-config `env` dicts are already applied by `serve/server.py child_env`).
- `--kv-dtype` argparse choice (`bf16|q8|fp8`) added to setup's parser for direct use; the launch path reaches it through `--kv`.

### 5. CLI + TUI wiring (`strata_cli/launch/`)
- `settings.py`: `KV_MODES` gains `"q8"` (argparse intake only; nothing else consumes it — cascade-3 maps it, other families ignore unknowns as today). `--kv` help mentions Cascade-3's bf16/q8/fp8.
- `runner.py apply_choices` cascade-3 branch (L463-468): keep the `--ctx` put with the (now larger) `MAX_CONTEXT` clamp; when `s.kv` maps to a cascade-3 dtype, `put("--kv-dtype", mapped)` so the Advanced preview shows the real command.
- `runner.py desc_matches`: cascade-3 stays in the generic-kv exclusion list; **add** a dtype comparison — when `s.kv` maps to a dtype and `desc.get("kv_dtype")` differs/missing → `False` so setup re-runs and writes the flag (this is what makes a TUI/CLI dtype change real, not preview-only).
- `setup.py choices_from_config` cascade-3 branch: read `--kv-dtype` from args into `desc["kv_dtype"]` (keep `"kv": None`).
- `screens.py ContextScreen` for cascade-3:
  - `_kv_gb`: cascade-3 branch = `tokens × KV_DTYPE_RATES[effective_kv_dtype(tokens, s.kv)] / 1e9` — each row priced at what install would actually run for it.
  - `refresh_body`: cascade-3 line "Conversation memory: Q8 (quantized, half of BF16) / FP8 / BF16 — press m to change" instead of the generic int8/q4_0 labels.
  - `action_memory`: cascade-3 cycles `("bf16", "q8", "fp8")` starting from the current effective dtype (the inkling pattern).
  - Notes: rows > `TRAINED_CONTEXT` get `Cell("past the trained context", WARN)` instead of the >262144 "experimental: rope scaling" note; `explain()` drops the rope sentence for cascade-3. `S.check_context` gets the same wording guard (the >262144 rope warning must not fire for cascade-3; a >131072 note says quality beyond the trained context is unverified, no rope involved).

### 6. Wolf train stays untouched on purpose
`wolf.policy.json`'s cascade-3 entry pins repos/programs/arch/shape only — no contexts, no KV. The baked-copy catalog tests compare families/sizes, not context lists. `BUILD_ABOUT` and its measured claim are unchanged (no new measurements exist for Q8/512K). The wolf tests therefore pass without edits; they are run anyway as regression proof.

## Files touched

| File | Change |
|---|---|
| `terminal/strata_control/cascade3_family.py` | MAX_CONTEXT, CONTEXTS, TRAINED_CONTEXT, KV_DTYPE_RATES/ALIASES, MAX_CONTEXT_NEXT |
| `terminal/strata_control/cascade3_fit.py` | ENGINE_FLAGS +2, `effective_kv_dtype`, `snap_mb_recommend`, `engine_args` params, `plan_cascade3(kv_dtype)` |
| `terminal/setup.py` | `install_cascade3` dtype + env wiring, `--kv-dtype` argparse, `choices_from_config` kv_dtype read |
| `terminal/strata_cli/launch/settings.py` | `KV_MODES` + `"q8"`, help text, `check_context` cascade-3 wording |
| `terminal/strata_cli/launch/catalog.py` | `kv_gb` cascade-3 branch dtype-aware |
| `terminal/strata_cli/launch/runner.py` | `apply_choices` + `desc_matches` cascade-3 dtype |
| `terminal/strata_cli/launch/screens.py` | ContextScreen dtype figures/label/cycler + note wording |
| `terminal/tests/terminal/test_cascade3_control.py` | new constants/rule/args/plan/env assertions |
| `docs/CASCADE3.md` | flag + context table section (plain words, no new perf claims) |

## Learnings for the implementer
- Run configs already support an `"env"` dict applied at engine spawn (`serve/server.py child_env`, L4825-4829); hy4-flash and the AMD GEMM table use it — the snapshot budget rides the same path, no server changes.
- `apply_choices` is preview/signals-only; the durable writer is `install_cascade3` via `engine_args`, gated by `desc_matches`. A choice that only touches `apply_choices` silently does nothing on an installed model — wire both.
- `put()` in `apply_choices` replaces an existing flag's value or appends; reuse it rather than editing args by hand.
- Context labels: `S.context_label` already renders "256K"/"512K"; nothing to add there.
- The engine's `--ctx` parser (001093) clamps >131072 with a log note; the Python clamp in `engine_args`/`apply_choices`/`install_cascade3` should match the ceiling so a launch at, say, 400K passes 409600 through rather than snapping to a menu entry.
- `python3 tools/check_no_ggml.py --sources` must stay 0 problems; no engine code is touched in this task anyway.

## Validation plan (per wave rules — targeted, no full `tools/check`)
```sh
.venv/bin/python -m pytest terminal/tests/terminal/test_cascade3_control.py \
  terminal/tests/terminal/test_fork_train_policy.py terminal/tests/terminal/test_fork_wolf_release.py \
  terminal/serve/test_cascade3_kind.py -q
python3 tools/check_no_ggml.py --sources        # 0 problems
```
Smoke (one-shot, no benchmark sweep): `strata launch --family cascade-3 --context 256k --plan` shows 256K, no clamp note; a `--kv-dtype` config written by setup round-trips through `choices_from_config`.

## Implementation notes (written during the build — read these first)

- **The dependency 001093 landed as commit `03e62b8a9`** ("[Engine] Cascade-3: elastic quantized KV cache"). The engine parses `--kv-dtype bf16|q8|fp8` (case-**sensitive** die on unknown), `--elastic-kv on|off|auto`, accepts `--ctx` to `c3plan::KV_CTX_CEILING` (524288) and passes intermediate values through (a launch at, say, 400K is not snapped to a menu entry — the Python clamps mirror that).
- **Open Question 1 resolved as designed**: auto-Q8 fires only above the trained 131,072 (`cascade3_fit.AUTO_KV_DTYPE_MIN_CONTEXT = 262_144`); 128K keeps the byte-exact shipped flag set. Explicit `--kv q8` still works at 128K.
- **Two base-branch test inconsistencies fixed (both about cascade-3, both failing or contradicting at base):**
  - `test_launch.py::test_a_mac_is_judged_by_unified_memory...` expected **no** `Q4G32` on a Mac but `tools/strata_mcp.py::_mac_model_table` listed it (cascade-3 is CUDA-13-only and darwin routes every non-Control install to `metal/setup_mac.py`, so it can never install there). Removed the Mac block; the wolf `BakedCopy` test (`test_fork_train_policy.py::test_3_the_catalog_lists_exactly_the_three_families`) had frozen the opposite behavior in — its Mac profile now expects `[inkling-2-mini, nemochonk]`.
  - `test_fork_wolf_release.py::test_what_the_reworded_option_rows_say...` pinned the wolf `--kv` guide sentence and the argparse error text; both updated for the new `q8` word (`tools/fork/trains/wolf.json` sentence now names it and notes Cascade-3's `--kv-dtype`).
- **`desc_matches` consumes `tools/strata_mcp.py::describe_config`**, not setup's `choices_from_config` — the dtype had to be surfaced in BOTH (setup: cascade-3 branch reads `--kv-dtype`; mcp: a plain `"kv_dtype": val("--kv-dtype")`). `desc_matches` maps both sides through `KV_DTYPE_ALIASES` so spellings never compare raw.
- **Gotcha: setup.py's `choices_from_config` own-branch has no `val` lambda** (it is defined after that branch's return, only for the general path) — the cascade-3 branch parses `--kv-dtype` by index like it parses `--ctx`.
- **`engine_args` must NOT lowercase inputs**: the engine's parser is case-sensitive, so `"Q8"` would pass Python and die in C++; it validates exact spellings and the alias mapping stays in `effective_kv_dtype`/call sites.
- **Run config `env` semantics**: `serve/server.py child_env` applies cfg `env` OVER the parent environment, so setup backs off entirely when `STRATA_C3_HOST_SNAP_MB` is exported (the parent env flows to the engine; writing cfg env would pin a stale value).
- **ContextScreen `+GB` figures were using the generic 13-layer table for cascade-3** (`_kv_gb` never passed `family`) — 1.8 GB shown at 131K instead of 0.81. `_kv_gb` now passes family for cascade-3 only; every other family's display is untouched.
- **`--family cascade-3` without `--model` falls back to the auto-pick** (Swift) — pre-existing: the one-build family is not in the auto-pick rules; users pass `--model q4g32` or pick it in the TUI. Not changed here.
- Final battery: 557 passed + 529 subtests (cascade3, wolf train/release, launch, ling32, nemochonk, qwen4, hy4 TUI), `check_no_ggml` 0 problems. Smoke: `--plan` at 256k/512k unclamped with the trained-context note; `--kv q8` accepted and forwarded; the install test proves the config carries `--kv-dtype q8 --elastic-kv on` + `STRATA_C3_HOST_SNAP_MB=4096` on a 64 GB profile.
