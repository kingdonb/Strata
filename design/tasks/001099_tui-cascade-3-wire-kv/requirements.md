# Requirements: Cascade-3 Elastic Q8 KV Cache and 256K/512K Contexts in strata launch & setup

## Background

The Cascade-3 engine gains an elastic quantized KV cache (`--kv-dtype bf16|q8|fp8`, `--elastic-kv on|off|auto`) and a 524,288-token context ceiling in the dependency task 001093. The Python control plane still plans the static BF16 KV rate and caps contexts at 131,072 (128K), so `strata launch --context 256k` for cascade-3 is silently clamped down and nothing tells setup to pass the new flags. This task exposes the new engine capability end to end (strata_control, `strata launch` CLI + TUI, `setup.py`) without touching any other model family.

## User Stories

1. **As a user on a 20 GB card, I run `strata launch --family cascade-3 --context 256k`** and setup writes a run config that passes `--kv-dtype q8 --elastic-kv on`; the TUI context menu shows 256K with an accurate `+0.8 GB` conversation-memory figure.
2. **As a user on a high-RAM host, I install cascade-3 at 512K** and my run config carries `STRATA_C3_HOST_SNAP_MB=4096` so conversation snapshots fit without eviction.
3. **As a user, I pick the memory format from the TUI** (the `m` key on the context screen) and choose BF16 / Q8 / FP8 for Cascade-3, seeing what each costs.
4. **As a user with an existing cascade-3 install, nothing changes**: my run config, its engine args and its measured 128K behavior stay byte-compatible after I update.
5. **As a maintainer, `strata launch --plan` for cascade-3** resolves the context I asked for (up to 512K) instead of clamping to 128K, and the Wolf train tests stay green.

## Acceptance Criteria

### Contexts
- [ ] `cascade3_family.CONTEXTS` = `(4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)`; `MAX_CONTEXT = 524_288`; `DEFAULT_CONTEXT` stays `131_072`; a named `MAX_CONTEXT_NEXT = 1_048_576` constant documents the one-word bump for when the engine accepts 1M (no 1M entry in CONTEXTS yet).
- [ ] `strata launch --family cascade-3 --context 256k` (and `512k`) is not clamped to 128K; the TUI context screen lists 256K and 512K for cascade-3 (from `contexts_for`, no other family's list grows).
- [ ] The default context for a fresh cascade-3 install stays 128K (`default_context.pick` unchanged).

### KV dtype wiring
- [ ] `cascade3_fit.engine_args()` gains optional `kv_dtype` / `elastic_kv` params; with neither passed its output is byte-for-byte today's list (existing installed configs and the existing `test_engine_args` stay green).
- [ ] Installing cascade-3 at a context above the trained 131,072 writes `--kv-dtype q8 --elastic-kv on` into the run config (see design for the threshold rationale); an explicit `--kv q8|fp8|bf16` choice always wins over the auto rule.
- [ ] `strata launch --family cascade-3 --kv q8` (fp8 / bf16 likewise) is accepted on the CLI and reaches setup; changing the dtype on an installed model forces a setup re-run (like a context change does), not just a preview-only override.

### Sizing & plan
- [ ] Q8/FP8 = 3,120 B/token and BF16 = 6,144 B/token constants exist; `plan_cascade3()` takes `kv_dtype` (default `bf16`, keeping the pinned RTX 5060 Ti numbers) and `catalog.kv_gb` / the TUI context menu show per-row accurate figures at 128K/256K/512K (0.38/0.76/1.52 GiB with auto Q8; 0.75/1.50/3.00 GiB BF16).
- [ ] Cascade-3 rows past the trained context say "past the trained context (131K)" instead of the generic "rope scaling" wording (Cascade-3 is NoPE; `S.check_context`'s rope line likewise).

### Host snapshot budget
- [ ] `cascade3_fit.snap_mb_recommend(ram_gib)` returns 4096 for hosts with ≥ 32 GB RAM, else None; `install_cascade3` writes `STRATA_C3_HOST_SNAP_MB=4096` into the run config's `env` only when it returns a value **and** the parent environment does not set the variable itself (the person's own environment wins, mirroring the lanecell rule).

### Wolf / policy
- [ ] No change to `wolf.policy.json`'s cascade-3 entry or `BUILD_ABOUT`'s measured claim; `terminal/tests/terminal/test_fork_train_policy.py`, `test_fork_wolf_release.py` and `terminal/serve/test_cascade3_kind.py` pass unmodified.
- [ ] `python3 tools/check_no_ggml.py --sources` reports 0 problems.

## Non-Goals
- No engine changes (001093 owns `engine/src/cascade3/`); no 1M context entry until the engine ceiling is raised; no measured-performance claims for Q8/FP8 or 256K/512K (unverified — no ABBA on chudmax yet).
- Desktop app (`app/host`) context menus out of scope (Wave 5 is pure Python; the app reads the shared catalog list, a known follow-up).
- No change to `PARALLEL_CHOICES` (stays `(1,)`).

## Open Questions
1. **Auto-Q8 threshold.** The brief says "pass `--kv-dtype q8 --elastic-kv` when context >= 131072", but 131,072 is the shipped default whose 32.85 tok/s claim was measured on BF16 KV, and repo policy keeps the default path unchanged without live verification. This spec auto-selects Q8 only for contexts **above** 131,072 (the new 256K/512K choices) and leaves 128K on today's exact flags unless the user asks (`--kv q8`). Flipping to "≥ 131072" is a one-word change (`cascade3_fit.AUTO_KV_DTYPE_MIN_CONTEXT`). Please confirm which you want.
2. **Explicit `--elastic-kv on`.** At 256K/512K the engine's `auto` already turns elastic KV on (ctx ≥ 65536). The spec passes `--elastic-kv on` explicitly anyway so the run config is self-documenting and survives engine-default changes. Happy with that redundancy?
3. **`--kv q8` in the shared argparse list.** The generic `--kv` choices (`S.KV_MODES`) gain bare `"q8"` so the CLI accepts it; only cascade-3 maps it (`q8_0` also maps to `q8` there). Alternative is cascade-3-only intake, which complicates argparse. OK to extend the shared list?
