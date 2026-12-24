# PR draft — `[Engine] fix cascade-3 start with --vram-reserve-mib; older engines start without it`

> Draft for `.github/pull_request_template.md`, filled in order. The coordinator opens the PR
> after implementation; every count below is filled from the actual run log before the PR is
> opened. Nothing here claims a run that has not happened.

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

Proposed title: `[Engine] Cascade-3: take --vram-reserve-mib, refuse a too-big reserve, start without it on older engines`

## Problem and result
<!-- What triggered this change, and how it behaves before and after. For perf PRs, summarize same-day ABBA decode + prefill results. -->

The settings page's `vram_reserve_mib` writes `--vram-reserve-mib N` into every family's run
config, and `strata-cascade3` exits 2 with "unknown argument" — a person who types 2048 there
cannot start Cascade-3 again (seen 2026-12-24 with the released engine 0.1.93.1). The setting
is useful for this engine, which fills a 16 GB card with experts and leaves 512 MiB.

After: the engine takes `--vram-reserve-mib N` (whole MiB, 0 or more, CUDA road). It replaces
the 512 MiB default in the pool sizing (both `slots_for` calls), `largest_holdable_tokens` and
the PLAN line, so `--plan` and the serve agree; without the option not one byte changes. A
reserve that leaves no room for a routed expert ends the start with one sentence naming the
option, the number and the card's free bytes. On Metal the option is accepted and one line says
it does nothing. A Terminal newer than the engine on disk starts the engine without the flag,
with one log line saying the setting needs engine 0.1.93.3. `kC3EngineVersion` is 0.1.93.3.

## Related discussion
<!-- Link the issue URL or #number and maintainer scope agreement (required for features, refactors, new backends, default changes, or PRs >15 files / >600 lines). Otherwise write "n/a — <reason>". -->

n/a — the fork's spec task 001141 (this repository's planning flow); no upstream issue, no
references to it here.

## Scope and cleanroom
<!-- State which single engine/area is touched (no unrelated engines), confirm cleanroom checks (python tools/check_no_ggml.py --sources; check_no_mmq.py on binaries; zero ggml/llama.cpp/MMQ/MITNC-1.0), and disclose any AI assistance + confirm you read every line and ran the checks yourself. -->

`engine/src/cascade3` (c3_main.cpp, c3_die_stderr_test.cpp, plan/c3_plan_reserve_test.cpp,
CMakeLists.txt) and the fork's `terminal/serve/cascade3_kind.py` +
`terminal/strata_control/cascade3_family.py` (the version gate), their tests, docs/CASCADE3.md
and docs/FORK.md. No other engine touched; no ggml/llama.cpp/MMQ code. AI wrote the first
draft; every line was read and every check below run by the author. Results pending — to be
filled with the exact commands and counts from the run log.

## Approach
<!-- Why this fix, compatibility effects, and confirmation that unrelated cleanup, env-var soup, and speculative abstractions were kept out. -->

The reserve rides the same path as `--vram-experts-mb` (a method parameter, not new engine
state). `plan/c3_memory_plan.hpp` needed no change: it already takes `in.vram_reserve_bytes`
and guards a card-sized reserve; the engine only feeds it (`plan_line`, the pool sizing, the
holdable bound). The too-big refusal reuses `gpu_fail` (die with the reason, or the CPU serve
under `--cpu-fallback`). The old-engine gate copies `qwen4_family`'s `ENGINE_FEATURE_MIN` /
`installed_engine_version` / `engine_has` shape onto `cascade3_family` and drops the flag with
one note line in `cascade3_kind.engine_args()` — read only when the flag is present. Upstream's
same-class finding (92c0ac50f, nemochonk's reserve on elastic KV growth) was read; its VMM
borrow does not fit Cascade-3's malloc pool, and no growth-road code changes here — the
still-short road (`rebuild_pool` does not know the reserve; end free can sit below it, gap up
to R − one expert) is documented in the spec and waits for the owner's answer on the proposed
floor.

## Validation
<!-- Exact commands, baseline/candidate commit SHAs or Strata version, GPU/VRAM/OS, and observed results/logs. Keep Passed, Failed, and Not run separate; keep compile checks separate from real-GPU runs. -->

**Passed:**
<!-- exact command, commit SHA / Strata version, GPU/VRAM/OS, observed result or log -->
Pending — to be filled from the run log:
- CPU CMake + CTest (`ctest N/N`) on the Helix sandbox (i5-13500, no card needed for these).
- Red-first record of the three new test steps against unmodified `main`.
- `python3 tools/check_no_ggml.py --sources` → 0 problems.
- Docker CUDA compile, `-Wall -Wextra`, `CMAKE_CUDA_ARCHITECTURES=89` and `120`
  (`nvidia/cuda:13.0.2-devel-ubuntu24.04`) — compile only, no GPU run.
- `.venv/bin/python -m pytest terminal/serve/test_cascade3_kind.py -q` (`N passed`).

**Failed:**
<!-- exact command and failure, or "none observed" -->
Pending — none expected; anything observed goes here with its command.

**Not run:**
<!-- check, why, and what stays unverified (for example CUDA, HIP, SYCL, or Metal builds/hardware you could not run; keep PR as Draft if touched backends/hardware were not verified) -->
- The Metal build (`engine/src/cascade3/metal/` untouched, but the Metal branch of c3_main.cpp
  changed): needs macOS; the reviewer builds with `-DSTRATA_CASCADE3_METAL=ON`.
- The real 16 GB card: the too-big refusal (`--vram-reserve-mib 20000` → exit 2, one
  sentence), the 2048 start's PLAN-vs-pool agreement, and the release-and-retry road's
  behavior with a big reserve — measured by the coordinator (no model download in this ticket).
- The real 30B pack end-to-end; any benchmark sweep (out of scope by policy).
- The old-engine gate against a live released engine 0.1.93.1 (covered by the mocked unit
  test; a live check belongs to the coordinator's machine).

## Quality and parity
<!-- Full Golden-36 KLD/top-1 vs BF16 and greedy/speculative lossless parity results for quant/kernel/numerics changes, or "n/a — <reason>" if no model math/kernels changed. -->

n/a — no model math or kernels changed: the option only shifts planning arithmetic already
parameterized in the plan header; the default path's numbers are pinned byte-identical
(`--plan-only` with and without `--vram-reserve-mib 512`).

## Limits
<!-- Known limitations, tradeoffs, or remaining work, or "n/a — <reason>". -->

- The KV still-short road can still end below the reserve (documented in the spec; the
  proposed `rebuild_pool` floor needs the owner's answer before it lands).
- With no installed cascade3 component (a dev binary served by a custom path) the gate cannot
  read a version and drops the flag with the note — proposed Open Question 1 answers whether a
  `--version` probe of a custom-path exe should be added.
- On the CPU backend of a CUDA build the option changes the PLAN line's numbers but the CPU
  serve has no VRAM pool (silent no-op there; Open Question 4).
