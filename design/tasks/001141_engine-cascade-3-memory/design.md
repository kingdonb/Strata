# Design: Cascade-3 honors --vram-reserve-mib and starts without it on older engines

All line references are to the checkout at `main` on 2026-12-24 (engine 0.1.93.2 unreleased;
the fault was seen with the released 0.1.93.1).

## The fault road (read, confirmed in source)

`runconfig.py` `EDITABLE` writes `["--vram-reserve-mib", "<int>"]` into the run config's
`args` (`terminal/serve/test_runconfig.py` pins `args[-2:]`). `cascade3_kind.engine_args()`
passes `cfg["args"]` through untouched, so the flag reaches `strata-cascade3`, whose
`parse_args` (`engine/src/cascade3/c3_main.cpp:407`) falls through to
`die("unknown argument '" + arg + "' (try --help)")` — exit 2. The server keeps the engine's
stderr as the log, so the person sees a start that "just fails" with no pointer to the
settings page.

## Point 1 — the engine takes the option

`plan/c3_memory_plan.hpp` needs **no change**: `C3PlanInput.vram_reserve_bytes` (default
512 MiB) already exists and `plan_c3_memory` already guards a reserve at or above the card
(`vram_budget_bytes` → 0, "0 when the reserve eats the card", hpp:299-303). Only the engine
must feed it.

In `c3_main.cpp`:

- `Args` gains `long long vram_reserve_mib = -1;` (-1: not given, next to `vram_experts_mb`,
  struct at :260).
- Parse branch next to `--vram-experts-mb` (:483), whole MiB:

  ```cpp
  } else if (name == "--vram-reserve-mib") {
      const long long v = int_value(name);
      if (v < 0) die("--vram-reserve-mib: a whole number of MiB, 0 or more, not " + std::to_string(v));
      a.vram_reserve_mib = v;
  }
  ```

  Rejections come out as: missing value → `--vram-reserve-mib needs a value` (`value()`,
  :431); a word → `--vram-reserve-mib: 'word' is not an integer` (`parse_int`, :402); a
  negative → the die above. `int_value` returns `int`, so anything ≤ 2'147'483'647 parses —
  far past any card.
- Help text: one two-line block after `--vram-experts-mb`'s in `usage()` —
  `--vram-reserve-mib N  the VRAM in MiB the cuda backend leaves free for other programs (0 or more; default 512; the plan line and the pool size with it)`.
- The comment block at the top of the file (the `compute_resident_slots` description,
  :2434-2441) gains one sentence: the pool's reserve is `--vram-reserve-mib` when given, else
  the 512 MiB default.
- `kGpuVramReserveBytes` (:2446) stays as the default; its comment names the option.

The reserve flows to the pool arithmetic like `vram_experts_mb` does (a method parameter, not
new engine state): `load` / `load_pack` take a `long long vram_reserve_mib` parameter, thread
it to `compute_resident_slots(vram_experts_mb, vram_reserve_mib, resident, err)`, which
resolves `const uint64_t reserve_bytes = vram_reserve_mib >= 0 ? uint64_t(vram_reserve_mib) << 20 : kGpuVramReserveBytes;`
and uses it at:

- the `slots_for` lambda's `fixed` (:4267) — covers **both** `slots_for` calls (the served
  chunk's ask and the `--prefill-chunk 1024` fallback comparison);
- `largest_holdable_tokens`'s `reserve_bytes` argument (:4305-4307).

`plan_line()` (:594) sets `in.vram_reserve_bytes` from the option the same way — one line, so
`--plan-only` (printed at :5422) and the serve's startup PLAN line (:5797) print the same
numbers the pool will size. Without the option the struct default stands: not one byte of the
plan changes.

Too-big check (requirements 5) — **only when the person gave the option** (the reviewer's
change: without it the start stays exactly as it is today, also on a card other programs have
filled, where "lower the reserve" would point at the wrong cause): in
`compute_resident_slots`, after the `--prefill-chunk` fallback picks the served chunk and
**before** the `--vram-experts-mb` cap, recompute the free-VRAM road for the served chunk and
refuse when it holds no expert AND `vram_reserve_mib >= 0`:

```cpp
if (vram_reserve_mib >= 0 &&
    slots_for(c3plan::c3_serve_scratch_bytes(prefill_chunk_serve_)) == 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf,
        "--vram-reserve-mib %lld leaves no room for a routed expert: the card has %.0f MiB free "
        "after the trunk and one expert needs %.2f MiB; lower the reserve",
        vram_reserve_mib, double(free_b) / (1024.0 * 1024.0),
        double(expert_bytes_) / (1024.0 * 1024.0));
    err = buf;
    return false;
}
```

`false` rides the existing road: `run_serve_gpu` (:5075) does
`gpu_fail("the engine start failed: " + err, a.cpu_fallback)` — die with the reason, or serve
on the CPU references when `--cpu-fallback` was asked. Today the same state fails later at
warmup with a message that wrongly names `--vram-experts-mb 0` (:3079-3081); the check moves
that to the right sentence before the pool is ever built. A pool emptied on purpose by
`--vram-experts-mb 0` keeps today's shape (the per-GEN note at :3079/:4860/:4905).

## Point 2 — the KV growth and the reserve (findings; NO code change yet)

`C3GpuEngine::ensure_kv_capacity_` (`gpu/c3_gpu_engine.cu:2888-3130`), the ladder
16K → 32K → 64K → 128K → 256K → 512K (`KV_TIER_START` 16'384, doubling, ceiling 524'288;
6'144 B/token bf16, 3'120 q8/fp8). Sizes per slot, bf16: tier = 100.7 / 201.3 / 402.7 /
805.3 / 1'610.6 / 3'221.2 MiB; a rung's delta = the previous tier's bytes. Let R be the
reserve, F0 the free bytes measured at the gate, P the pool bytes before, N the new tier's
whole allocation. At startup the pool was sized subtracting R, and R is **not an allocation**
— nothing occupies it — so F0 ≥ R + leftover (leftover < one expert). Four roads:

1. **No growth** (`pos + need <= kv_tier_`, or past `kv_capacity` → the request errors):
   no memory touched, free stays ≥ R.
2. **Normal growth** (N ≤ F0): the new buffers are allocated first (transiently free dips to
   F0 − N, **below R** for the milliseconds of the copy), then the old pool and KV planes are
   freed and the pool is rebuilt at `(P − delta) / expert_bytes` floored to whole experts.
   End state: free = F0 + P − delta − rebuilt ≥ F0 ≥ R. **The pool gives way by the size of
   the growth; the reserve survives.**
3. **Release-and-retry road** (the first alloc fails, N > F0): `plan_kv_growth` only writes
   the report line (the trigger is the failed allocation itself, hpp:148-151); the pool is
   released whole (the pinned host store keeps every expert's bytes), the alloc is retried and
   succeeds (F0 + P − N > 0 in every realistic case), then the same rebuild at (P − delta).
   End free ≥ R again. **The reserve survives**; meanwhile the pool is empty and misses stream
   from host RAM. With R = 512 (default) the 64K→128K crossing (N = 805 MiB) takes this road;
   with R = 2048 everything to 256K (N = 1'611 MiB) stays in the normal road and only
   256K→512K (N = 3'221 MiB) takes it.
4. **Still-short road** (the retry after the release also fails): `unwind_new_buffers()`
   (`c3_gpu_engine.cu:2975`) gives the new buffers' bytes back FIRST, then `rebuild_pool`
   (:2986) starts at the OLD pool size, in memory that was freed a moment before — it lands on
   its first try and the end free is F0 again, **the reserve whole**. The loop only shrinks
   when another program took memory in between, and then that program is using exactly the
   memory the reserve was meant for. So no road ends below the reserve on the engine's own
   account. (Correction from the design review — the first draft read `rebuild_pool` without
   the unwind and claimed a gap up to R - one expert.) The same-out roads at the copy/sync
   failures (:3062-3080) unwind and rebuild the same way.

**Owner's answer (2026-12-24): no change to `ensure_kv_capacity_` or `rebuild_pool`.** The
growth-dip sentence for docs/CASCADE3.md: while the conversation's memory grows, the engine
needs the old and the new room for a moment, so the free memory can dip below the reserve
until the copy is done.

## Point 3 — covered above (the too-big check) and at the plan level

Through `plan_c3_memory`, a reserve at the card's size or above yields budget 0, `vram_fits`
false, resident 0 — the plan **prints** (no crash), and the serve would refuse at the check.

## Point 4 — Metal

`run_serve_metal` (:5476) already folds the no-op flags into one line. Extend the condition
with `|| a.vram_reserve_mib >= 0` and the message to name the reserve:
`"gpu: --expert-cache-mb, --vram-experts-mb and --vram-reserve-mib do nothing on metal (the page cache is the expert cache and the Metal engine keeps no VRAM reserve)"`.
Nothing under `engine/src/cascade3/metal/` is touched (the sandbox cannot build it; the
reviewer builds with `-DSTRATA_CASCADE3_METAL=ON`).

## Point 5 — an older engine (the gate; the reviewer's Q1 answer)

Ask the **program itself**, not the component manifest: two engines can sit side by side
(0.1.90.1 and 0.1.93.1 on the test PC), and "the newest installed" is then not the one this
config starts. No change to `cascade3_family.py`. In `cascade3_kind.py`, one small function in
the shape of `hy4_kind.probe()`:

- run `<exe> --version` (no card, no model needed) with the config's `lib_dirs` on the library
  path and `strata_control.childenv.quiet_crash_env`, a 10 s limit, the answer remembered per
  program file (path, mtime, size) in a module cache like hy4's `_PROBES`;
- the answer is `strata-cascade3 0.1.93.1`; parse the second word and compare with
  `strata_control.engine_component._version_key`;
- take `exe` from the argument, else `cfg["exe"]`;
- no answer, another name, a time-out: treat as an engine that does not know the option;
- ask ONLY when the option is in the args — a config without it never spawns the probe;
- the minimum is `"0.1.93.3"` (the version that adds the flag); a probe answer at or above it
  keeps the pair, anything else drops it;
- the drop and the note stay as designed: one line via `print(f"[strata] {VRAM_RESERVE_NOTE}",
  flush=True)` when `announce`, the way `hy4_kind`'s NO_DRAFTER_NOTE prints.

Tests fake `subprocess.run`: "strata-cascade3 0.1.93.3" keeps the pair; "0.1.93.1" and a
raised `subprocess.TimeoutExpired` drop it with the note; a config without the option calls
the probe never. The first version that knows the option is 0.1.93.3 — older released engines
(0.1.93.1, 0.1.93.2) drop it; a locally built engine at 0.1.93.3 or newer keeps it, so the
coordinator's live checks pass with no manifest anywhere.

## Version and docs

- `kC3EngineVersion` → `"0.1.93.3"` (the INFO `engine=` and `--version` follow it; the release
  script cross-checks the two).
- `docs/FORK.md` line 55: "the fork's own `strata-cascade3` is 0.1.93.3 on main (0.1.93.1 in
  the release `v0.2.41-mbp.rtx.1`)".
- `docs/CASCADE3.md`: a short new section after "Serving it: quantized + elastic KV" — what
  the option does, the default 512, that `--plan` and the pool size with it, the too-big
  sentence, the Metal line, and the Terminal note (the settings page's value is honored from
  engine 0.1.93.3; older engines start without it and one log line says so).

## Tests (each red before its change; the run recorded in the PR draft)

- **Plan arithmetic through the built binary** (new `c3_plan_reserve_test.cpp` + CMake entry,
  CPU build, no card, no weights — `--plan-only` needs none): run
  `strata-cascade3 --plan-only` vs `--plan-only --vram-reserve-mib 512` → byte-identical PLAN
  lines ("without the option nothing changes" and "512 is the default" in one comparison);
  `--vram-reserve-mib 0`, `2048`, and a card-sized number (`--vram-reserve-mib 20480` on the
  16 GiB plan default) → the lines' budget/resident counts equal the hand-computed numbers
  (Q4G32, 4.5/4.5 bpw, 1 slot: 512 → budget 16'642'998'272, 2592 resident; 0 → 2687 resident,
  95 more; 2048 → 2305 resident, 287 fewer; ≥ card → budget 0, "no-fit", 0 resident). Red
  today: every run exits 2 with "unknown argument".
- **Parsing** (extend `c3_die_stderr_test.cpp`, which runs the built binary and checks
  stderr): missing value, `-5`, `word` — each pins the NEW message's exact phrase
  ("needs a value" / "a whole number of MiB, 0 or more" / "is not an integer"), so the old
  "unknown argument" text cannot satisfy it.
- **`cascade3_kind`** (new class in `terminal/serve/test_cascade3_kind.py`, faking
  `subprocess.run`): engine "0.1.93.3" (or newer) → the flag stays; "0.1.93.1" → the pair goes
  (first, middle, last, inline `--vram-reserve-mib=2048`, twice) and the note prints once
  (captured stdout); a probe that times out / returns nothing → the pair goes too; a config
  without the option → the probe is asked never (subprocess.run must not be called). Red
  today: the flag is kept in every case.
- **Engine-side too-big / growth roads**: not unit-testable without a card and weights — the
  CPU ctest cannot reach `compute_resident_slots`; the coordinator verifies on the real 16 GB
  card (one `--vram-reserve-mib 20000` refusal, and one 2048 start's PLAN-vs-pool agreement).
  The Docker CUDA compile covers syntax; the reviewer's Metal build covers the Metal line.

## Notes for the next agent (learnings)

- `plan_line()` prints for BOTH `--plan-only` and every serve backend — feeding
  `in.vram_reserve_bytes` there is the single point where `--plan` and the serve agree.
- The reserve is arithmetic, never an allocation: nothing on the card "holds" it, so the
  growth's transient allocations can sit inside it; only the re-pool sizes decide whether the
  promise holds at rest.
- `--vram-experts-mb 0` is the existing "empty pool" state with per-GEN error notes; do not
  conflate it with the reserve's too-big refusal.
- Upstream commits of the same class: `92c0ac50f` (nemochonk reserve on KV growth, #10711),
  `3cc251b85` (ncx reserve double-subtract). Read them before changing the growth road.
- The commit hook demands `feat|fix|test|...(<scope>): subject`; `| tail` hides its refusal —
  check the exit code.
