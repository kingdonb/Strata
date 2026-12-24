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

Too-big check (requirements 5): in `compute_resident_slots`, after the `--prefill-chunk`
fallback picks the served chunk and **before** the `--vram-experts-mb` cap, recompute the
free-VRAM road for the served chunk and refuse when it holds no expert:

```cpp
if (slots_for(c3plan::c3_serve_scratch_bytes(prefill_chunk_serve_)) == 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf,
        "--vram-reserve-mib %s leaves no room for a routed expert: the card has %.0f MiB free "
        "after the trunk and one expert needs %.2f MiB; lower the reserve",
        vram_reserve_mib >= 0 ? std::to_string(vram_reserve_mib).c_str()
                              : "512 (the engine's default)",
        double(free_b) / (1024.0 * 1024.0), double(expert_bytes_) / (1024.0 * 1024.0));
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
4. **Still-short road** (the retry after the release also fails): `rebuild_pool`
   (`c3_gpu_engine.cu` ~:2986-2997) shrinks from the OLD pool size, one expert at a time,
   until a `cudaMalloc` succeeds — **the reserve is not in that loop**. The end free is
   `(F0 + P − N) mod expert_bytes` — less than one expert (≈5.35 MiB at Q4G32), i.e. the gap
   is up to R − one expert (≈507 MiB of the default 512). The request errors ("the growth
   failed; the pool is back at %zu slots, serving continues at tier %d") and serving continues
   at the old tier with the smaller pool. Reachable when N > F0 + P — an ask past free plus
   the whole pool, e.g. several slots growing at once to a big rung (8 slots × 512K bf16
   ≈ 24 GiB) or a card crowded by other programs. Rare, but real.

**Smallest fix proposed (not implemented in this ticket, per the owner's rule):** give the
growth the reserve — a `vram_reserve_bytes` field on `gpu::C3GpuConfig`, set from the resolved
reserve in `init_engine` — and floor the `rebuild_pool` shrink loop at `R / expert_bytes_`
slots: never re-pool below the reserve; if even that floor cannot be allocated, rebuild to 0
and say so in the note. Road 4 then ends with free ≥ R whenever a whole-expert reserve floor
fits. The same class of fix exists upstream: `92c0ac50f` ("nemochonk: preserve VRAM reserve on
elastic KV growth", #10711) threads `reserve_bytes` into the growth function and checks
free-vs-reserve around the dance — their VMM borrow mechanism does not fit Cascade-3's
malloc-pool shape, the floor idea is what carries.

## Point 3 — covered above (the too-big check) and at the plan level

Through `plan_c3_memory`, a reserve at the card's size or above yields budget 0, `vram_fits`
false, resident 0 — the plan **prints** (no crash), and the serve would refuse at the check.

## Point 4 — Metal

`run_serve_metal` (:5476) already folds the no-op flags into one line. Extend the condition
with `|| a.vram_reserve_mib >= 0` and the message to name the reserve:
`"gpu: --expert-cache-mb, --vram-experts-mb and --vram-reserve-mib do nothing on metal (the page cache is the expert cache and the Metal engine keeps no VRAM reserve)"`.
Nothing under `engine/src/cascade3/metal/` is touched (the sandbox cannot build it; the
reviewer builds with `-DSTRATA_CASCADE3_METAL=ON`).

## Point 5 — an older engine (the gate)

The family-canonical way of asking what an installed engine can do is a **version gate
against a minimum table** — `qwen4_family.py:611` keeps `ENGINE_FEATURE_MIN`, and
`installed_engine_version()` (:737) reads the newest installed engine component's version via
`shape_engine.installed(SHAPE)` (a manifest read, no subprocess; `_version_key`,
`engine_component.py:305`, compares four-part versions fine). `engine_has()` (:747) compares
and fails safe ("the released engines are the safe answer").

Proposed (mirroring that shape, ~18 lines in `terminal/strata_control/cascade3_family.py`):

```python
ENGINE_FEATURE_MIN = {"vram_reserve_mib": "0.1.93.3"}  # first strata-cascade3 that takes --vram-reserve-mib

def installed_engine_version(components=None) -> str | None: ...   # shape_engine.installed(SHAPE)[-1].version, never raises
def engine_has(feature: str, components=None) -> bool: ...         # _version_key compare, False when unreadable
```

and in `terminal/serve/cascade3_kind.py` `engine_args()` (which stops `del`-ing `announce`):

```python
VRAM_RESERVE_NOTE = ("Cascade-3: the saved GPU-memory-for-other-programs needs strata-cascade3 "
                     "0.1.93.3 or newer; this start leaves the engine's own 512 MiB free")
```

— drop the flag and its value (separate token, or one `--flag=value` word; first, middle,
last, twice) when `engine_has("vram_reserve_mib")` is false, and print the note via
`print(f"[strata] {VRAM_RESERVE_NOTE}", flush=True)` when `announce`, the way `hy4_kind`'s
NO_DRAFTER_NOTE prints. The gate is read only when the flag is present, so every other start
pays nothing. Known gap: with **no installed cascade3 component** (a dev binary served by a
custom path) no version is readable and the flag is dropped with the note — an Open Question
(probe `exe --version` as a fallback, or not).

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
- **`cascade3_kind`** (new class in `terminal/serve/test_cascade3_kind.py`, mocking
  `cascade3_family.installed_engine_version`): engine "0.1.93.3" (or newer) → the flag stays;
  "0.1.93.1" → the pair goes (first, middle, last, inline `--vram-reserve-mib=2048`, twice)
  and the note prints once (captured stdout); None → the pair goes too. Red today: the flag is
  kept in every case.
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
