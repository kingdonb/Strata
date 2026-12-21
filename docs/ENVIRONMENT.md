# Sandbox and environment facts

Written for the agents who work on this fork in a Helix sandbox. One section per fact, so a new
ticket stops rediscovering the terrain. Every entry carries a **status** and a **source**:

- `verified` — the check was run in a sandbox and passed, on the date given.
- `reported` — the fact comes from a session or ticket record; the owning place is named (and, where
  it could not be confirmed from here, that is said).

Rule: this page never states more than its evidence. When you re-verify an entry, update its date
and note what you ran. When a fact moves (a version floor, a reachable host), fix it here in the
same PR that discovers the change.

## Python — no pip, no ensurepip on the system interpreter

The sandbox's system `python3` is **3.13 with no pip and no ensurepip** (`python3 -m pip` and
`python3 -m ensurepip` both fail: "No module named …"). A working pip comes from bootstrapping into
a venv:

```sh
python3 -m venv --without-pip .venv
curl -fsSL https://bootstrap.pypa.io/get-pip.py -o .scratch/get-pip.py
.venv/bin/python .scratch/get-pip.py --quiet
```

Runtime deps come from `requirements.txt` (pinned); build deps (cmake, ninja) from
`requirements-build.txt`, only when a local compile needs them. `scripts/sandbox_setup.sh` runs this
whole sequence for you.

- Status: **verified** 2026-10-25 (3.13.7, both modules absent; the bootstrap produced pip 26.2.2).
- Source: probe on this repo; first recorded in helix-specs `design/tasks/000709_upstream-ci-bundled/design.md`.

## `/tmp` — treat as scratch that may vanish

The week's session records say `/tmp` is **ephemeral across terminal invocations** in these sandboxes.
A probe on 2026-10-25 in this sandbox found `/tmp` persisting across two terminal invocations, so the
behavior is not universal — but the standing rule costs nothing to honor:

**Scratch lives under the project directory and is deleted after use.** Nothing long-lived goes in
`/tmp` (test reports, venvs, fetched artifacts).

- Status: **reported** (helix-specs `design/tasks/000709_upstream-ci-bundled/design.md`), with the
  2026-10-25 counter-observation above.
- Source: session records; this page's scripts follow the rule regardless.

## Node — ≥ 24.12.0 for `apps/host`

Sandboxes carry Node ≥ 24.12. Verified today: `node v24.22.0`, `npm 11.19.1`. The floor is not
conventional — `apps/host/package.json` declares `"engines": { "node": ">=24.12.0" }`. Verify the
version, don't assume it; npm warns (and some tooling refuses) below the floor.

- Status: **verified** 2026-10-25 (`node --version` → v24.22.0 ≥ the engines floor).
- Source: `apps/host/package.json`; probe on this repo.

## `SQLX_OFFLINE=true` for worker builds

Where a ticket builds the Rust worker that uses sqlx, set `SQLX_OFFLINE=true` — the prepared query
metadata lives in the repo's `.sqlx/` directory, so builds need no live database.

- Status: **reported** — the owning repo is not this one; `sqlx` appears nowhere in the Strata or
  mecris trees (checked 2026-10-25). The fact comes from the week's session records; confirm the
  owning repo and the exact crate set on the ticket that needs it.
- Source: task 000687's charter (the owner's re-scope note, 2026-10-25).

## `wit-bindgen` — the CLI is a different crate

`cargo install wit-bindgen` installs the **library** crate — the command-line generator is a
separate crate, `wit-bindgen-cli`. If a Makefile (or a doc) says `cargo install wit-bindgen` and the
next step calls `wit-bindgen …` and fails with "command not found", that is why.

- Status: **reported** — no `cargo install wit-bindgen` line exists in the Strata or mecris trees
  (checked 2026-10-25); the gotcha was hit in a session whose repo is not reachable from here.
  Confirm the exact Makefile/target on the ticket that needs it.
- Source: task 000687's charter (the owner's re-scope note, 2026-10-25).

## GitHub — reachable from sandboxes; Actions logs need a token

`api.github.com` and `raw.githubusercontent.com` are reachable from the sandboxes (both returned 200
on 2026-10-25). Two rules:

- **Reading the repo, releases and metadata anonymously works.** Tags, file contents, workflow runs
  and job listings are all public reads.
- **Downloading Actions job logs 403s without a token.** Anonymous `GET …/actions/jobs/<id>/logs`
  returns `403 Must have admin rights to Repository.` (probed 2026-10-25, run 40213677056, job
  121230110062). For log diagnosis use the token recipe below.

### The token recipe (CI-log diagnosis without the owner)

The project's Helix secret `GITHUB_TOKEN` is a **fine-grained personal access token with Actions:
read and Metadata: read — nothing else** (no write scope; the optional Issues/PR-read extension is
an owner decision, tracked as an open question in ticket 000687). The operator creates and stores
it with the Helix CLI — values are write-only, listings return names only:

```sh
helix secret create -n GITHUB_TOKEN -v github_pat_… -p prj_01m4vp6ttsaertqw6zed8ew8vm
```

A project-scoped secret is injected into this project's spec-task sessions when the container is
created — adding it does not reach already-running sessions; the next session picks it up.

Diagnosing a red CI run, with plain curl (no `gh` in the sandboxes):

```sh
# 1. the failed run's jobs (public read; the run id comes from the PR's checks or the run URL)
curl -sS "https://api.github.com/repos/kingdonb/Strata/actions/runs/<run-id>/jobs"

# 2. the failing job's log (needs the token; follows one redirect)
curl -sSL -H "Authorization: Bearer $GITHUB_TOKEN" \
  "https://api.github.com/repos/kingdonb/Strata/actions/jobs/<job-id>/logs"

# 3. paste the failing section into the ticket record — the diagnosis lives with the ticket
```

- Status: **verified** 2026-10-25 (the reachability, the anonymous 403, and the token path — the
  first secret-backed fetch succeeded that day: run 40210736015's job list read, failing job
  121221201459's log fetched with the token, HTTP 200, the failure signature
  `test_the_portable_watcher_ends_the_child_when_the_server_is_killed` present in the log). The
  token stays read-only (Actions: read + Metadata: read) and expires ~90 days from 2026-10-25 —
  after that, log fetches 403 again until the operator rotates the secret.
- Source: probe on this repo; the lesson from the post-merge red diagnosed in
  helix-specs `design/tasks/000709_upstream-ci-bundled/`.

## `python -S` / `-I` — site-packages go invisible

Running Python with `-S` (or `-I`) skips the `site` machinery: pip-installed packages stay installed
but become invisible to imports and to `from importlib.util import find_spec`. Verified 2026-10-25
in a venv with pip installed: under `-S`, `find_spec('pip')` is `None`; without it, it is found.

**Never gate behavior on a package-visibility probe inside a site-less process** — the probe answers
"not installed" for packages that are installed. The CI lesson behind this: the smoke that runs under
`-S` must assert behavior (exit codes, output), not importability.

- Status: **verified** 2026-10-25.
- Source: helix-specs `design/tasks/000709_upstream-ci-bundled/design.md` (the bare-interpreter
  preflight work); probe on this repo.

## Public RPC endpoints — rate limits, rotation, backoff

Public RPC endpoints rate-limit aggressively. The rotation list and the backoff pattern are
documented in the **nocknock** repo (`urmanac/nocknock`) — cross-referenced here only; this fork has
no RPC traffic. When a ticket here touches anything RPC-shaped, read that repo's pattern first
instead of inventing a retry loop.

- Status: **reported** (external; noted for cross-reference in task 000687's charter).
- Source: `urmanac/nocknock`, per the charter note 2026-10-25.

## The sim pattern — host-verify kernel semantics without the M2

The standing way to verify Metal kernel **semantics** on a plain Linux sandbox (no macOS, no GPU):
the pure-C++ host sims in `metal/tests/`. They transcribe the kernels loop-for-loop and check the
arithmetic against reference code:

```sh
g++ -O2 -std=c++20 -I metal/src -I third_party/ggml \
  metal/src/ref_quant.cpp metal/tests/moe_sim.cpp -o .scratch/moe_sim && .scratch/moe_sim
```

Verified 2026-10-25 on this repo: builds clean with g++ 15 and prints `moe_sim: all stages OK
(55 checks)` in seconds. `metal/tests/q36_chunk_parity.cpp` is the same family (the M2's tests glob
builds it with the other parity programs).

What the sim covers and what it does not: **semantics** (routing, dequant, GEMV, the expert chain)
are host-verifiable; **runtime** (pipeline creation, dispatch behavior, tok/s) needs the M2 —
that line is the working agreement's, and this page only records it.

- Status: **verified** 2026-10-25.
- Source: `metal/tests/moe_sim.cpp` header; `docs/QWEN36_METAL.md` §11; probe on this repo.

## Helix GPU passthrough & CUDA Docker builds (Cascade-3)

Helix sandboxes for this project pass through a real **NVIDIA RTX 4000 SFF Ada** (20 GB VRAM, `sm_89`,
driver `590.48.01`, CUDA 13.1 driver API, PCIe Gen4 x8). The host image has **no `nvcc`** on `PATH`;
compile CUDA targets inside rootless Docker using `nvidia/cuda:13.0.2-devel-ubuntu24.04`:

```sh
docker run --rm -v "$PWD:/w" -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04 sh -c \
  'apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build >/dev/null && \
   cmake -S engine/src/cascade3 -B .scratch/build-c3cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CXX_FLAGS="-Wall -Wextra" && \
   cmake --build .scratch/build-c3cuda -j'
```

- Compile `sm_120` as well when verifying Blackwell (`chudmax` RTX 5060 Ti) release compatibility.
- **Utilization policy (owner, 2026-12-21):** use Helix GPUs for **development** (CUDA compile checks,
  synthetic/live parity checks, and at most one quick smoke run). Do **not** run multi-round benchmark
  sweeps or benchmark-only tickets on Helix credits — published benchmarks run on `chudmax`.
- Status: **verified** 2026-12-21 (PRs #131, #141, #142, #143, #144 compiled and parity-checked on
  RTX 4000 SFF Ada).

## Helix project guidelines, validation scope & shell gotchas

Project-wide rules are stored directly in Helix (`prj_01m4vp6ttsaertqw6zed8ew8vm`, `guidelines` v1,
updated 2026-12-21 via `helix api -X PUT /api/v1/projects/prj_01m4vp6ttsaertqw6zed8ew8vm` omitting
`startup_script`). Sandbox boot runs `tools/fork/sandbox_setup.sh --build-requirements` from `main`, so
updating that script updates every new sandbox without colliding with the `helix-specs` branch.

Key operational rules learned from Waves 1–3 (2026-12-21):

- **Skip `tools/check --only py-tests` on pure C++/CUDA `engine/src/cascade3/` PRs.** The Python test
  suite takes 10–13 minutes in sandboxes and has hung on lingering threads (seen on `001078`, `001081`,
  and `001088`). For C++/CUDA-only Cascade-3 work, run standalone CMake + CTest,
  `python3 tools/check_no_ggml.py --sources`, Docker CUDA compile, and a 1-shot GPU parity test.
- **Agent terminals run `/bin/sh` (`dash`), not `bash`.** Avoid bashisms like `time (...)` or `[[ ... ]]`
  (which syntax-error and can leave a stuck subshell); wrap bash syntax in `bash -lc '...'`.
- **Always bound concurrency and GPU test commands with `timeout`.** Use `timeout 30 ./test` (or
  `timeout 120` for full 19.5 GB pack loads) so a deadlock fails fast instead of idling a sandbox.
- **Thread-pool barrier rule:** never reuse a multi-state `phase_` enum across epochs (a fast worker can
  strand a slow worker from the previous pass or race across epochs). Use monotonic generation counters
  (`gen_`, `p1_done_`, `p2_done_`), keep every state store and `notify_all()` under the mutex, initialize
  worker-local `seen = 0` (resetting counters in `start()`), and stress-test 10× back-to-back (PR #145).
- **Task dependencies on Helix (`v2.12.25`):** Helix's spec-task schema has no native dependency-edge
  field yet (`GET /api/v1/spec-tasks/<id>`). Express dependencies with an explicit `Depends on: <spt_id>`
  header at the top of each task prompt plus structured `wave-N` / `needs-*` labels via
  `helix spectask label add`.
- **Helix PR merge workaround:** `helix spectask approve --implementation` returns HTTP 409 on
  proposal-gated repos; merge pushed `feature/*` branches via `env -u GITHUB_TOKEN gh pr create` +
  `gh pr merge --squash --delete-branch`, then `helix spectask move <id> done`.

- Status: **verified** 2026-12-21.
- Source: [chudmax-sessions/2026-12-21.md](chudmax-sessions/2026-12-21.md) and live Waves 1–3 runs.
