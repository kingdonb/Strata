# Design: Run Your Own Strata Fork (launch, update, signed releases)

## Approach

One new document, `docs/FORK_RUN.md` ("Run your own fork: launch, update and signed releases"), written in the
repo's docs style (plain words, short sentences, non-technical reader first, no claim without a check), plus a
two-line edit in `docs/FORK.md` replacing the "pending standalone decision" sentence with a link to it. That is
the whole implementation. Everything the runbook needs already exists in the tree and is verified below; the
doc's job is to string it together in the fork's context, where every default still points at upstream.

## Verified findings (what the implementer must not re-discover)

### Where the machinery lives (fork's tree, 0.2.0 base — all present)

| Piece | File | Role |
| --- | --- | --- |
| Feed model + engine selection | `strata_control/feed.py` | parses `strata-feed.json`, `select_engine(packages, hardware)` |
| Ed25519 signing/verification | `strata_control/signing.py` | feed + component signatures, minisign for the app installer |
| The updater itself | `strata_control/updater.py` | download → verify → test-start → switch; `detect_hardware()`; rollback |
| `strata update` command | `strata_cli/update_cmd.py` | flags, feed-source precedence, exit codes |
| `strata launch` engine step | `strata_cli/launch/runner.py` `ensure_engine` (L540) | installed check → else shells out to `strata update --no-control --feed …` |
| Release-side tool | `packaging/feed_tool.py` | `keygen`, `sign-package`, `pack-engine`, `pack-control`, `set-app-platform`, `build-feed`, `verify-feed` |
| Test feed builder | `packaging/make_local_feed.py` | local signed feed + `test-trust.json` + installers with the feed's address baked in |
| One-line installers | `packaging/install.sh`, `install.ps1` | know `linux-x86_64` and `macos-arm64` / `windows-x86_64`; `STRATA_FEED` override |
| Engine packager | `packaging/package_engine.py` | build folder → component package (manifest schema 2, per-file hashes) |
| Terminal packager | `packaging/package_terminal.py` | self-contained archive (pinned CPython 3.12.15 + locked wheels); must build on the target OS |
| Machine reference | `packaging/UPDATES.md`, `packaging/README.md`, `packaging/ENGINE-COMPONENT.md` | the upstream release process this runbook adapts |

### The rules the doc must state correctly

- **Feed source precedence** (`update_cmd._feed_source`): `--feed` flag → `STRATA_UPDATE_FEED` env → the feed
  remembered from the last accepted update (`state.json` `feed.source`) → `DEFAULT_FEED`
  (`https://github.com/Niko1221/Strata/releases/latest/download/strata-feed.json`, L25).
- **Trust**: only keys in `strata_control/update_keys.json` (today: upstream feed key id `5d1bc23abbeffd0d` and
  upstream's `app_minisign_public`) plus `STRATA_UPDATE_TRUSTED_KEYS` (a file of extra public keys; the CLI
  announces when it is in effect). A build with an empty `update_keys.json` refuses every feed.
- **`strata launch` never downloads on its own**: the engine arrives through the same signed-feed machinery as
  `strata update` (`ensure_engine` runs `strata update --no-control`); under `STRATA_NO_ACQUIRE` the update is
  refused (exit 5). No engine for this PC is a plain warning + exit 0, never a refusal to download the model.
- **Engine resolution at start** (`engine_component.py`): components folder is `STRATA_COMPONENTS_DIR`, else
  `%LOCALAPPDATA%\Strata\components` (Windows) else `$XDG_DATA_HOME/strata/components`
  (default `~/.local/share/strata/components`); picks platform + backend (macOS → `metal` automatically;
  `STRATA_ENGINE_BACKEND` overrides), newest version wins; every file hash-checked at start.
- **Metal packages**: `BACKEND_MATRIX` commits `metal` to `macos-arm64` only; `archs` is a descriptive tag for
  non-CUDA/HIP backends (ENGINE-COMPONENT.md: e.g. `apple-gpu`) and is **required** for every non-`cpu`
  backend. `min_driver`/CUDA-arch checks simply don't apply to Metal.
- **Exit codes** worth quoting: 0 done/nothing to do, 5 refused (signature, hash, downgrade, no trusted key,
  acquiring forbidden), 6 failed with old version still in use, 7 an engine is serving, 130 stopped.
- **Hosting contract**: assets are **flat** in a GitHub release; packages are packed with `--url-prefix ""`;
  the release must be published as *latest* (a pre-release is invisible to `releases/latest/download`); a
  hotfix release must re-carry every asset, because `latest` points at only one release.
- **Model downloads are fork-agnostic**: models come through `setup.py` control mode (HuggingFace) or the
  user's own files (`--model-path`); no fork work needed there — say so once so nobody looks for a fork model
  feed.

### The flip list (upstream addresses/keys → fork), for the first-signed-release commit

Verified by grep across the tree (functional surface only; README translations and `.github` templates are
fork-specific already or intentionally skipped):

| File | Today | Becomes |
| --- | --- | --- |
| `strata_control/update_keys.json` | upstream feed key `5d1bc23abbeffd0d` + upstream app minisign | fork's feed key + fork's app minisign |
| `strata_cli/update_cmd.py` L25 | `DEFAULT_FEED` = `github.com/Niko1221/Strata/releases/latest/download/strata-feed.json` | fork's release folder |
| `packaging/install.sh` (L10, L16, L26) | header line, `<feed>` comment, `FEED=` default | fork's release folder |
| `packaging/install.ps1` (L3, L16, L26) | same | fork's release folder |
| `packaging/make_local_feed.py` L33 | `RELEASE_FEED` baked into local feeds' installers | fork's release folder |
| `packaging/feed_tool.py` L358 | `set-app-platform` default asset URL | fork's release folder |
| `apps/desktop/src-tauri/tauri.conf.json` L67–70 | upstream minisign pubkey + upstream `latest.json` endpoint | fork's pubkey + fork's `latest.json` |
| `apps/host/server/updates.mjs` L3–4 | upstream GitHub API releases list | fork's (honest "no releases" until the fork ships an app) |
| `apps/host/server/bundled-engine.mjs` L66 | `RELEASES_URL` in the wrong-make notice | fork's releases page |
| `strata_control/engine_component.py` L847 | `RELEASES_URL` in the no-engine guidance | fork's releases page |
| `serve/server.py` (5 places), `strata_cli/launch/catalog.py` L149 | upstream issue-report URLs | fork's issues (cosmetic, optional) |
| `setup.py` L219–224, `update.sh` L57 | upstream prebuilt/source URLs | N/A for the fork (source-installer machinery is skipped) — note it, don't flip it |
| `docs/FORK.md`, `AGENTS.md`, `docs/AI_SETUP.md`, `docs/TERMINAL_LAUNCH.md` | upstream install one-liners | fork's install one-liners where they describe *the fork* |

The host's tests pin some of these (`apps/host/tests/updates.test.mjs`, `bundled-engine.test.mjs`,
`tests/terminal/test_launch_install.py::test_the_built_in_address_is_the_default_feed`) — the runbook's flip
step must list them as the things to update in the same commit.

## The runbook's outline (docs/FORK_RUN.md)

1. **Who this is for** — one paragraph: you fork Strata, you use `strata launch`/`strata update`, here is what
   each touches and how to make them yours. Link FORK.md for provenance and the sync method.
2. **Where software comes from (read this first)** — the precedence/trust tables above, condensed for users;
   the fork-today warning (bare `strata update` trusts upstream); the model-download paragraph.
3. **Level 1 — run it from your build, no releases** — build the Metal engine; `package_engine.py --src
   build-metal --backend metal --arch apple-gpu --version 0.1.45.3-metal --out <components>/engine`; `--verify`;
   run from a checkout (`python strata.py launch …`, `--model-path`); `STRATA_NO_ACQUIRE`, `doctor`; updates via
   a local test feed (`make_local_feed.py`, loopback `python -m http.server`, `STRATA_UPDATE_TRUSTED_KEYS`) or
   not at all; `strata components rollback`.
4. **Level 2 — your own signed releases (the whole hog)**:
   1. Decide what you ship (fork target matrix today: Metal engine `macos-arm64`; Terminal `macos-arm64` and
      optionally `linux-x86_64`; app optional). State the honest limits: run by hand, no CI, Windows code
      signing not configured, Mac notarization needs the Developer ID.
   2. Make the keys (once, offline machine, outside git): `feed_tool keygen`, `npx tauri signer generate`;
      backups; what each key signs; what losing it costs.
   3. The first-signed-release commit: the flip list above (code addresses + `update_keys.json` +
      `tauri.conf.json` + the pinned tests), with the reasoning that the flip and the release must land
      together so `strata update` is never pointed at a 404.
   4. Build and sign: Terminal archive per platform on that platform (`package_terminal.py`,
      `smoke_terminal.py`); engine package → `sign-package` → `pack-engine --url-prefix ""`; `pack-control`
      (`tar.gz`; `zip` only for windows-x86_64); optional app path (update bundle, Mac
      `sign-and-notarize.sh --updater-archive`, `tauri signer sign` on the release PC,
      `set-app-platform --target darwin-aarch64` — the signature is checked against `tauri.conf.json`'s
      pubkey over the exact bytes, so a stale signature stops the release).
   5. Assemble and check the feed: `build-feed --sequence N --expires-days 365 …` → `verify-feed`;
      what the sequence/downgrade guard and `expires_at` mean.
   6. Publish: the flat asset list; GitHub release published as latest (not pre-release);
      `install-manifest.txt` and which platforms it covers; `STRATA_FEED`-tested install.
   7. Prove it before telling anyone: `verify-feed`, `strata update --check` against the real URL, one
      `strata launch` first-run fetch on a clean components dir, `--app` check if the app ships.
   8. Living with it: hotfix releases re-carry all assets; key rotation runbook (both keys, old signs the
      cutover release); `strata components rollback`; presets re-check note.
5. **Testing without hosting anything** — `make_local_feed.py` + loopback server; the trust env vars
   (`STRATA_UPDATE_TRUSTED_KEYS`, `STRATA_INSTALL_TEST_TRUST`); the suites that cover this ground
   (`tests/terminal/test_update_feed.py`, `test_updater.py`, `test_launch_install.py`,
   `test_release_matrix.py`).

## Key decisions

- **Docs-only task.** The flip without a published feed would break installs (404); the flip with the release
  is one atomic step the runbook documents. Matches FORK.md's "revisit when the fork ships releases" line.
- **New file, not a FORK.md section.** FORK.md is the provenance/sync ledger; the runbook is operational and
  long. FORK.md gets a link plus one corrected sentence (the "pending decision" line resolves to this doc).
- **Link, don't copy, `packaging/UPDATES.md`.** The machinery reference already exists and upstream maintains
  it; the fork doc carries the fork-specific deltas (which packages exist, whose keys, which addresses, the
  Mac-first command order) and cites UPDATES.md for internals. Divergence risk beats duplication cost.
- **Mac-first command order.** The fork's only engine is Metal and builds on the Mac; upstream's release order
  (Windows release PC first) is inverted where it matters, and every command shown is the fork's.
- **`--arch apple-gpu` for Metal packages**, per ENGINE-COMPONENT.md ("SYCL and Metal: a descriptive tag") —
  not a guess; called out so the implementer doesn't invent an sm_/gfx tag.

## Constraints and gotchas for the implementer

- Verify every command and env var name against the code before writing it (the greps above are the index).
  Doc claims without a check are a CONTRIBUTING.md violation.
- The fork skips upstream's `setup.py`/`packaging` **changes**, but the fork's tree *has* the 0.2.0-era
  `packaging/` — the runbook works from the fork's tree as-is; do not pull newer upstream tooling for it.
- `install.sh` knows only `linux-x86_64` and `macos-arm64`; a Control package for another platform is silently
  left out of `install-manifest.txt` (build-feed prints the note).
- The Terminal version passed to `pack-control` is the fork's Terminal version line (what `strata --version`
  reports), not the app version (0.2.0-beta) — UPDATES.md L135 explains why.
- Docs style: short sentences, plain words, measured numbers only with what they were measured on. This doc
  states procedures, not performance claims, so the rule mostly means: no "fast/safe" adjectives without the
  mechanism that makes them true.
