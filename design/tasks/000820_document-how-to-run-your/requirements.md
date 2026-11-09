# Requirements: Run Your Own Strata Fork (launch, update, signed releases)

## Background

The fork (kingdonb/Strata; upstream Niko1221/Strata) is used day to day through the Terminal: `strata launch`
sets up a model and serves it, `strata update` is the one step that downloads and installs engines and Control.
Both commands still carry **upstream's** release address and **upstream's** signature keys, inherited from the
0.2.0 base: `strata update` without `--feed` would happily verify and install an **upstream** engine over this
fork's engine (FORK.md already says "do not use it on this fork"; the fork's update story was left as a pending
decision). The user asked: how do we run **our own fork** through `strata launch` / `strata update` — and if
that includes making signed releases, document the whole thing, without skimping.

This is a **documentation task**: one new runbook in the repo plus a pointer from FORK.md. No behavior change,
no code change (the feed/key flip is itself documented as a deliberate, sequenced step, not done in this task).

## User stories

### US1 — I can see where every byte comes from
As a fork owner, when I run `strata launch` or `strata update`, I want the doc to tell me exactly where the
engine, Control, the app and models come from and which override wins, so that nothing surprises me.

**Acceptance criteria**
- The doc gives the feed-source precedence in one table: `--feed` flag → `STRATA_UPDATE_FEED` → the feed
  remembered from the last update → the built-in default (currently upstream's).
- The doc names the two trust sources: `strata_control/update_keys.json` (built-in keys, currently upstream's
  key id `5d1bc23abbeffd0d`) and `STRATA_UPDATE_TRUSTED_KEYS` (extra keys for a test setup).
- The doc states plainly: on this fork **today**, a bare `strata update` trusts and would install upstream
  releases; until the fork's own keys are committed, always pass `--feed`/`STRATA_UPDATE_FEED` or skip updates.

### US2 — I can run the fork from my own build with no releases at all
As a fork owner building from source, I want a documented "no releases" path (the fork's current reality), so
that `strata launch` works against my locally built Metal engine and I never need the feed.

**Acceptance criteria**
- The doc shows: building the Metal engine (`metal/`, cmake), packaging it into the per-user component folder
  with `packaging/package_engine.py` (`--backend metal`, a descriptive `--arch` tag such as `apple-gpu`),
  and verifying it (`package_engine.py --verify`, `strata components engine`, `strata doctor`).
- The doc shows running the Terminal from a checkout (`python strata.py launch …`), with `--model-path` for
  files already on disk and `STRATA_NO_ACQUIRE` semantics explained.
- The doc explains what `strata update` does at this level (a local test feed via
  `packaging/make_local_feed.py` + `STRATA_UPDATE_TRUSTED_KEYS`, or "don't run it"), and that
  `strata components rollback` still applies.

### US3 — I can make a signed release of my fork, end to end
As a fork owner, I want the complete signed-release runbook — keys, packages, feed, hosting, verification — so
that `install.sh`, `strata launch` and `strata update` on a user's Mac fetch **my** fork's software, signature
checked, with no upstream address left behind.

**Acceptance criteria**
- The doc walks the whole path in order, with copy-pasteable commands: keygen (feed Ed25519 key via
  `packaging/feed_tool.py keygen`, Tauri minisign key via `npx tauri signer generate`) on an offline machine
  outside git; the **first signed release commit** that swaps upstream's keys/addresses for the fork's (the
  exact file list is in design.md); building the Terminal archive (`packaging/package_terminal.py`, built on
  the target OS), the engine package (`package_engine.py` → `feed_tool sign-package` → `pack-engine
  --url-prefix ""`), the Control package (`feed_tool pack-control`), optionally the desktop app (update
  bundle, `packaging/mac/sign-and-notarize.sh --updater-archive`, `tauri signer sign`,
  `feed_tool set-app-platform --target darwin-aarch64`); assembling and checking the feed
  (`feed_tool build-feed --sequence N`, `feed_tool verify-feed`); and uploading every asset **flat** to the
  fork's GitHub release published as *latest* (a pre-release 404s on `latest/download`).
- The doc lists the exact asset set a release must carry (feed + sig, install-manifest.txt, install.sh,
  install.ps1, engine archives, control archives, and — if the app ships — latest.json + the signed update
  installer), and repeats the rule that a hotfix release re-carries all of them.
- The doc covers the safety properties the machinery enforces and how to keep them: sequence numbers and the
  downgrade guard, `expires_at`, key rotation (old key signs the cutover release, new key signs the next),
  what losing a key costs, and that tester keys never go into `update_keys.json`.
- The doc names what the fork's feed honestly ships **today** (Metal engine for macos-arm64, Terminal
  packages, optionally the Mac app) and what a PC of another make sees ("no engine for this PC" — exit 0,
  by design, never an upstream download).

### US4 — A second person can install my fork the same way users install upstream
As a user of the fork, I want the doc to show the install-and-start path against the fork's release folder, so
that the one-line installer, `strata launch`'s first-run engine fetch and `strata update` all work against the
fork and verify against the fork's key.

**Acceptance criteria**
- The doc shows `STRATA_FEED=<fork release folder> sh install.sh` and what the installer does (fetch archive
  from install-manifest.txt, SHA-256, unpack, `strata update --check` against the same feed, PATH).
- The doc shows the verification a release owner runs before publishing: `strata update --check` against the
  real release folder, one `strata launch` first-run engine fetch, and `feed_tool verify-feed`.

## Non-goals

- No code changes in this task: `DEFAULT_FEED`, `update_keys.json`, the installer addresses and the app
  updater endpoint are flipped **by the runbook's step**, in the commit that ships the fork's first signed
  release — not now (a flipped address with no feed behind it would 404 every install).
- No CI release pipeline for the fork (upstream has none either; packaging/README.md says every recipe is run
  by hand).
- No new engine packages, no CUDA/HIP/SYCL support, no model-catalog changes.
- No changes to upstream's docs that describe upstream's release process (packaging/UPDATES.md stays as it is;
  the fork doc links to it instead of duplicating the machinery internals).

## Open Questions

1. **Scope of the flip, when it comes:** when the first signed release ships, should the desktop app's updater
   (`apps/desktop/src-tauri/tauri.conf.json` endpoints + pubkey, `apps/host/server/updates.mjs`) also flip to
   the fork in the same commit (recommended: yes — it makes the app's Update button fail honestly with
   "no releases" instead of offering upstream's installers), or does the fork want to keep the app updater
   parked at upstream indefinitely?
2. **Platforms in the fork's feed:** Terminal (Control) packages for `macos-arm64` only, or also
   `linux-x86_64` (install.sh supports both and the fork's host suite runs on Linux)? The engine is Metal /
   macos-arm64 regardless.
3. **Fork identity in examples:** use `kingdonb/Strata` literally in command examples (FORK.md names it), or
   keep a `<your-fork>` placeholder so the doc doubles as a guide for any fork?
4. **Desktop app releases at all:** does the fork intend to ship signed, notarized Mac app releases
   (`sign-and-notarize.sh` needs the Developer ID certificate), or Terminal + engine only for now? The runbook
   includes the app as an optional section either way.
