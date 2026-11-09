# Implementation Tasks: Run Your Own Strata Fork (launch, update, signed releases)

- [~] Write `docs/FORK_RUN.md` sections 1–2: audience paragraph, feed-source precedence table, trust table,
      and the fork-today warning (bare `strata update` trusts upstream key `5d1bc23abbeffd0d`; use
      `--feed`/`STRATA_UPDATE_FEED` until the fork's keys land); model downloads are fork-agnostic note.
- [ ] Write section 3 (Level 1 — run from your build): Metal engine build command, `packaging/package_engine.py`
      packaging into the components folder with `--backend metal --arch apple-gpu`, `--verify`,
      `python strata.py launch …` from a checkout, `--model-path`, `STRATA_NO_ACQUIRE`, `doctor`,
      local test feed via `packaging/make_local_feed.py` + `STRATA_UPDATE_TRUSTED_KEYS`, `components rollback`.
- [ ] Write section 4 (Level 2 — signed releases): target matrix, keygen (`feed_tool keygen`,
      `tauri signer generate`) on an offline machine, the first-signed-release commit with the full flip list
      from design.md (code addresses, `update_keys.json`, `tauri.conf.json`, pinned tests), build-and-sign
      command sequence for Terminal/engine/Control and the optional Mac app
      (`sign-and-notarize.sh --updater-archive`, `tauri signer sign`, `set-app-platform --target darwin-aarch64`),
      `build-feed` + `verify-feed`, flat-asset upload list published as latest.
- [ ] Write section 5 (verification and living with it): `strata update --check` against the real release,
      one clean `strata launch` first-run engine fetch, hotfix rule (re-carry all assets), key rotation,
      downgrade guard/`expires_at`, exit codes; plus the testing-without-hosting section (loopback feed,
      trust env vars, the four test files).
- [ ] Check every command, flag, env var and file path in the doc against the code (grep index in design.md);
      fix anything that does not match; keep sentences short and plain (docs style in `AGENTS.md`).
- [ ] Update `docs/FORK.md`: replace the "standalone decision on the fork's update story is pending" sentence
      with a pointer to `docs/FORK_RUN.md`; keep the sync tables untouched.
- [ ] Final pass: no code files changed; `git diff --stat` shows only `docs/FORK_RUN.md` (new) and
      `docs/FORK.md`; link-check internal doc references.
