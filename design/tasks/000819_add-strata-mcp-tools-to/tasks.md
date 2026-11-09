# Implementation Tasks: Add Strata MCP Tools to the Strata Harness

- [~] `native-control.mjs`: add `strataToolSpec()` returning `{ found, spec: { command, args, cwd, env } } | { found: false }` — packaged branch (Control Python, `--root <install folder> --src <control dir>`, installer-mode env reduced to the harness-passable names) and dev branch (`resolvePython`, repo script path), `null`/not-found when the script or Python is missing
- [ ] `agent/tools-settings.mjs`: add `strata: { enabled: r.strata?.enabled !== false }` to normalize; accept a `strata` probe in `createAgentTools`; expose `strata: { enabled, found }` in `view()` and `strataEnabled` + `strataSpec` in `profileView()`; handle `update({ strata: { enabled } })`
- [ ] `agent/profile.mjs`: build the `mcp-strata` row (id `mcp-strata`, name `@deepseek-ai/dsh-mcp-client`, serverName `strata`, transport `stdio`) from `tools.strataSpec` when enabled, append to `ownRows`; when a model's own MCP server is named `strata`, keep ours and skip theirs through the existing `mcpSkipped` notice
- [ ] `server/index.mjs`: wire `strata: () => native.strataToolSpec()` into `createAgentTools` (native is constructed before agentTools)
- [ ] `agent/plugins/strata-gate.mjs`: add the `mcp__strata__` branch — no-ask reads (`strata_status`, `strata_models`, `strata_logs`, `strata_connect_info`), plan-only `strata_install` without `confirm`/`cancel`, asks for `strata_start`/`strata_stop`/`strata_benchmark`/`strata_install confirm|cancel` in Manual with plain reasons; Plan allows the reads and the plan-only install, denies the rest
- [ ] `src/components/SettingsTools.tsx`: add the "Strata engine" section (toggle, disabled with plain reason when not found, browser section as template)
- [ ] `src/locales/tools-*.json`: add the new strings to all 8 catalogs (en, zh, ja, de, es, ru, pt, ko) with identical slots
- [ ] `tests/agent-tools-settings.test.mjs`: settings round-trip (default on when found, off remembered), profile row present/absent by switch and by missing spec, gate decisions for every row of the table
- [ ] `tests/agent-strata-mcp.test.mjs` (skip-flagged, needs `STRATA_HARNESS_DIR`): run the rig with a fake `strata_mcp.py` as the row's command; assert the tools are offered, a read runs unasked in Manual, and `strata_install confirm:true` raises an approval card that deny blocks
- [ ] `agent/README.md`: document the Strata row and the gate table in the Tools section
- [ ] Run `npm test` in `apps/host` and `npm run typecheck`; fix anything the new strings or rows break
- [ ] Manual QA with a live engine (user-assisted): toggle on, ask status/logs in Manual (no ask), confirm `strata_start` asks and works, confirm Plan refuses `strata_stop`; record results in the PR
