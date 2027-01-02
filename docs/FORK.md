# About this fork (kingdonb/Strata)

This fork is upstream Strata plus a small set of additions. It publishes its own releases on kingdonb/Strata: a signed
update feed, the one-line installers and the Terminal (Control) packages, tagged `-mbp.rtx.N`. The engines are
upstream's, except `strata-cascade3` and, until upstream has the fork's parking fix, `strata-glimmer`, which the fork builds itself (see "Releasing from the fork").
A second train, tagged `-wolf.N`, is built and signed by a workflow when its tag is pushed, and its Terminal offers only
models of Western origin: [WOLF.md](WOLF.md).

Looking for something to take upstream? The [patch catalog](PATCHES.md) lists our fixes, each ready to apply to upstream's newest release, and
the ideas we have not cut into patches yet.

- Base: upstream **v0.2.49**, merged on 2027-01-01 (11 files in conflict, both sides kept unless said: `AGENTS.md`; `engine/src/glimmer/glimmer_engine.cu`, below; `terminal/serve/mcp.py`, upstream's tool routing beside the fork's shared servers; `terminal/serve/muse_dialect.py` and `muse_kind.py`, upstream's effort names and memory reserve beside the fork's parking by default; `terminal/serve/server.py`, upstream's tool call ids, its `strata_mcp` name for the round-limit note and its `loads_body` beside the fork's untrimmed thinking, remote engine and `/v1/mcp/call`; `terminal/serve/test_web_qwen4_cache_replay.js`; `terminal/strata_cli/launch/catalog.py`; `terminal/strata_cli/launch/runner.py`, where upstream's second config write goes through the fork's `write_private` too; `terminal/tests/terminal/test_netpolicy.py`, upstream's tests; `terminal/tools/strata_mcp.py`, upstream's wider model delete with the fork's names for other configs). It brings Control and engine source 0.1.101 with new packages for Muse Glimmer, Inkling 2 Mini, NemoChonk and Qwen4; the other packages are older ones carried on. Nothing under `engine/src/cascade3`, `engine/metal`, `tools/docker` or `.github/workflows` changed upstream. **Three fork fixes are retired,** because upstream has its own: a download's connection is kept per host and tunnel; a Glimmer checkpoint is cut where a later prompt leaves its chat (pull request 11759 there); and the live Glimmer chat is parked when a request shares only its opening (upstream's rule is the fork's condition in other words). **The fork still builds `strata-glimmer`,** now for two things: the order of parking and restoring, and the drafter's memory (the row in the table below). The page's three new languages (Arabic, Italian, Swedish) got the fork's four strings about a wrong key and a sign-in that ran out.
- Upstream **v0.2.48** was merged on 2026-12-31 (9 files in conflict, both sides kept in each: `AGENTS.md`; `docs/bench-results/README.md`, made again; `engine/metal/src/mtl_rt.mm`, upstream's memory reclaim for Qwen4 beside the Qwen3.6 engine's serial graphs; `terminal/data/settings-register.json`, upstream's file with the fork's 19 names; `terminal/serve/server.py`, upstream's constrained output and per-request LoRA beside the fork's remote engine, Cascade-3 and frozen-engine check; `terminal/serve/test_vision_workdir.py`; `terminal/strata_cli/launch/catalog.py`, `terminal/strata_cli/launch/runner.py` and `terminal/strata_control/shape_engine.py`, Cascade-3's lines and the trusted-key check beside upstream's). It brings Control and engine source 0.1.100: two matched NVIDIA cards work on one model at the same time (tensor parallelism, `TP=2`) for Qwen4 and NemoChonk, NemoChonk answers up to four requests at once on one NVIDIA card (`--parallel 2..4`), optional constrained JSON and tool-call output, and a LoRA for NemoChonk's output chosen per request. Nobody here has two matched cards, so the fork has not run `TP=2`. **New engine packages come for three models only:** Qwen4 (`strata-q4-lite`), NemoChonk and Hy4.1, all 0.1.100. Every other package in upstream's feed is the one of v0.2.47 or older. Nothing under `engine/src/glimmer` changed upstream, and upstream built no new Glimmer package, so the fork's `strata-glimmer` 0.1.99.1 and `strata-cascade3` 0.1.96.2 are carried as they were built for `v0.2.47-mbp.rtx.1`. **One fork fix is retired:** upstream repaired the picture reader's removed work folder its own way (#12005: the cache check leaves the folder missing, and the next read starts the reader again). The fork's mark (`dir_remade`) is gone; its two tests of a whole request stay beside upstream's test. **The settings register is upstream's again:** upstream now lists its own switches, so the entries the fork had added for them are dropped and only the fork's own 19 remain (Cascade-3 and the Qwen3.6 Metal engine). No workflow, no file in `terminal/data` besides the register and nothing under `tools/fork` changed upstream, and no model family is new. **The Wolf train's guards still stopped on four things,** and each got a ruling ([WOLF.md](WOLF.md)): the launcher has a new reader of the feed that names the `stable` channel (it says when no AMD engine is there), so the bake writes the train's channel in a fifth place; `tools/local_delta.py`, upstream's new planner for delta updates of a model file, opens addresses itself when started by hand, so it has a hook that asks the train's rule before every address; the launch guide's sentences about NemoChonk are written again, because the facts changed (`--kv bf16` is passed on and kept, `auto` lets the engine choose, and `--parallel` takes up to 4 on one NVIDIA card, without drafting and without parking chats); and three new guide lines that name other models' engines are reworded. One fork test got upstream's new `platform` field. No Wolf release is planned on this base before about 2027-01-06.
- Upstream **v0.2.47** was merged on 2026-12-30 (11 files in conflict, both sides kept in each: `AGENTS.md`; `docs/CAPABILITIES.md`, made again; three files of `engine/src/glimmer`; `terminal/serve/server.py`, upstream's `tool_choice: "none"` fix for NemoChonk beside the fork's remote engine and picture count; `terminal/serve/test_server.py`; `terminal/setup.py`, upstream's `--engram-quant` beside Cascade-3's `--kv-dtype`; `terminal/strata_cli/launch/runner.py`, `terminal/strata_control/shape_engine.py` and `terminal/tools/strata_mcp.py`, Cascade-3 and the fork's index of installed models beside upstream's lines). It brings Control and engine source 0.1.99. **Glimmer:** upstream rewrote its slot cache to make room before it copies a chat (#12260) and uses it for prompts with pictures too (#12314). The fork's parking fix is written again on top of that: the drafter's rows are an optional extra of `park()`, left out first when the budget is tight, and `prepare_cached_prefix` (pictures) now has the order of the text path. Upstream restores a checkpoint there before it parks the live chat, and the checkpoint overwrites the part of the memory the park reads. Nothing under `engine/src/cascade3` or `tools/fork` changed upstream. Nineteen new engine settings were missing from upstream's register and are added.
- Upstream **v0.2.46** was merged on 2026-12-29, the same day as v0.2.45 below (2 files in conflict, both sides kept in each: `AGENTS.md`; `terminal/serve/server.py`, upstream's engine shape and component reference on the service beside the fork's Cascade-3 family). It brings Control and engine source 0.1.98: fixes for AMD cards and for split GGUF files, a check that a new engine package's graphics libraries start, and a trial period for a newly installed model engine. The trial matters for the fork's own Glimmer engine: after an update the new `strata-glimmer` is on trial until it has answered one prompt longer than two prefill chunks (more than 4,096 tokens at Glimmer's chunk of 2,048); if it dies before that for another reason than a full memory, the server goes back to the engine that was installed before, pins it, and `strata update` does not install the failed version again without `--force`. Upstream's list of engines with a trial names its own seven; the fork's Cascade-3 engine is not on it and behaves as before. Nothing under `engine/src/glimmer`, `cascade3`, `inkling` or `tools/fork` changed upstream, so the fork's parking fix is the same code on the newer source, and its `strata-glimmer` becomes 0.1.98.1.
- Upstream **v0.2.45** was merged on 2026-12-29 (36 files in conflict, far more than any sync before: upstream redesigned the desktop app and wrote its own versions of several things the fork had). **The desktop app (`app/`) is upstream's as it is.** No fork release contains the app, and nobody here has run it, so the fork's two additions to it were not carried into the new design: the direct chat that asks before a connected tool runs, and the built-in Strata tools in the agent, with the Qwen3.6 labels of the app's model list. Their code is in Git up to `v0.2.44-mbp.rtx.2`; the server halves stay. Outside the app both sides are kept in each file; where upstream fixed what the fork had fixed, upstream's fix is taken (`netpolicy.py`, `download_source.py`, `versions.py`, the NemoChonk host test). `terminal/serve/server.py` has upstream's reasoning memory per thread with the fork's way of reading the thinking back, and the fork's remote engine beside upstream's `no_tools`. `terminal/data/settings-register.json` was made again from upstream's with the fork's entries. Upstream took the fork's Glimmer wrap-up text and kept a shorter one for when little room is left; the fork carries that now. Five fork tests were brought to upstream's new code (the tool-limit note is one more tool result, the page's new names). For the Wolf train: `terminal/data/qwen4-builds.json` is left out of a Wolf package, and three hooks follow upstream's changes (`hy4_gguf.build_meta`, `custom.find(family=)`, the tool server's note on long contexts). It brings engine source 0.1.97 and a host RAM slot cache for Muse Glimmer (`--slot-cache-mib`), upstream's own version of what the fork carried from draft 11421; the fork turns it on by default and adds one fix to it (the table below).
- Upstream **v0.2.44** was merged on 2026-12-25 (6 files in conflict: `AGENTS.md`; `terminal/strata_cli/launch/runner.py`, upstream's DeepSeek engine beside the fork's Cascade-3 engine; `terminal/strata_cli/launch/cmd.py`, only the fork's Qwen3.6 refusal on a Mac is left; upstream's version of `terminal/data/nemochonk-sources.json` and its two tests). It brings Control 0.1.96 and `strata-nemochonk` 0.1.96: chats kept in RAM, a request that ends with a message when the context memory cannot grow, drafting for requests with a temperature. Every other engine package is the one of v0.2.43. With it came nine fixes that are lined up for upstream (the last row of the table below). Upstream's two version tests still expected 0.2.43, and `docs/CAPABILITIES.md` was made again.
- Upstream **v0.2.43** was merged on the same day (7 files in conflict, both sides kept in each: `AGENTS.md`; `app/host/src/lib/native-catalog.ts`, the fork's Qwen3.6 labels beside upstream's new Hy4 labels; `terminal/serve/frontend.py`, Cascade-3's `truncate_history_thinking` beside upstream's new `preserved_thinking`; `terminal/serve/server_parts/http_api.py` and two tests, the names of both models; `terminal/setup.py`, the Cascade-3 import beside the Hy4 pins). It brings Control 0.1.95 and one new engine, `strata-hy4` 0.1.95 for Tencent's Hy4.1-Flash. The engine packages of every other model are the ones of v0.2.42. Nothing under `engine/src/cascade3`, `glimmer`, `nemochonk` or `inkling` changed upstream. What the fork had to do after the merge: clear the new download address of Hy4.1's drafter and picture reader for Wolf (`companion_sources` in `tools/fork/trains/wolf.json`; the model itself stays out, [WOLF.md](WOLF.md)), add twelve Hy4 switches to the settings register, which upstream's own check misses too, and make `docs/CAPABILITIES.md` again.
- Upstream **v0.2.42** was merged on 2026-12-24 (4 files in conflict, both sides kept in each: `AGENTS.md`; `app/host/src/lib/native-catalog.ts`, the fork's Qwen3.6 labels beside upstream's new NemoChonk labels; `terminal/serve/test_frontend.py`, two new test classes; `terminal/strata_cli/launch/catalog.py`, upstream's NemoChonk size check followed by the fork's Cascade-3 branch). It brings engine 0.1.94: ISTA-DASLab's five GSQ-RCO GGUF builds of NemoChonk, a NemoChonk expert pool that starts with the most used experts, a new seed for each NemoChonk request that names none, Glimmer going on from its cached chat when the chat holds a picture, new Intel Arc kernels, and fixes in `strata update` and in deleting model files. Nothing under `engine/src/cascade3` changed upstream. What the fork had to do after the merge: rule on the five new builds for Wolf (in, [WOLF.md](WOLF.md)), take out the Wolf wording for a sentence upstream has since reworded, mark the files in four of upstream's new delete tests as downloaded, add four Intel switches to the settings register, make `docs/CAPABILITIES.md` again, and hand DeepSeek's picture count to upstream's own code. NemoChonk's default size changed with this release: setup now picks a GSQ-RCO build where it picked Ultra or Compact. An installed Ultra or Compact keeps its name and its file.
- Upstream **v0.2.41** was merged on 2026-12-23, the same day as v0.2.40 below (6 files in conflict: `AGENTS.md`; `app/host/src/lib/native-catalog.ts`, the fork's Qwen3.6 labels beside upstream's new catalog line; `terminal/serve/server.py`, the fork's remote-engine check kept and upstream's `/v1/completions` path added; `terminal/serve/test_frontend.py`, both sides' test classes kept; `terminal/strata_cli/launch/catalog.py`, upstream's NemoChonk block followed by the fork's Cascade-3 branch; and `terminal/serve/web/app.js`). Upstream redesigned the web page in 0.2.41, so `app.js` is now upstream's file: its `paintAnswer` replaces the fork's flicker fix (`patchAnswer`/`setAnswer`), its image mode in the composer replaces the fork's old images form, and its own scrolling replaces the fork's `followText`. The fork keeps one thing there, by the owner's decision (2026-12-23): thinking shown per tool round (`roundThinkingHtml`, `fillRoundThinking`, `details.think-round`), carried onto upstream's drawing code. Three mistakes in the first resolution were fixed in review (a818f85c2): `catalog.py` did not compile, `esc()` in `app.js` turned a double quote into an apostrophe, and two stray test files were committed. It brings 0.2.41 (engine 0.1.93: NemoChonk fixes, a Metal multi-slot fix, many Glimmer fixes, the redesigned web page, DeepSeek serving several requests at once); nothing under `engine/src/cascade3` changed upstream. `strata-cascade3` moves to **0.1.93.1**. **Wolf and the third-party packs:** 0.2.41 also adds packs made by a third party (Kujirachan CHiPS-Abliterated) for Muse-Glimmer and NemoChonk. The Wolf train does not offer them and does not name them. The family modules' public size lists (`glimmer_family`'s BUILDS/ALL_BUILDS/EXTENDED_BUILDS, `nemochonk_family`'s BUILDS/ALL_BUILDS) are filtered at their import to the sizes `train_policy.size_allowed()` offers, so every reader — setup's size menu, the "choose:" hints, setup's argparse choices and `--help`, `strata launch`'s catalog resolve, the scan's sets and the launcher — holds only the train's sizes, in module mode and when run as a program; a name of one is answered with the Terminal's ordinary "there is no model called" line. The family's by-line and about are reworded to the train's words (exact-text pins that fail closed), `gguf_unsupported_words()` keeps upstream's plain words, and "Kujirachan" is on the policy's `not_named` list, so no text an assistant is given names it. The judgement of a named third-party size still reads upstream's originals (`resolve_build`'s aliases, `CHIPS_BUILDS`, `build_repo`), and the network rule already refused the download. Such a pack that reached the machine some other way is closed too (Part A is Helix `spt_01majgewgnncbkdz717qpqd8t7`, Part B is Helix `spt_01majmv91qdmxjvhm4j31ec8vw`). A Wolf Terminal does not set up, list as startable or start a pack that it recognises as coming from a repository the policy does not list. It says so, and leaves the file alone. That covers a file or a folder given to setup (`--gguf-dir`), to the MCP install tool or to `strata launch --model-path`, a pack that a scan finds, and a run config of one. The Hugging Face cache is judged as well: since 0.2.39 a file in that cache is copied with no request, and a Wolf Terminal now does this only for a repository the policy lists. That was a hole for every other repository, not only this third party's. `glimmer_fetch`, which hands back a Muse-Glimmer file already in the models folder with no fetch, needed no code of its own: setup asks it for the model file only when it adopted no file of the person's, and then for an allowed size. The Wolf package's data files switch the packs off and hold no address of them. Two gaps are known and left. Renaming a file defeats the recognition: this is a filter, not a lock. And a NemoChonk pack downloaded by hand from the third party's repository has the official pack's file name and size, so outside the Hugging Face cache the check does not see it. The owner's rule holds for those files too: a pack from a source the owner has not vetted is out until the owner vets it ([WOLF.md](WOLF.md#limits-of-the-filter)). Upstream **v0.2.40** was merged on 2026-12-23 (16 files in conflict; all resolved as a union of upstream's side and the fork's block on top: `AGENTS.md`, upstream's version and family text beside the fork's pointer lines; `app/host/server/index.mjs`, the fork's tool-approval gate beside upstream's dsv41 effort chain; `app/host/src/lib/native-catalog.ts`, the fork's Qwen3.6 labels beside upstream's dsv41 branch; `docs/bench-results/README.md` and `terminal/data/settings-register.json`, both regenerated — the register regen also repairs upstream's own staleness, 46 names its committed v0.2.40 file lacks; `engine/metal/src/mtl_rt.mm`, the fork's Qwen3.6 dispatch tally and serial-graphs beside upstream's DS4 residency block — the merge's `#if`/`#endif` pairing in `Context::Context()` was wrong and was fixed on review in 63fb119ec, Metal builds and links on an M2; `terminal/serve/server.py`, the fork's remote engine, Cascade-3 keys and retired gate beside upstream's dsv41 serve; `terminal/serve/server_parts/http_api.py`, both family rows; `terminal/serve/test_family_name.py` and `terminal/serve/test_inkling_card_sampling_7092.py`, both tables; `terminal/setup.py`, the fork's Cascade-3 catalog and `private_config` beside upstream's dsv41 integration; `terminal/strata_cli/launch/{catalog,screens,settings}.py`, the fork's Cascade-3 rows beside upstream's dsv41 screens — in settings the fork's Cascade-3 trained-context branch moved into upstream's new `trained_context()` dispatch and the fork's `_c3_trained` helper is gone; `terminal/strata_control/shape_engine.py`, both shapes, the ordinal comments renumbered (DeepSeek seventh); `terminal/tools/strata_mcp.py`, the fork's built-in tools beside upstream's dsv41 tool lines). It brings 0.2.39 (the DeepSeek-V4.1-Flash-1214 family on the new `strata-dsv41` engine across CUDA, HIP, SYCL, Metal and DGX Spark; the NemoChonk GSQ-RCO kernels on four backends, packs unpublished upstream — `NEMOCHONK_GSQRCO_RELEASED` stays false as upstream has it; about a dozen NemoChonk memory fixes; Glimmer prefill and vision fixes; the TUI delete of local model files; Hugging Face cache recognition), engine 0.1.91, and 0.2.40 (the DeepSeek HF 5-shard catalog hotfix; no engine binaries changed), Control 0.1.92. DeepSeek-V4.1-Flash stays out of the Wolf train: `deepseek41` remains only in `excluded` in wolf.policy.json and its `dsv41-sources.json` is ruled out of the package; upstream un-retired DeepSeek in 0.2.39 (retired.py is an accept-everything shim), so the Wolf hook carries the retired identity and the refusals are the train's words now. The fork's `strata-cascade3` moves to **0.1.91.1** (the fork's `<upstream-lineage>.<fork-patch>` convention) to name the base it was merged on; no shared engine header or source compiles into it, so an upstream fix there reaches it only when it is [carried across](#carrying-a-fix-across-engines). Upstream does not touch `engine/src/cascade3`. Upstream **v0.2.38** was merged on 2026-12-22 (15 files in conflict; all resolved as a union of the fork's block and upstream's: `AGENTS.md`; `engine/include/strata/artifact/model_family.hpp`, the fork's Nemotron-H block beside upstream's Muse-Glimmer family — the fork-side tail lines were lost to the shared-tail conflict and restored in review; `terminal/serve/server.py`, where the fork's builtin Strata MCP server, remote engine and Cascade-3 sampling keys sit beside upstream's Muse-Glimmer serve, its `muse_kind`/`muse_vision` modules and its `_penalty_keys` refactor of `sampling_keys`; `terminal/setup.py`, the fork's Cascade-3 catalog beside upstream's Muse-Glimmer one; `terminal/strata_cli/launch/runner.py`, the fork's Cascade-3 engine args beside upstream's Glimmer fit block (the fork's `cfg["args"] = args; return cfg` was lost to the same shared-tail conflict and restored in review, with a regression test); `terminal/strata_cli/launch/{settings,modelstate,catalog}.py`; `terminal/strata_control/{shape_engine,models}.py` (both shape tables carry Cascade-3 and Muse-Glimmer); `terminal/tools/strata_mcp.py`; `terminal/serve/server_parts/http_api.py`; `terminal/serve/test_family_name.py`; `app/host/src/lib/native-catalog.ts`, the fork's Qwen3.6 labels beside upstream's Glimmer branch; and the three remaining app/host files). It brings 0.2.38 (Meta Muse-Glimmer 1.5 30B on the new `strata-glimmer` 0.1.90 engine across CUDA, HIP, SYCL and Metal; the single-pass `strata update` fix and the stale-server restart reminder; the Qwen4 thinking-to-code fix: a fenced code block that opens right after the thinking tag is no longer swallowed as text), engine 0.1.90, Control 0.1.90. The fork's Cascade-3, Qwen3.6, Wolf and MCP additions are unchanged; `strata-cascade3` moves to **0.1.90.1** (the fork's `<upstream-lineage>.<fork-patch>` convention) for the same reason, not because shared code compiles into it. Upstream **v0.2.37** was merged on 2026-12-21 (4 files in conflict: `AGENTS.md`; `engine/include/strata/artifact/gguf_reader.hpp`, where the fork's `data()` accessor sits beside upstream's new `listed_tensors()`; `engine/metal/src/mtl_rt.mm`, where the fork's pipeline reflection for the stale-binary argument guard sits beside upstream's binary-archive fast path; and `terminal/serve/server.py`, where the fork's builtin Strata MCP server, remote engine and Anthropic `run`/`input_tokens` parameters sit beside upstream's Anthropic event maps and its earlier chat-template compile). It brings 0.2.37 (the Qwen4-35B-A3B engine overhaul: the `strata` engine 0.1.89 on CUDA, HIP, SYCL and Metal, with the universal spill, the `__dp4a` guard for sm_60 builds, the R9700 QSA H16 LDS fix, dual-AMD HIP ordering, stale config auto-refresh and the BF16 blk.40 MTP quantization fix; Control 0.1.89; Control defaults Vision to CPU on a discrete NVIDIA card under 23 GB). NemoChonk, Hy4, Inkling, Ling-3.2 and the fork's Qwen3.6 are unchanged upstream. Upstream **v0.2.36.1** (published as release **v0.2.36**, which also carries `strata-nemochonk` 0.1.88) was merged on
  2026-12-20 (1 file in conflict: `AGENTS.md`). It brings 0.2.36 (unified CUDA+HIP multiarch, full-MTP depth 1-6, fused
  GDP, Intel SYCL Wave 2, Metal fast, 1M elastic KV, and the 0.1.88 NemoChonk pp-pool hotfix), Control 0.1.88. Upstream
  **v0.2.35** was merged on 2026-12-19 (5 files in conflict: `AGENTS.md`, `app/host/server/index.mjs`, where
  the fork's tool approval sits beside upstream's NemoChonk effort mapping; `terminal/serve/server.py`, where the fork's remote
  engine sits beside upstream's `service_tier` and `prompt_cache_key` check; `terminal/tools/strata_mcp.py`, where the fork's
  `--engram` sits beside `--dmtp5` and `--tokenizer`; and its test's Mac model list). It brings 0.2.34 (Qwen4 on the main
  engine on every AMD card, `strata-q4-lite` gone from every package) and 0.2.35 (NemoChonk-Nano-95B-A7B on the new
  `strata-nemochonk` 0.1.85 engine), Control 0.1.85. Upstream v0.2.33 was merged on 2026-12-16 (2 files in conflict: `AGENTS.md`, `terminal/tools/strata_mcp.py`, where
  the fork's installed-model index and `.strata` download check sit beside upstream's new `context_arg`). It brings 0.2.31
  (the v3 update from a 0.2.29 install, ModelScope as a source, the Mac back up to date), 0.2.32 (ISTA-DASLab's four
  K-quant builds of Qwen4; every Qwen4 build on NVIDIA, Intel Arc and the Mac runs on the main `strata` engine, and
  `strata-q4-lite` is gone there) and 0.2.33 (Qwen4 on the main engine on AMD too; DFlash2 in every Qwen4 Drafting menu,
  and it now really starts on the `.strata` tiers), Control 0.1.83 and the main engine 0.1.83. Upstream v0.2.30 was merged on
  2026-12-12 (1 file in conflict, `AGENTS.md`); it brings Qwen4-35B-A3B v3
  (Compact and Balanced, with an update card that keeps v2 until asked), the main `strata` engine for a Qwen4 tier that
  does not fit the card (NVIDIA, Intel with pictures off), q4-lite engines 0.1.79 and Control 0.1.79. Upstream's own
  Mac packages for 0.2.30 come later; the fork builds its Mac Control from this tree as always. Upstream v0.2.29 was
  merged on 2026-12-08 (6 files in conflict). It brings 0.2.28 (the download service,
  `strata scan`, and the "Dec 5" fixes, now with their source) and 0.2.29 (Qwen4 engines 0.1.77 for NVIDIA, Qwen's new
  MTP draft layer, DFlash2 for Qwen4 as an opt-in). `strata serve` now repairs a run config's paths at start; with
  `--engine remote` the fork does not refuse a config whose own engine files are gone, since a remote front-end does not
  start them. Upstream v0.2.27 was merged on 2026-12-05, and upstream v0.2.26 (merged on 2026-12-04, 8 files in conflict) brings 0.2.25
  (Ling-3.2-Air and its engine `strata-ling32`; Inkling at 128K on every card, with chats kept on disk) and 0.2.26
  (Qwen4-35B-A3B and its engine `strata-q4-lite`). The fork's Qwen3.6 rows on a Mac come after upstream's new Ling and
  Qwen4 rows, and its tool approval sits beside upstream's new context-window note for the agent. Upstream v0.2.24
  (merged 2026-12-02, 12 files in conflict) — upstream 0.2.24's
  new app adds its own built-in agent tool servers (a visual browser, a memory) beside the fork's built-in Strata tools,
  and its own Tools button in the composer, which replaced the fork's; the fork keeps its tool approval for the Strata
  tools in Plan mode, the connected-servers line in the context panel, and the tool results it hands back to the engine.
  Upstream v0.2.23 (merged 2026-11-28, 11 files in conflict)
  has its own CUDA picture reader for Inkling (`engine/src/inkling2/cuda/ink_vision_cuda.cuh`), so the fork dropped its
  own (owner decision, 2026-11-28): `engine/src/inkling2/` is upstream's again, byte for byte, and with it the fork's
  CPU fallback (`--vision-cpu-max-tokens`), the `strata-inkling-vision-check` tool and Control's `BUILD.json` check for
  the fork's engine. Upstream reads pictures on the CPU on a card under 24 GB; `--vision-reader gpu` (or `--vision gpu`
  in `strata launch`) reads them on the card and holds about 1.3 GB back from the experts at start. The v0.2.21 merge
  (2026-11-24) took upstream's Inkling error exit (`strata::core::exit_device_error`: flush,
  then `_Exit(3)`) in place of the fork's `INK_DIE`. 0.2.16 had moved the top level into `app/`, `engine/`, `terminal/`, `docs/` and
  `tools/`; the fork's own scripts are in `tools/fork/`. The fork's five Settings strings are `s9900`-`s9904`, far
  from upstream's numbering, which took the fork's earlier numbers twice.
- DeepSeek-V4.1-Flash: upstream removed it in 0.2.14 and brought it back in 0.2.39, so its engine (`engine/src/dsv41`) is
  in this tree since the v0.2.40 merge. The fork builds and tests none of it. A v0.2.41-mbp.rtx feed lists upstream's
  `strata-dsv41` packages for Linux and Windows at upstream's address, and its Terminal offers the model. Wolf offers
  neither.
- Six files went back to upstream's text on 2026-12-23, because the fork's changes in them were leftovers. One is
  `engine/include/strata/artifact/model_family.hpp`: the Nemotron-H block that the v0.2.38 note above names is gone.
- Versions: upstream's (app and Terminal 0.2.49, engine source 0.1.101, the packages as upstream's feed lists them); the fork's own `strata-glimmer` is upstream's number with one more part (0.1.101.1 on 0.1.101; 0.1.99.1 on 0.1.99 in the two releases before; 0.1.98.1 on 0.1.98; 0.1.97.1 on 0.1.97 was built and measured but never released; 0.1.94.1 in `v0.2.44-mbp.rtx.2` was the engine of draft 11421); the fork's own `strata-cascade3` is 0.1.96.2 on main (0.1.96.1 in `v0.2.44-mbp.rtx.1`, 0.1.93.1 in the release `v0.2.41-mbp.rtx.1`, 0.1.93.3 in `v0.2.41-wolf.1`, 0.1.94.1 in `v0.2.42-wolf.1`). Do not give two packages the same `strata-cascade3` number when their builds or signatures differ: `strata update` then says "current" and keeps the one that is there. The fork no longer keeps a version
  line of its own. A fork release will add a suffix to upstream's number (owner decision, 2026-11-14).
- Updates: a Terminal installed from a fork release reads the fork's signed feed
  (`github.com/kingdonb/Strata/releases/latest/download`, key `e52bcd0bc55781a9`), so `strata update` installs the
  fork's releases there. The address and key are written in when a release is built (`tools/fork/fork_release.py
  bake`); the tree itself keeps upstream's, so a source checkout and the desktop app (not part of a fork release yet)
  still read upstream's feed. A release that keeps the same Control version (a `.2` after a `.1`) is installed by running
  the installer again, not by `strata update`.

## What the fork adds

Everything else in the tree is upstream's file, byte for byte. `git diff v0.2.44 HEAD --stat` lists the whole
difference.

| Addition | Where |
| --- | --- |
| Qwen3.6-35B-A3B on Apple Silicon (Metal) | `engine/metal/kernels/q36*.metal`, the K-quant kernels in `engine/metal/kernels/quant.metal`, `engine/metal/src/engine/q36_metal.cpp`, `engine/metal/src/engine/q36_prefix_plan.hpp`, `engine/metal/tests/q36_*`, `engine/metal/tests/moe_sim.cpp`, `terminal/tools/qwen35/q36_*`; documented in [QWEN36_METAL.md](QWEN36_METAL.md) |
| Serial GPU dispatch for the Qwen3.6 graphs, the dispatch tally and the argument-count guard | `engine/metal/src/mtl_rt.h`, `engine/metal/src/mtl_rt.mm` (`set_serial_graphs`; off for every other engine) |
| The direct chat asks before a connected tool runs (Manual and Plan ask, Bypass runs). **Server half only since the v0.2.45 merge:** the app is upstream's, and the `app/` files named here are in Git up to `v0.2.44-mbp.rtx.2` | `terminal/serve/server.py` (`GET /v1/mcp/tools`, `POST /v1/mcp/call`), `app/host/server/tool-run.mjs`, `app/host/server/index.mjs` (`/api/tools/run`), `app/host/server/inference.mjs`, `app/host/src/lib/store.ts`, `app/host/src/app/ContextPanel.tsx`, `app/host/src/components/ComposerControls.tsx` |
| The built-in Strata tools in the agent (`mcp__strata__*`). **Not in the tree since the v0.2.45 merge** (the app is upstream's); the files named here are in Git up to `v0.2.44-mbp.rtx.2` | `app/host/server/native-control.mjs` (`strataToolSpec`), `app/host/server/agent/` (`profile.mjs`, `tools-settings.mjs`, `plugins/strata-gate.mjs`, `agent-bridge.mjs`), `app/host/src/components/SettingsTools.tsx`, strings `s9039`-`s9042` in `app/host/src/locales/` |
| The built-in Strata tools in the engine's own chat | `terminal/serve/mcp.py` (`builtin_strata_server`, `"mcp": {"builtin_strata": false}` turns it off). The server tells the tools its own port, config and key (`STRATA_MCP_HOST_*`), so `terminal/tools/strata_mcp.py` marks it as the chat's own server (`this_chat`), reads its config and engine log, and refuses to stop it; `terminal/tools/test_strata_mcp_host.py`. A page in front of an engine on another computer (`--engine remote`, `STRATA_MCP_HOST_ENGINE_URL` / `_KEY`) offers `strata_status` only, and it asks that engine: before, the tools described the page's own computer ("no model is installed yet", no graphics card) and offered to install and delete there (`STATUS_ELSEWHERE`, `EngineOnAnotherComputer`). The model table counts a size as installed when a config `strata launch` wrote holds it (its `.choices.json`, or its `model_name`), not only a config named after the size: upstream's table listed every model `strata launch` set up as not installed (`installed_index`, `installed_row`; `LaunchConfigsInTheModelTable`). `strata_status` counts a model folder of `.strata` files (Hy4-Flash, Inkling-2-Mini) as a finished download: upstream counted `.gguf` files only and listed both as incomplete (`download_state`; `DownloadsInStatus`). A server can have several API keys and a request carries one: the tools send the first (`config_key`; `own_keys` in `terminal/serve/server.py`). Before, they sent all of them at once, or none when the keys stood in `api_keys`, and got 401. Upstream v0.2.44 does the same with a config's keys |
| The Qwen3.6 size the Mac runs (UD-Q2_K_XL, pinned by size and SHA-256), and the Qwen3.6 rows in the Mac model list. The list and the installers name the command that installs it, and `strata launch --family qwen36` on a Mac stops with the same words | `terminal/strata_control/mac_q36.py`, `terminal/tools/strata_mcp.py` (`_mac_qwen36`, three lines in `install_plan`), three lines in `terminal/setup.py` (`mac_control_setup`), three lines in `terminal/strata_cli/launch/cmd.py` (`settings_from_args`) with `test_launch_qwen36_mac.py` |
| Qwen3.6 setup on a Mac (`./setup.sh --family qwen36`) | `engine/metal/setup_mac_q36.py`, the hand-over in `engine/metal/setup_mac.py` (`qwen36_setup`), two lines in `terminal/setup.py` (`main`: the family goes to the Mac setup also with a `--model`), `terminal/tools/test_setup_mac_q36.py` |
| The Qwen3.6 engine's settings in the register, its result folders in the bench index, the guarded check script | `terminal/data/settings-register.json` (13 `STRATA_Q36M_*` entries), `docs/bench-results/README.md` (two rows), `tools/fork/check_guarded.sh` |
| The M2 validation records, the Metal roadmap and review, the sandbox notes | `docs/QWEN36_METAL*.md`, `docs/m2-sessions/`, `docs/M2_*.md`, `docs/ENVIRONMENT.md`, `docs/blog/`, `docs/bench-results/2026-10-*-m2-q36-*` |
| A frozen engine is ended on the `--batch` path too (every Inkling request takes it, even at `--parallel 1`): the reader, a slot and the drain after a disconnect call the stall check, so a silent engine with no CPU, I/O or GPU work is ended after `ENGINE_STALL_S` (90 s) instead of never. Any line the engine prints counts, also one for another request (`line_at`, set in `_pump`), so a request that waits beside a working one is not judged frozen. The same commit is prepared as an offer to upstream. **At a sync:** upstream's open pull request 11323 keeps a time stamp of its own in `_pump` for DeepSeek's `--parallel` path; if it is merged, read that one and drop `line_at`. Once upstream has the whole check, take theirs and drop this row | `terminal/serve/server.py` (`_pump`, `_stall_check`, `_control`, the slot reader in `generate_batched`, `_drain_control`), `engine/sycl/serve/server_intel.py` (`_pump`), tests in `terminal/serve/test_server.py` (`SilentEngine`) and `terminal/serve/test_intel_serve_sampling_keys.py` |
| The two token-count routes count pictures as the chat's prompt reads them. `/v1/messages/count_tokens` counted a picture as one token, and `/tokenize` refused pictures or failed when the engine or a picture builder reads them. Where only the engine knows the number (Hy4-Flash `.strata`, Inkling-2-Mini, Ling-3.2-Air, NemoChonk's community engine, Muse Glimmer) the count is as before. Upstream v0.2.42 counts them for DeepSeek on `/tokenize` only, and the fork uses that code for DeepSeek on both routes. **At a sync:** if upstream counts the others too, take theirs and drop this row | `terminal/serve/server.py` (`count_prompt_images`, `count_tool_image_notes`, the two routes), tests in `terminal/serve/test_server.py` (`CountTokensPictures`) |
| Skills for the web chat: standing instructions from `~/.config/strata/skills/<name>/SKILL.md` (`STRATA_SKILLS_DIR` for another folder) that a person switches on in Chat settings. The server lists them (`GET /skills`) and puts the chosen ones in front of the system message (`"strata_skills"` in `/v1/chat/completions`), before the request goes to the engine or to a remote host. Nothing changes without the field. At a sync: the call in `_openai` has to stay before `openai_to_messages` and before the remote branch | `terminal/serve/skills.py`, `terminal/serve/server.py` (`GET /skills`, `_openai`, `_tokenize`, the folder at the start), `terminal/serve/test_skills.py`; [DETAILS.md](DETAILS.md#skills-for-the-web-chat) |
| One file with the MCP servers of every model, `~/.config/strata/mcp.json`. Upstream keeps them in each model's run config, so a new model started without them. The run config still has the last word for its model, and `--mcp-config` comes before both. A damaged file stops the start; `--offline` leaves it out. An entry can name a DNS server for its address (`"dns"`), for a service of a Kubernetes cluster on the same computer. An address that did not answer at the start is tried again later; upstream v0.2.44 leaves it out until the model is started again, and that commit can go to upstream alone. **At a sync:** if upstream gets a shared file of its own, take theirs and move ours over | `terminal/serve/mcp.py` (`shared_config`, `_shared_servers`, `hub_from_config`; `lookup`, `opener`; `_retry_failed`), `terminal/serve/server.py` (the call before the model loads), `terminal/serve/test_mcp_shared.py` and the four `Http` classes of `terminal/serve/test_mcp.py` (run by the Fork check); [MCP_NEW_MODEL.md](MCP_NEW_MODEL.md) |
| `--engine remote` front-end delegation for the serve API: a stateless front-end (`strata serve --engine remote --engine-url ...`) serves the web UI, the MCP hub, the Host guard and the metrics while a resident Strata server generates; usage, cached tokens and the engine host's times are accounted from the upstream, client disconnects cancel the upstream request, an unreachable upstream answers honestly (degraded health, 503 on generation and proxies, `strata:engine_up 0`), never a mock fallback | `terminal/serve/remote.py` (new), `terminal/serve/server.py` (delegation branches, `--engine-url` / `--engine-api-key` / `"remote_url"`, honesty surfaces), `terminal/serve/prometheus.py` (`strata:engine_up`), `terminal/strata_cli/cli.py` (`strata serve` flags, the key only via `STRATA_ENGINE_API_KEY`), `terminal/serve/test_remote.py` (run by the Fork check), [DETAILS.md](DETAILS.md#a-front-end-without-an-engine---engine-remote) |
| A page on signing in once: a login proxy (oauth2-proxy) with a login service (Pocket ID) in front of the Strata page, which adds the page's key. Settings that were tried, and what did not work. Documentation only, no code | [LOGIN_PROXY.md](LOGIN_PROXY.md) |
| Run configs that hold a key stay owner-only. A run config can hold the server's API key, and MCP servers whose `headers` or `env` carry a key. Setup and six other writers replaced the file or copied it to `.bak` with the system's default mode, so after an update it was world-readable (0664 on Ubuntu; seen on chudmax, 2026-12-08). Now a config with a key, or one that was private already, is written 0600, and so is its copy. The code is the one offered to upstream (#256) since 2026-12-25. Three callers are the fork's own: `strata launch` adopting a model, setup's `write_fork_config`, and the Qwen3.6 setup on a Mac. **At a sync:** once upstream has it, keep only those three | `terminal/strata_control/private_config.py` (`prepare`) and its callers; `terminal/tests/terminal/test_private_run_configs.py`, `test_fork_private_run_configs.py` |
| A list of keys in a run config (`"api_key": ["k1", "k2"]`) stays the same keys when setup refreshes an old config, and when a shared launch takes over the key of its earlier config. Both wrote the list as the text `['k1', 'k2']`, and then no client's key was accepted. `strata launch --show-key` printed that text for a model that setup prepared, and failed for a running launch. Now the list becomes `k1,k2`. For a list that has no such text (a key with a comma in it), setup leaves the config alone, a shared launch makes a new key and says so, and `--show-key` says where the keys are. Upstream v0.2.44 has the fault. **At a sync:** once upstream has a fix of its own, take theirs | `terminal/strata_control/private_config.py` (`key_text`), `terminal/setup.py` (`refresh_untouched_config`), `terminal/strata_cli/launch/access.py` (`_config_key`), `terminal/strata_cli/launch/cmd.py`, `KeyListAsText` in `terminal/tests/terminal/test_fork_private_run_configs.py` |
| A second setup keeps what the person added to a Cascade-3 or a Mac Qwen3.6 run config, as it does for upstream's families. One rule: what this run asks for wins; then what the person added and setup does not own; setup's own values are renewed. Another engine option that the person changed by hand in `args` stays, as in upstream's families. The model file, the context, the KV format and the KV ladder are what this run asks for, also over a hand edit. The earlier file is kept as `.bak`. Both configs are in setup's own folder (`terminal/` in a checkout), where setup and `strata launch` look. The Mac Qwen3.6 setup wrote its config to `engine/` before 2026-12-23; the next setup takes that one over, with the Chat settings beside it, and leaves the old files where they are | `terminal/setup.py` (`write_fork_config`, `fork_choice_flags`, one line in `carry_user_args`, one `SETUP_ENV` entry), `engine/metal/setup_mac_q36.py` (`save_config`, `earlier`), tests in `test_cascade3_control.py` and `test_setup_mac_q36.py` |
| Cascade-3 uses a pack the person names (`strata launch --model-path FILE.c3q`, setup's `--gguf-dir`): checked, used where it lies, never moved, changed or deleted, and not downloaded again. The `--pack` of this model is one file and can be in any folder, so it says nothing about where Strata's own files are | `terminal/setup.py` (`install_cascade3`), `terminal/strata_control/cascade3_family.py` (`pack_problem`, `own_pack`, `pack_of_config`), lines in upstream's `terminal/strata_cli/launch/runner.py` (`setup_args`, `installed_serves_request`, `say_reused_data`, `resolve_own_files`), `terminal/strata_control/discovery.py` (the end of `footprint`) and `terminal/tools/strata_mcp.py` (`model_paths`); `TestCascade3OwnPack` in `test_cascade3_control.py` |
| "Delete model files from disk" in `strata launch` (the `d` key) keeps the model files and packs a person brought themselves. Upstream takes any file under a folder called `models` or `packs` for its own, so `--model-path ~/models/nemo` was offered for deletion and deleted. Now a file or a pack goes only with a sign that Strata downloaded or made it. Upstream v0.2.42 still has the mistake (it fixed two others there: Qwen4's first file, and deleting while a model runs); the same commit is prepared as an offer to upstream. Upstream's own delete tests have to call `provenance.record_download` here. **At a sync:** once upstream has a fix of its own, take theirs and drop this row | `terminal/strata_control/model_delete.py` (`_came_from_strata`, `_pack_from_strata`), `terminal/tests/terminal/test_tui_delete_model_files.py` (run by the Fork check), `TestCascade3DeleteModelFiles` in `test_cascade3_control.py` |
| Muse Glimmer reads its own chat back as it wrote it. Its template writes the thinking and a tool result's function name into the prompt as they are. The server trimmed the thinking, left out `<\|start\|>assistant` when it closed the thinking at its limit, and sent a web page tool result without the function's name. So the engine read the whole chat again, or a second tool call failed. A sampled request that names no seed also gets a new one, as upstream does for NemoChonk since v0.2.42; the engine's own default is always 42. Upstream v0.2.42 has all four faults. **At a sync:** once upstream has a fix of its own, take theirs | `terminal/serve/server.py` (`_thinking_text`, the tool results in `run_with_mcp`, the seed in `sampling_keys`), `terminal/serve/muse_dialect.py` (`WRAP_UP`), `terminal/serve/test_muse_history_as_written.py`, `terminal/serve/test_mcp_result_names.py`, one test in `terminal/serve/test_muse_kind.py` |
| Muse Glimmer keeps chats in RAM by default when its engine can. The server starts the engine with the option it has, sized from the computer's RAM: `--slot-cache-mib` (upstream's slot cache, 0.2.45, which upstream leaves off) or `--conversation-cache-mib` (the fork's 0.1.94.1 engine, from draft 11421). `slot_cache_mib` in the run config sets the size, 0 turns it off, and so does `STRATA_NO_AUTO_CONVERSATION_CACHE=1`. An engine without either option starts as before. **At a sync:** if upstream switches it on by itself, drop this row | `terminal/serve/muse_kind.py` (`conversation_cache_args`), `terminal/serve/test_fork_glimmer_parking.py`, `terminal/serve/test_conversation_cache_budget.py` (`GlimmerBudget`) |
| Muse Glimmer parks the live chat before it restores a checkpoint, and parks the drafter's memory with the chat. Upstream's 0.1.101 (v0.2.49) has the fork's rule for when to park, and trims checkpoints itself. Two things are still ours. **The order:** when a request shares only the opening of a long chat and goes on from a checkpoint, upstream copies the checkpoint into the card's sliding window first and parks the long chat afterwards. The park then reads a window that no longer holds the end of that chat. Seen on 2027-01-01 on an RTX 5060 Ti, twice out of two: a person edits the first question of a long chat, upstream's 0.1.101 stops with `FAIL cudaMemcpy ... (line 2251): invalid argument`, and 90 seconds later the server ends the engine; the chats in RAM are gone. With the chat cache off it does not happen. The fork chooses the checkpoint, parks, and restores last. After a restored checkpoint the picture path also cuts the chat's record to the reused tokens, so a request that ends before its prefill does not leave the old chat marked as live. **The drafter's memory** (its KV ring, up to 80 MiB a chat) is parked and restored with the chat. Without that a restored chat wrote 49.5 tokens a second where one that never left the card wrote 58.6 (RTX 5060 Ti, 2026-12-30, upstream's 0.1.99); v0.2.49 is the same: 70.9, 66.0 and 83.8 after a restore against 79.0, 73.1 and 156.6 before it (three chats, 2027-01-01); the fork's 0.1.101.1 keeps its speed. The fork builds `strata-glimmer` itself with this (`tools/fork/glimmer_release.sh`, Linux x86_64, CUDA 13) until upstream has both: by hand for an mbp.rtx release, and in the Wolf workflow's `glimmer` job for a Wolf release, where it is in the feed beside upstream's package (`feed.fork_builds` in `tools/fork/trains/wolf.json`). **At a sync:** when upstream has both, drop this row, the script, the `fork_builds` row and the workflow's `glimmer` job with its lines in the publish job, and carry upstream's engine again | `engine/src/glimmer/glimmer_slot_cache.hpp` (`draft_rows_below`, `draft_bytes` in `park`), `engine/src/glimmer/glimmer_engine.cu` (`plan_draft_park`, `snapshot_draft_kv`, `restore_draft_kv`, `from_checkpoint` in `prepare_cached_prefix` and `generate_with_prefix_cache`), `engine/src/glimmer/tests/glimmer_protocol_tests.cpp`, `tools/fork/glimmer_release.sh` |
| The page tells a wrong API key from a missing one. The server answers both with 401, and the page said "API key needed" for both, after a green "API key saved". Now the header, the model button and the messages say "API key not accepted" when a key was sent, the outcome stands beside the field, and a key is called saved when the server has taken it. Upstream v0.2.44 has the old messages. **At a sync:** once upstream has a fix of its own, take theirs | `terminal/serve/web/app.js` (`keyProblem`, `keyWrong`, `keyNote`, `keyAnswer`), `terminal/serve/web/index.html` and `app.css` (`#key-note`), two keys in `terminal/serve/web/locales/`, `terminal/serve/test_web_api_key.py` |
| The page says "Signed out" and asks for a reload when a login proxy in front of it refuses a request ([LOGIN_PROXY.md](LOGIN_PROXY.md)). It tells the two apart by the answer: Strata's refusal names its kind (`error.type`), a proxy's does not. Before, the page spoke of an API key, which plays no part there. Upstream v0.2.44 speaks of the key too | `terminal/serve/web/app.js` (`signedOut`, `fromProxy`, `signInAgain`), two keys in `terminal/serve/web/locales/`, `terminal/serve/test_web_api_key.py` |
| The Wolf release train: a release per tag `vX-wolf.N`, signed in the workflow, whose Terminal lists, downloads and starts only the families and sizes its policy names (today Inkling-2-Mini, NemoChonk, Cascade-3 and Muse Glimmer). Nothing changes in a source checkout or in an mbp.rtx build: the train's policy is written into the build's checkout by `bake --train wolf` | `tools/fork/trains/` (`wolf.json`, `wolf.policy.json`), `terminal/strata_control/train_policy.py`, `tools/fork/fork_release.py` (`--train`, `tag`, `plan`, `audit`, `notes`), `.github/workflows/fork-wolf-release.yml`, `terminal/tests/terminal/test_fork_train_policy.py`, `test_fork_wolf_release.py`, `test_fork_wolf_e2e.py`; documented in [WOLF.md](WOLF.md) |
| `strata launch` shows every family again. In v0.2.49 the menu of a second start could list only the six Qwen3.8-Flash-Next families: the stored hardware answer is refreshed in the background, that thread was still reading `setup.py`, and the menu took the short built-in table instead. Now the second reader waits. Upstream's report is [#13149](https://github.com/Niko1221/Strata/issues/13149). **At a sync:** once upstream has a fix, take upstream's | `terminal/tools/strata_mcp.py` (`setup_module`, `_import_setup`), `terminal/tests/terminal/test_fork_setup_import.py` |
| "No graphics card" is not remembered for a day. v0.2.49 keeps the answer about the card on the disk for 24 hours, also when no tool answered. A Strata that looked before the driver was up (a service at boot) then found no card until the next day. The fork keeps a card that was found, as upstream does, and keeps "none" for five seconds in the same process and never on the disk; an entry a v0.2.49 left behind is asked again. Seen with a stand-in for the driver, not on a real boot. **At a sync:** once upstream has a fix, take upstream's | `terminal/strata_control/engine_component.py` (`_BACKEND_MISS`, `detect_backend`), `terminal/tests/terminal/test_gpu_tool_asked_once.py` |
| `strata update` fetches an engine again when the installed one was signed by a key this Terminal does not trust. The two trains sign their own engines with different keys and give them the same version, so after a change of train the update called an engine current that no start would accept ([WOLF.md](WOLF.md), "Engines the other train installed"). **At a sync:** keep the call in `same_build_installed` | `terminal/strata_control/shape_engine.py` (`signed_by_a_trusted_key`), `terminal/tests/terminal/test_fork_update_other_train_key.py` |
| Strata's own licence in the packages the fork publishes: `LICENSE` at the top of the Control package, `licenses/LICENSE-strata.txt` in the Cascade-3 package | `tools/packaging/package_terminal.py` (upstream's file: two lines, before `VERSION` is written), `tools/fork/cascade3_release.sh` |
| Container images of a fork release, one per train, for NVIDIA cards with CUDA 13 (`ghcr.io/kingdonb/strata`). Made from the published release's signed feed and its own Control package; no update path inside. No upstream file is changed. The tooling leans on six things in upstream's files: `fetch_one` in `tools/docker/fetch-engines.py`, the three scripts in `tools/docker/`, the module list and the runtime lines of `tools/docker/Dockerfile`, the A25 block of `entrypoint.sh`, the delta path of `terminal/setup.py` (`delta_allowed`, `delta_update`, and the pin `download()` hands it), and the engine version line of `engine/CMakeLists.txt`, which numbers a release's Control package. **At a sync:** run `test_fork_image.py`; bring the fork's Dockerfile and the switch table in line when it fails | `tools/fork/fork_image.py`, `tools/fork/image/` (`Dockerfile`, `closed-updates.sh`, `fork-entrypoint.sh`, `fork-strata.sh`, `selfcheck.py`), `.github/workflows/fork-image.yml`, `.github/workflows/fork-image-start.yml` (a published mbp.rtx release starts the build), `terminal/tests/terminal/test_fork_image.py`; documented in [FORK_IMAGE.md](FORK_IMAGE.md) |
| Seventeen fixes that upstream can take as they are: **[PATCHES.md](PATCHES.md)**, the patch catalog. All of them are in this fork's main too, a few in other words. **At a sync:** once upstream has one, take theirs and drop its row | `docs/PATCHES.md`, `tools/fork/offers.py`, `terminal/tests/terminal/test_fork_offers.py` |

## Syncing with upstream

Merge a release tag. Do not apply path-scoped diffs by hand again.

```
git fetch origin --tags
git merge v0.2.16          # the next upstream tag
```

Conflicts can only appear in the files of the table above. For each one, take upstream's change and keep the fork's
addition beside it. When upstream fixes something the fork also fixed, take upstream's fix and drop the fork's.

After a merge:

1. Upstream's fast checks (`tools/check`: the Python suites, the app's typecheck, tests and build, the docs checks).
   On Linux run `python tools/check`. On a Mac run `tools/fork/check_guarded.sh`, never `tools/check` in a checkout you
   serve models from. On a Mac `setup.py` hands its whole command line to `engine/metal/setup_mac.py`, so a test that calls
   setup for real runs a real setup: on 2026-11-14 that rewrote a run config in the live checkout and started its
   model, and in a clean worktree it began downloading a model (58 GB). The two tests found then are fixed; upstream
   runs the Python suites on Linux and Windows only, so another can appear. The script runs the checks in a scratch
   worktree with a scratch `HOME`, no outside network and no write access to the checkout or the model folders:

   ```
   STRATA_GUARD_READONLY=$HOME/w/Strata-data:$HOME/Documents/Strata tools/fork/check_guarded.sh
   ```

   Many tests fail on a Mac on pristine upstream too. Compare with the same run of the upstream tag
   (`tools/fork/check_guarded.sh v0.2.44`) before reading a failure as the fork's.
   After adding a `STRATA_*` setting to the engine, add it to `terminal/data/settings-register.json` (run
   `python tools/settings_register.py`, keep only the new entries, fill in `status`, `owner`, `note`); after adding a
   folder under `docs/bench-results`, run `python tools/bench_results_index.py` in a clean checkout.
2. Build the Metal engine (`cmake -S metal -B build-metal -G Ninja -DMETAL_CPP_DIR=third_party/metal-cpp`, then
   `cmake --build build-metal --target strata`) and the Qwen3.6 tests (`q36_compile_test`, `q36_chunk_parity`,
   `prefix_plan_test`, `moe_sim`).
3. Run the Qwen3.6 gates on the Mac with the model loaded. The commands are in [QWEN36_METAL.md](QWEN36_METAL.md).
4. Move the patch catalog to the new release: `python3 tools/fork/offers.py v0.2.45` (the new tag) says which of its fixes still fit, which upstream
   has now and which need work. Then follow "How this page is kept" in [PATCHES.md](PATCHES.md).
5. Check the Wolf train ([WOLF.md](WOLF.md#after-an-upstream-sync)). Run its three test files
   (`test_fork_train_policy.py`, `test_fork_wolf_release.py`, `test_fork_wolf_e2e.py`): they bake a scratch copy and run
   the policy's self-test in it, with no network. Rule on each new model family and on each new file in
   `terminal/data` (a family is not offered, and a data file stops the Wolf bake, until somebody does). Then push a
   `wolf-release/...` branch for a rehearsal before the next Wolf tag.
6. Run `test_fork_image.py` ([FORK_IMAGE.md](FORK_IMAGE.md)). It compares the fork's Dockerfile with upstream's and reads
   every update switch out of upstream's files. When it fails, bring `tools/fork/image/Dockerfile` and the switch table
   in `tools/fork/fork_image.py` in line with what upstream changed.

Push the upstream tags the fork merged (`v0.2.2`, `v0.2.3.1`, `v0.2.13.1`, `v0.2.14`, `v0.2.14.1`, `v0.2.15`, `v0.2.16`, `v0.2.17`, `v0.2.18`, `v0.2.19`, `v0.2.20`, `v0.2.22`, `v0.2.23`, `v0.2.24`, `v0.2.25`, `v0.2.26`, `v0.2.27`, `v0.2.28`, `v0.2.29`, `v0.2.34`, `v0.2.35`, `v0.2.36`, `v0.2.36.1`, `v0.2.37`, `v0.2.47`, `v0.2.48` so far) to the fork, not every upstream tag.
Merged and not pushed yet (2026-12-30): `v0.2.21`, `v0.2.30`, `v0.2.33`, `v0.2.38`, `v0.2.40`, `v0.2.41`, `v0.2.42`, `v0.2.43`, `v0.2.44`, `v0.2.45`, `v0.2.46`.

### Carrying a fix across engines

Strata keeps one engine per model family. Upstream has no Cascade-3 engine, so merging upstream never fixes
Cascade-3 by itself. The engines still meet the same problems, and a fix upstream makes in one of them is a worked
answer for ours. The owner's rule (2026-12-23): read every upstream sync for such fixes and carry them over.

At each sync:

1. Read the commit list for fixes in the other engines (`engine/src/nemochonk`, `glimmer`, `dsv41`, `core`,
   `kernels`): memory growth, expert placement, prefill and decode speed, determinism, Metal memory limits.
2. For each one, ask whether Cascade-3 has the same problem. Check the code or a log; do not assume.
3. Write one small ticket per fix. Name the upstream commit. The ticket reproduces or measures the problem in
   Cascade-3 first, then follows upstream's shape, and its pull request says which of upstream's choices were
   copied and which did not fit.
4. Upstream's code is theirs to reuse here under the same licence, but a fix is rewritten for the Cascade-3
   engine, not pasted: the engines share no types. The cleanroom rule still holds. Read the file's header first: many
   files of `dsv41` and some of `glimmer` and `inkling2` are ported from Project Maya, a third party's code (MIT). From
   such a file take the idea only, in your own words, no code and no tables, and name the source in the ticket.
5. When our engine hits a bug, look first at whether upstream has already fixed the same class of bug elsewhere.
6. Record each use in the session log (`docs/chudmax-sessions/`), so the next sync starts from the list.

The first three uses are in [the 2026-12-23 session log](chudmax-sessions/2026-12-23.md).

### Names the two sides share

Upstream's model tables are keyed by the bare size name, and Unsloth uses the same size names for different models.
`UD-Q2_K_XL`, `UD-Q4_K_XL` and `UD-Q6_K_XL` are Qwen3.8-Flash-Next sets in `setup.py` `MODELS` and in
`terminal/strata_control/mac_fit.py` `MAC_MODELS`, and they are also Qwen3.6 sizes in `OWN_PATH_FAMILIES["qwen36"]`. Never add a
Qwen3.6 size to `MODELS`, `MAC_MODELS` or a label map under its bare name: it would replace or relabel the Flash-Next
set. Reach Qwen3.6 through its family (`own_size("qwen36", ...)`, `--family qwen36`).

`setup.py` is upstream's file, byte for byte. Its `OWN_PATH_FAMILIES["qwen36"]` lists the sizes upstream's CUDA and
HIP path runs; a size added there is offered on every PC and, for a PC with little RAM, recommended. The size the Mac
runs is in `terminal/strata_control/mac_q36.py` and nowhere else.

## Open work after the 2026-11-14 merge

- **Qwen3.6 setup on a Mac: ported, not yet run end to end on the Mac.** `./setup.sh --setup --family qwen36` goes to
  `engine/metal/setup_mac_q36.py` (a file of its own; `engine/metal/setup_mac.py` only hands the run over). It writes the run config
  the way `setup.py` does for this family on a PC: `"arch": "qwen35moe"`, `--max-context`, `--mtp` as a draft count.
  A run config written before the merge has no `"arch"`, so the rest of Strata reads it as a Flash-Next config: run
  setup again (the model file is found where it is and not downloaded again), or add `"arch": "qwen35moe"` by hand.
  `strata launch` on a Mac installs upstream's packaged Metal engine, which has no Qwen3.6 path: use `./setup.sh`
  from this checkout until the fork publishes its own engine package. An installed fork release has no Mac engine at
  all. The model list, the app's installer and `strata_install` say so (`SOURCE_ONLY` in
  `terminal/strata_control/mac_q36.py`). The packaged app does not list the model on a Mac: it cannot install it, and it
  reads its own install folder, not this checkout. `strata launch` and an app started from this checkout read
  `terminal/` and show it.
- **Qwen3.6 names in the app.** Open again since the v0.2.45 merge: the app is upstream's, so its model list has no labels for the Qwen3.6 sizes
  (they were `QWEN36_LABELS` in `app/host/src/lib/native-catalog.ts`, in Git up to `v0.2.44-mbp.rtx.2`). The Terminal and the web page are not affected.
- **The Metal gates on the merged engine.** See the merge's pull request for what was run and what was not.

## CI in the fork

The fork does not run upstream's test workflows. Upstream tests its own work; the fork tests what it adds.

**Why (owner, 2026-12-22).** One push to a pull request started nine workflows. Measured on the push of `d9b36ce6f`
to PR #162: 23 Linux jobs for 237 minutes and 15 Windows jobs for 222 minutes (the Linux figure includes one Wolf
rehearsal). The same set ran again on the merge to `main`. The runners are free for a public repository today, but
that is GitHub's decision, and Windows and macOS runners are the ones billed at a higher rate. Most of those checks
were also already red on `main`, on upstream's own tests, so they did not tell the fork whether a change was good.

**What is switched off.** These workflows are disabled in the repository's settings (Actions, the workflow, "Disable
workflow", or `gh workflow disable "<name>"`). The files are not edited, so a sync with upstream cannot conflict on
them, and a new copy of the file from upstream stays disabled:

| Workflow | File |
|---|---|
| Checks | `check.yml` |
| Backend compile checks | `backends.yml` |
| Config snapshot | `snapshot.yml` |
| Portable monitor client | `terminal-portable-monitor.yml` |
| Minimal serving runtime | `terminal-minimal-server.yml` |
| Metal build | `metal-build.yml` |
| Intake, Reopen | `intake.yml`, `reopen.yml` (upstream's issue triage) |
| Scripts test | `scripts-test.yml` |

Still on: Title area, Docs, Fork check, Fork release build, Fork Wolf release. Docker images, Fork image and Intel
runner only start by hand or from a branch the fork does not use. Fork image start is on too: it runs when a
release is published, and starts Fork image for a release of the mbp.rtx train
([FORK_IMAGE.md](FORK_IMAGE.md#the-workflow-and-what-it-can-push)).

**What runs instead.** `.github/workflows/fork-check.yml`, "Fork check", on every pull request and by hand. One Linux
job, in this order:

1. The cleanroom check (`check_no_ggml.py --sources`).
2. Every tracked Python file (`*.py`, and `tools/check`, the one Python script without the extension) is compiled
   with the job's Python 3.12. No `.pyc` is written, and no package is installed first. A file that does not
   compile fails the check with its name, its line and the error. No path is left out: the only Python under
   `engine/third_party` is `strata-gguf-py`, and it asks for Python 3.10 or newer, as Strata does.
3. `node --check` on the plain JavaScript that ships: the web page's own scripts (`terminal/serve/web/*.js`) and the
   app's Node host (`.mjs` and `.cjs` under `app/host/server`). The KaTeX bundle under `web/vendor` and TypeScript
   are left out. The step uses the Node of GitHub's image and no `setup-node`: the image's list names Node 22.23.5
   (image `20261129.29.1`). It also fails when a folder it names has no file left, so a moved folder cannot empty
   the step unseen.
4. The fork's own test files: Cascade-3 control and serving, the remote front-end (`test_remote.py`), the skills of
   the web chat (`test_skills.py`), the MCP servers of every model (`test_mcp_shared.py`, and the four
   `Http` classes of `test_mcp.py`, about servers at an address), the Wolf train, the container image tooling
   (`test_fork_image.py`), the fork's run configs, the Qwen3.6 setup on a Mac
   (`test_setup_mac_q36.py`, no Mac needed), what a chat may do
   with the Strata tools (`test_strata_mcp_host.py`), what the launcher's delete keeps
   (`test_tui_delete_model_files.py`), the Cascade-3 reference and compare tools, and the web page's key messages
   (`test_web_api_key.py`), tool rows and per-round thinking (`test_web_tool_rows.py`, `test_web_thinking_rounds.py`,
   `test_web_follow.py`). From `test_frontend.py` it runs the fork's two classes, `PerRoundThinkingIsCarriedOntoTheRedesign` and
   `TruncateHistoryThinkingBridge`; the other classes are upstream's and are not run.
5. The Cascade-3 engine's CPU build with its CTest.
6. `engine/metal/tests/prefix_plan_test.cpp`, built with g++ and run: which prompt tokens Qwen3.6 on a Mac reads again.
   It needs no Mac and no model.

Step 4 also runs `tools/test_metal_kernel_braces.py`: every `.metal` file must close the braces it opens. The Mac engine
compiles its kernels when it starts, so a build that links proves nothing about them. The v0.2.20 merge (2026-11-22,
`594a266e5`) lost one brace in `engine/metal/kernels/quant.metal`, and no Metal library that begins with that file has
compiled since, up to and including `v0.2.38-mbp.rtx.1`. After a sync, run `q36_compile_test` on a Mac as well: it is the
test that compiles the kernels, and it needs no model.

The file is the fork's, so it cannot conflict either. Add a test to it when the fork's own work needs one, and take
it out when it does not.

**Why steps 2 and 3 (2026-12-23).** The v0.2.41 sync merge (`80d52c66f`) kept two lines twice in
`terminal/strata_cli/launch/catalog.py`. That left an unclosed call and a file that did not compile (fixed in
`a818f85c2`). Fork check went red on that commit (PR #183, run 51447613097), but only by luck: pytest stopped while
it collected `test_cascade3_control.py`, which imports that file through `runner.py`. Pytest compiles what the
listed tests import and nothing else. A broken file that no listed test imports would have passed, and no step read
the JavaScript. Step 2 compiles every tracked Python file and names each broken one. The tests of the per-round
thinking were not in the list, so a merge could have taken it off the page with every check green. Steps 2 and 3
look at syntax only. A wrong character inside a string, like the `esc()` mistake of the same merge, still needs a
test.

**To run one of upstream's workflows anyway** (after a sync, or before a release that changes shared code):

```sh
env -u GITHUB_TOKEN gh workflow enable "Checks" --repo kingdonb/Strata
env -u GITHUB_TOKEN gh workflow run "Checks" --repo kingdonb/Strata --ref <branch>
env -u GITHUB_TOKEN gh workflow disable "Checks" --repo kingdonb/Strata
```

A disabled workflow cannot be started by hand, which is why it is enabled first. A workflow upstream adds under a
new file name starts enabled: after a sync, look at `gh workflow list --all` and disable what the fork does not need.

**Mac builds stay on Macs** (owner, 2026-12-22). The macOS Control package is built on a Mac, in the release
workflow, so that the Wolf train's package is built and signed by the workflow. Since 2026-12-24 our own Mac takes the
job in every release, as the `strata-runner` user, and somebody starts the runner for it
([MAC_RUNNER.md](MAC_RUNNER.md)). A permanent runner is not set up.

**Measured:** on its own pull request (#163, commit `a12d62868`, GitHub's `ubuntu-24.04`) Fork check took 349 seconds:
0 cleanroom problems, 292 Python tests passed and 1 skipped, 14 of 14 Cascade-3 CTest. Its first run found a real
miss: `test_fork_wolf_e2e.py` had failed since the v0.2.38 sync, and the Wolf workflow runs that file with
`continue-on-error`, so nothing had shown it. **Not measured:** what it would have caught on earlier pull requests.

**Measured: how long the serve suite takes, and what blocked it** (2026-12-23, commit `6286538a8`, the Helix sandbox:
12 cores, Python 3.13.7, no GPU used). `python tools/check --only py-serve` had given no result after 1,500 seconds.
Two things were behind it:

- The 292 files of `terminal/serve/` are about 1,200 seconds of work, one file at a time.
- `test_vision_workdir.py`, file 263, never ended. Its stand-in reader took a plain `Lock` where the real one takes an
  `RLock`, so it waited for itself. This is upstream's test and it hangs on upstream's v0.2.41 too. The fork carries
  the one line of upstream's open pull request #11035, word for word, so that a later sync merges cleanly.

With that line one full run ends after 1,183 seconds, inside the step's 1,800: 3,676 passed, 44 skipped, 17 failed in
six files. Two of the six are the fork's page tests, which #194 repairs. The other four fail on upstream's v0.2.41 as
well, each because the test no longer fits upstream's own code: `test_dsv41_1214.py`, `test_expert_heat.py`,
`test_monitor.py` and `test_vision_elastic_http.py`. They are not changed here. 283 of the 292 files pass in under 60
seconds each; `test_server.py` needs 150 and `test_stream_ownership.py` 190.

Steps 2 and 3 were run on an Apple M2 with the steps' own text, not yet on GitHub. Step 2 compiled 2,197 files in 3.3
to 4.5 seconds (Python 3.12.13, five runs). On the files of `80d52c66f` it failed and named
`terminal/strata_cli/launch/catalog.py`, line 715, `'(' was never closed`. Step 3 checked 186 files in 5.3 seconds
with Node 22.23.5 (two runs; the official macOS arm64 build of the version the image carries) and in 12.0 to 12.7
seconds with Node 26.15.1 (two runs). **Not measured:** either step on GitHub's runner, and the three added tests
under pytest.

## Releasing from the fork

Upstream has no release workflow. It builds on build boxes without a key and signs on one release PC
([tools/packaging/UPDATES.md](../tools/packaging/UPDATES.md)). The fork follows the same split, with some choices of its own:

- **The tree keeps upstream's addresses and upstream's key.** The fork's release address and public feed key
  (`tools/packaging/fork/feed-key.pub.json`, key id `e52bcd0bc55781a9`) are written into the sources when a package is
  built, by `tools/fork/fork_release.py bake`. So upstream's tests that pin its addresses still hold, and a merge does
  not conflict there. A source checkout therefore still reads upstream's feed: only an installed fork release reads
  the fork's.
- **Upstream's engines and drafters are not built or uploaded again.** `tools/fork/fork_release.py carry` checks
  upstream's signed feed against upstream's key and copies its engine and drafter entries, with upstream's
  addresses, sizes and SHA-256, into the fork's feed. A fork Control trusts both keys: the fork's for the feed, and
  upstream's because each engine package carries upstream's signature. The old
  top-level `dsv41` member is left out (`--no-dsv41-carry`); the `strata-dsv41` packages are carried like the others.
- **On a Mac a fork release is the Terminal only.** `carry` leaves out upstream's Metal packages (eight in v0.2.43; the main
  engine has no Qwen3.6 path), and the fork's own is open work. `strata launch` there warns that it found no engine and
  asks before it downloads a model. With `--yes` it does not ask, and the model it downloads cannot start. Qwen3.6 on a
  Mac runs from this checkout (`./setup.sh`). Say this in the release notes.
- **`strata-glimmer` is the fork's own build for now** (Linux x86_64, NVIDIA, CUDA 13): upstream's engine with the fork's parking fix, built by
  `tools/fork/glimmer_release.sh` with upstream's own builder, numbered upstream's version with one more part. Every other Glimmer package
  (Windows, CUDA 12, AMD, Intel, Mac) is upstream's, without the fix. When upstream has the fix, the fork carries upstream's package again.
- **One engine is the fork's own: `strata-cascade3`** (Linux x86_64, NVIDIA, CUDA 13), since v0.2.36-mbp.rtx.8. The runbook
  below says how it is built and packed. An earlier one is gone: until v0.2.22-mbp.rtx.1 the Inkling 2 Mini engine
  for Linux CUDA 13 (`strata-inkling`,
  shape `inkling2`) was the fork's own build, for engine changes upstream lacked: `0.1.65.1` in v0.2.19-mbp.rtx.2,
  `0.1.66.1` in v0.2.20-mbp.rtx.3, `0.1.67.1` in v0.2.21-mbp.rtx.1 and `0.1.69.1` in v0.2.22-mbp.rtx.1 (the CUDA picture
  reader). Upstream 0.2.23 has both the exit fix and a picture reader, so the fork carries upstream's `strata-inkling`
  like the others. If the fork needs its own Inkling engine again: build it with `tools/fork/inkling_release.sh` in
  `nvidia/cuda:13.0.2-devel-ubuntu24.04`, give it a fourth version part, sign it with the fork's key, and put its entry
  in place of upstream's in `RELEASE/shapes` before `build-feed`.
- **The feed sequence is upstream's times 1000, plus N** (`tools/fork/fork_release.py sequence`). A PC refuses a feed
  older than the last one it accepted, so a PC that ran upstream needs a higher number. A PC that took a fork feed
  refuses upstream's feed afterwards.

The steps of a release `vX-mbp.rtx.N`:

1. Run the "Fork release build" workflow by hand on the commit. Do not push a `fork-release/...` branch for it: a push
   starts the Mac job on GitHub's runner, which the fork no longer waits for (owner, 2026-12-30). It bakes,
   builds the Terminal for Linux x86_64 and macOS arm64, smoke-tests it and packs it as the feed's Control package.
   Download the two `fork-control-*` artifacts into one new, empty folder `RELEASE` (`control/`, `install.sh`, `install.ps1`).
   This is the only job the fork runs on a Mac. We run it on our own Mac: start the workflow by hand with
   `mac_runner` set to `self` ([MAC_RUNNER.md](MAC_RUNNER.md)), or build the Mac package by hand on that Mac with the
   four commands named there (37 seconds on the M2 for `v0.2.47-mbp.rtx.1`).
2. Download upstream's `strata-feed.json` and `strata-feed.json.sig` of the same version, then:

   ```
   python tools/fork/fork_release.py carry --upstream-feed strata-feed.json --upstream-sig strata-feed.json.sig \
       --upstream-tag vX --out RELEASE
   ```

   It stops when `vX` is not this tree's version, when the feed is another release's, and when `RELEASE` already holds
   entry files. Pack the fork's `strata-cascade3` into `RELEASE/shapes` after this step (the runbook below).

3. On the owner's machine, with the key (only this step and the runbook's `sign-package` read it):

   ```
   python tools/packaging/feed_tool.py build-feed --out RELEASE --key KEYDIR/feed-key.json \
       --sequence $(python tools/fork/fork_release.py sequence --upstream-feed strata-feed.json -n N) \
       --engine RELEASE/engine --drafters RELEASE/drafters --shapes RELEASE/shapes \
       --control RELEASE/control --no-dsv41-carry
   python tools/packaging/feed_tool.py verify-feed RELEASE --pub tools/packaging/fork/feed-key.pub.json
   python tools/fork/fork_release.py audit RELEASE --upstream-feed strata-feed.json -n N
   ```

   Publish only when `audit` ends with `ok:`, and look yourself at what it does not see. It does not ask the network whether
   an address answers, and it does not open the Control archives. It does not notice a missing drafter or engine, not even
   `strata-cascade3`: compare the numbers `build-feed` prints with the names `carry` listed, plus the fork's own. It does
   not read `install-manifest.txt`, the two installers, or the feed's channel, expiry date and old `dsv41` member.

4. Tag the commit `vX-mbp.rtx.N` and publish a normal (not pre-release) GitHub release on `kingdonb/Strata` with
   `strata-feed.json`, `strata-feed.json.sig`, `install-manifest.txt`, `install.sh`, `install.ps1`, the two
   Control archives, and any fork-built shape engine archive (e.g. `strata-cascade3-<ver>-linux-x86_64-cuda-cuda13.tar.gz`)
   as flat assets. The one-line installers and `strata update` read `releases/latest/download`.
   **Upload every file first and publish last.** Publishing starts the image build (step 6), and the build reads the
   signed feed at once. `gh release create` with all the files on its command line does it in that order: on the
   last four mbp.rtx releases the last file was uploaded 2 to 71 seconds before the release was published. Do not
   publish a release and add files to it afterwards.
5. On a PC: `curl -fsSL https://github.com/kingdonb/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh`.
   On a PC with an older fork release run `strata update` before the next `strata launch`, and say so in the notes. A
   launch fetches a newer engine for a model like NemoChonk or Cascade-3 by itself as soon as the release is the latest
   one, and a 0.1.90 Terminal then runs it with its old server. Nobody has tested that mix.
6. When the release is published, its container image is made: [FORK_IMAGE.md](FORK_IMAGE.md). **Publishing starts
   it.** The workflow "Fork image start" starts "Fork image" from the release's tag with "push" on, and the image is
   in the registry some minutes later (12 minutes for `v0.2.48-mbp.rtx.1`, started by hand). Look at the run of
   "Fork image" on the Actions page: the starter's own green run only says that the build was started. The image is
   built from the published files, so this step comes last and changes nothing in the release. The start by itself
   needs a tag that holds `fork-image-start.yml`, so it works from the first release tagged after 2027-01-01. For
   an older tag, and when the starter's run is red, start the build by hand:
   `gh workflow run "Fork image" --ref vX-mbp.rtx.N -f release_tag=vX-mbp.rtx.N -f push=true`.
   The tool builds a release only from a checkout of that release's upstream version, and the workflow pushes only
   from the main branch or from the release's own tag. A tag made from a main branch that holds the tooling carries
   both, so its image can be built and pushed from the tag at any time. For a release tagged before the tooling was
   merged, [FORK_IMAGE.md](FORK_IMAGE.md#making-an-image) says which commit builds it and whether the workflow can
   still push it.

### Release runbook and lessons learned (2026-12-20/21)

- **`gh` authentication:** if `GITHUB_TOKEN` is set in the shell to a fine-grained PAT lacking write scopes, prefix
  every `gh` command with `env -u GITHUB_TOKEN` so `gh` uses the keyring OAuth token (full `repo` scope for PRs,
  releases, Actions runners, and repo variables).
- **Upstream tag vs `PRODUCT_VERSION`:** upstream point fixes can land inside an existing release tag (for example,
  upstream tag `v0.2.36.1` / NemoChonk `0.1.88` shipped inside GitHub release `v0.2.36`, with `PRODUCT_VERSION = "0.2.36"`).
  Fork release tags must match `PRODUCT_VERSION` (`v0.2.36-mbp.rtx.N`, `v0.2.36-wolf.N`).
  `fork_release.py plan` refuses any other Wolf tag. No tool reads the mbp.rtx tag: `carry` checks `--upstream-tag` only.
- **Shipping a fork-built shape engine (`strata-cascade3`) in `mbp.rtx`:** build inside
  `docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04` on `chudmax` via `tools/fork/cascade3_release.sh` (multi-arch
  `sm_75;80;86;89;120`, `$ORIGIN` RPATH, verified by `package_engine.py --verify` and `binary_deps.py`; it
  stops when the binary's version is not the source's). Pull the
  output folder into `RELEASE/shapes/cascade3/`, remove any stale `strata-cascade3-*.tar.gz*` from `RELEASE/shapes/`,
  then run before `build-feed`:
  ```sh
  python3 tools/packaging/feed_tool.py sign-package "$C3DIR" --key "$KEYDIR/feed-key.json"
  python3 tools/packaging/feed_tool.py pack-engine "$C3DIR" --out "$RELEASE/shapes" \
    --format tar.gz --url-prefix="" --prefix strata-cascade3
  ```
  Upload `$RELEASE/shapes/strata-cascade3-<ver>-linux-x86_64-cuda-cuda13.tar.gz` as a flat asset in `gh release create`.
- **GitHub Releases serves assets flat — strip the `engine/` prefix from pack-engine URLs when assembling `strata-feed.json`:**
  `feed_tool.py pack-engine` defaults to `url_prefix="engine/"`, which writes entry URLs like `engine/strata-cascade3-...tar.gz` into the
  feed. A GitHub release has no folders, so those entries 404 in `strata update` (the `v0.2.37-mbp.rtx.2` incident: the feed was
  re-signed after the prefix was stripped). Always pass `--url-prefix=""` and upload the package as a flat release asset; the wolf
  release workflow already does. Upstream's own feed since v0.2.38 lists its newest engines with plain file-name URLs for the same
  reason, and `fork_release.py carry` rewrites them to full addresses for the train's feed.
- **Bump the 4th version part when updating an engine on the same upstream base:** `strata launch` and `strata update`
  skip downloading an engine whose version number matches what is already installed in
  `~/.local/share/strata/components/shapes/<shape>/`. Releasing `strata-cascade3 0.1.88.1` (instead of reusing `0.1.88`)
  made existing machines upgrade automatically without deleting the old engine directory.
- **Verify `strata launch` end-to-end before tagging, not just `server.py` directly:** before cutting a release, run a
  live rehearsal on `chudmax` confirming that:
  1. `setup.py` writes the run config into `home()` (`STRATA_INSTALL_DIR`, e.g. `~/.local/share/strata/install/`),
     never into `Strata-data/`;
  2. `strata launch --plan` finds existing weights on disk (0 GB to download) and selects the right shape engine
     (`Runner.model_shape()`);
  3. `Runner.derive_config()` injects no unsupported Flash-Next flags (`--mtp`, `--prompt-cache-spread`);
  4. `strata-cascade3 --serve` emits `INFO` / `READY` / `PP` lines, passes `--prefill-parity`, and answers multi-turn
     `/v1/chat/completions` requests with sampling (`temperature > 0`) and prefix-cache hits.
- **Release order and when to cut Wolf (owner policy, 2026-12-21):** publish and live-verify the native `mbp.rtx.N`
  release on `chudmax` first. **Do not automatically cut a matching `vX-wolf.N` tag** — only ship a Wolf release when
  there is a substantive improvement for Wolf users (measurable speedup on Inkling/NemoChonk/Cascade-3, a new Wolf
  model, a user-facing feature, or an important fix), **aim to average no more than two Wolf releases per week** (batch
  even substantive improvements instead of shipping daily so each release is genuinely stunning), and include
  plain-language (ELI5 / high-level) release notes stating clearly what changed for the user — or stating frankly when
  a release is incremental
  ([WOLF.md](WOLF.md#when-to-cut-a-wolf-release-owner-policy-2026-12-21)).
- **Local signing key path:** the owner keeps the `mbp.rtx` private key at `~/STRATA-KEYDIR/feed-key.json` (never read
  or touch it from an agent; emit ready-to-run command blocks referencing `$HOME/STRATA-KEYDIR/feed-key.json`).
- **Cleaning up a broken release:** deleting a published GitHub release does not rewind the feed sequence on any
  machine that already read it (or on the rolling `wolf` release). Always advance `N` to the next unused number, and
  restore the last good `vX-mbp.rtx.<good>` with `gh release edit ... --latest` whenever deleting a broken `mbp.rtx` release.
- **Keep the Actions queue clear:** pushing PRs, `fork-release/**` branches, and tags also triggers non-release
  workflows (`Checks`, `Minimal serving runtime`, `Portable monitor client`, `Backend compile checks`, `Config snapshot`).
  Cancel redundant runs so release jobs do not starve for hosted runners.

The desktop app is not part of a fork release yet: it would need a Tauri updater key and its own addresses
(`app/desktop/src-tauri/tauri.conf.json`, `app/host/server/updates.mjs`).

The steps above are the mbp.rtx train's. The Wolf train has none of them: pushing a tag `vX-wolf.N` builds, signs and
publishes it ([WOLF.md](WOLF.md#making-a-release)). It has its own key, its own address (the rolling release `wolf`,
never "latest") and its own feed channel, so neither train's machines accept the other's feed.

### The two machines a fork release is for (owner, 2026-11-14)

| Machine | What it runs | What a release needs for it |
| --- | --- | --- |
| `mbp`: a MacBook with an M2 and 24 GB (about 18 GB of it wired while the model runs). The owner's own computer; it has to work offline. The signing keys are made and kept here. | Qwen3.6-35B-A3B on this fork's Metal engine | The fork's own Metal engine package (`macos-arm64`, `metal`), built on this Mac, and the fork's Control |
| `rtx`: `chudmax`, Ubuntu on x86_64 (kernel 7.0), 64 GB of RAM, one NVIDIA RTX 5060 Ti with 16 GB | Qwen3.8-Flash-Next on upstream's CUDA engine | The fork's Control for `linux-x86_64`. The engine is upstream's `strata-engine-<version>-linux-x86_64-cuda-cuda13` package, signed again with the fork's key (`feed_tool.py sign-package`) or trusted through upstream's key |

### Names and version numbers

- A fork release is tagged with upstream's version and the suffix `-mbp.rtx.N`: `v0.2.14-mbp.rtx.1` was the first
  release, on upstream v0.2.14; `v0.2.14.1-mbp.rtx.1` followed the same day (the suffix names the two machines above; `N` counts the fork's releases on that base).
- The suffix belongs to the git tag and the GitHub release only. Versions inside the signed feed must be plain numbers
  with three or four parts: `terminal/strata_control/feed.py` `version_key` refuses anything else ("is not a version number"),
  and where a suffix is allowed (the installed app's version, `terminal/strata_cli/handover.py`) it reads as a pre-release and
  sorts below the same number. So the packages of a fork release carry upstream's numbers (Control 0.1.60.1,
  engine 0.1.60).
- A second fork release on the same upstream base (a `.2` after a `.1`) carries the same package versions, because
  they are upstream's numbers; `strata update` refuses it (it only installs a higher version). The convention the
  releases follow (written out in the v0.2.15-mbp.rtx.2 notes): such a machine is updated by running the fork's
  installer again — it installs the Terminal beside the old one and keeps the models and the settings.
  `strata update --force` does not help here: it only tries again a version that failed its test start or was rolled
  back from (`terminal/strata_control/updater.py`), never the one already current. A release on a newer base updates
  with `strata update` as usual
  (v0.2.16-mbp.rtx.1 did: Control 0.1.62 and engine 0.1.62 are both newer than 0.1.61).

- A Wolf release is tagged `vX-wolf.N`, N from 1 to 499, and its feed sequence is upstream's × 1000 + 500 + N. The
  mbp.rtx train uses upstream's × 1000 + N. The two do not share a number as long as an mbp.rtx N stays below 500 on
  one upstream base; the tool does not enforce that limit. The tag `wolf` itself is not a release number: it is the
  fixed tag of the rolling release that Wolf installers read.

## Owner decisions on record

- 2026-11-14: nothing from this fork is offered upstream. It lives in the kingdonb tree only. Upstream chose not to
  support Qwen3.6 on Metal, for good reason (a laptop runs it hot and slowly); the fork is for people who want to try
  it anyway. A bug found in upstream's code is fixed here and noted in this file, not reported there.
- 2026-11-14: the Metal work ships in the fork's own releases. If a signed feed is published, its versions are
  upstream's, unmodified; the fork's `-mbp.rtx.N` tag is added beside upstream's tag so that it is plain the release
  is not upstream's. The fork does not rebuild upstream's engine unmodified: where upstream's engine is right for a
  machine, upstream's package is used.
- 2026-11-14: on the owner's MacBook, full test suites, engine builds and model runs happen in a window the owner
  names (overnight as a rule). Unscheduled work stays light.
- 2026-11-14: when the fork and upstream both changed something, follow upstream unless the fork's work is expressly
  new. Adopt upstream's version numbers. Publish only the upstream tags the fork merged. A fork release carries a
  suffix on upstream's number.
- 2026-11-22: v0.2.19-mbp.rtx.2 ships the fork's own build of the Inkling engine (Linux, CUDA 13) with the fork's
  fixes, version `0.1.65.1`: newer than upstream's 0.1.65, so `strata update` installs it beside the old one. This
  departs from "versions are upstream's, unmodified" for that one package; the reason is that a package with
  upstream's number would never reach a machine that has upstream's.
- 2026-12-19: the Wolf train. A release for every tag `vX-wolf.N`, built and signed by a workflow with nobody at a
  keyboard; whoever may push such a tag may release. Its key is a separate key kept as a GitHub environment secret.
  This departs from "the signing keys are made and kept on the owner's Mac" for that one key; the mbp.rtx key stays
  where it was. A Wolf Terminal offers only weights of Western origin. The rule is "no bilateral coordination":
  weights from a Chinese entity are out, and so is anything anyone built from them (a quantization, a fine-tune, an
  adapter). A Western party's own work stays in even when that party also repackages a Chinese model. Ornith is out
  (derived from Qwen); Inkling's DFlash 2 drafter is in (Inco AI, a United States company, trained it for Inkling).
  The list is in [WOLF.md](WOLF.md).
- 2026-12-20: Wolf takes weights only from sources the owner has vetted: the model's maker, upstream Strata's author,
  and vetted Western parties for their own work (ISTA-DASLab, Unsloth, Inco AI). A vetted party's copies of
  Chinese-derived weights stay out; its methods stay usable. A LoRA, fine-tune, merge or quant from an unvetted
  source is out, because weights can hide a behaviour that a trigger in the input wakes. The fork has never trained
  a model. It brings up Nemotron-Labs-Cascade-3 (NVIDIA) without waiting for upstream, as it did Qwen3.6
  ([CASCADE3.md](CASCADE3.md)).
- 2026-12-21: `v0.2.36-mbp.rtx.8` and `v0.2.36-wolf.12` ship `strata-cascade3 0.1.88.1` (multi-arch CUDA 13
  `sm_75;80;86;89;120`) and the owner's public Q4G32 pack (`kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`,
  quantized from NVIDIA's BF16 safetensors with `c3_quantize --keep-bf16-trunk`, zero `ggml`). Four-part version
  `0.1.88.1` follows the 2026-11-22 Inkling precedent so existing `0.1.88` installs upgrade automatically.
- 2026-10-25: a small bugfix rides along with the story that touches it; there is no separate patch release per fix.
  Each concern still gets its own commit and a line in the pull request, and the review of a mixed pull request lands
  as a docs file in the same branch (see [PR24_REVIEW.md](PR24_REVIEW.md)).

## History

- 2026-10-17 to 2026-11-09: the fork was developed on upstream 0.2.0 and synced twice by hand-applied, path-scoped
  diffs (v0.2.2 on 2026-10-23, v0.2.3.1 on 2026-10-25) with a skip-list. The 2026-11-14 merge retired that method and
  the skip-list: every skipped area is upstream's again.
- Fork changes that upstream later made in its own way, and that the merge dropped in favour of upstream's: the
  lifeline watcher identity (upstream #3590), the empty `STRATA_API_KEY` of a source-run server (#3851), ending the
  Time-skip process group (#4529, #4570), the Metal prompt path's expert-cache loan, the Gyro exclusion on the Mac,
  the consolidated Metal stubs file, and the test skips that existed only for the skip-list.
