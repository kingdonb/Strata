# Implementation Tasks: Count Pictures in count_tokens and tokenize

Branch `feature/001138-count-pictures-in` from newest fork `main` (1b7dea2bd). All changes in `terminal/serve/` —
`server.py` and `test_server.py`. Reviewer decisions folded in: no `_prepare` touch at all, the
`strata-tool-media:` references stay out (a tool picture behind one may count as its note; one line in the PR's
Limits), `_no_local_images` on both routes as the first thing after the messages are built, the count never waits
for a running answer when every tool picture is cached, and a count before the engine's first start answers
today's number.

## Server changes (`terminal/serve/server.py`)

- [~] Add `Service.count_tool_image_notes(messages, cancel=None) -> dict` after `_note_unreadable_tool_images`:
      the sources of the tool pictures; none -> `{}`; `has_vision()` false -> the note pass (it runs nothing
      then); a reader with every tool picture in its cache (`all_cached` under `self.vision.lock`, as
      `expand_image_tokens` L7175-7176 holds it) -> `{}` (a cached picture was read once, so it is readable — the
      note pass would wait for the engine's FIFO turn); otherwise the note pass.
- [ ] Add `Service.count_prompt_images(messages, ids, cancel=None, fetched=None) -> list[int]` after
      `expand_image_tokens`, mirroring `_prepare`'s road order exactly: images empty -> ids; offline + URL -> the
      chat's ValueError; family gate (hy4/inkling/ling32/nemochonk/muse without MuseVision) -> `info.images != 1`
      raises `kind_mod.NO_IMAGES_REPLY`; nemochonk + `expands_in_serve` -> `nemochonk_kind.write_images` +
      `nemochonk_images.expand(ids, paths)`, every path unlinked in `finally` (also when `expand` raises);
      families with images=1 otherwise -> ids unchanged (engine-only); MuseVision -> ids unchanged;
      Hy4FlashPictures/DsPictures -> `prepare()` + `span()` / `span_length()` per picture, no DSI1 file, the same
      mismatch ValueError `build()` raises; otherwise `expand_image_tokens(..., count_only=True)`. Never assign
      `self.embeddings.*`.
- [ ] `_count_tokens`: after the remote branch — `self._no_local_images(messages)` first (before any picture is
      opened), then the not-started guard: `not svc.loaded() and "images" not in (engine.info or {})` answers
      today's count and returns (a count never loads a model); then `fetched = svc.count_tool_image_notes(messages)`,
      the unchanged `encode_prompt(..., store=False)`, `svc.count_prompt_images(...)`, answer `len(ids)`.
- [ ] `_tokenize` (chat form): `self._no_local_images(messages)` after `openai_to_messages`, then
      `fetched = svc.count_tool_image_notes(messages)` before `encode_prompt`, and replace the
      `images_of` + `expand_image_tokens` tail with the helper call.

## Tests (new, in `terminal/serve/test_server.py`)

- [~] An HTTP harness class with two services (one with the fake reader, one without a vision) plus
      MockEngine-based family services (family flag + `engine.info`, `engine.alive = lambda: False` for the
      not-started stand-in).
- [ ] `test_user_picture_count_tokens_matches_tokenize_and_prepare` — RED on main: count_tokens answers the
      placeholder count (text + 1) while /tokenize and `prepare()` answer text + 3 (the fake reader's 3 rows).
- [ ] `test_tool_result_picture_count_tokens_matches_tokenize_and_prepare` — Anthropic `tool_result` with a
      base64 image (as `test_anthropic_tool_result_image` builds them). RED on main: the same
      placeholder-vs-3-rows mismatch. The /tokenize leg sends the same conversation in the OpenAI shape
      (`openai_to_messages` reads tool images, frontend.py L1035, and builds fresh part dicts, so the three
      numbers match).
- [ ] `test_tool_picture_counts_as_its_note_without_an_encoder` — vision=None service, tool picture. RED on
      main: count_tokens answers text + 1 (the marker); the chat's prompt carries the note text and no marker, so
      `prepare()` differs.
- [ ] `test_user_picture_refused_like_the_chat_without_an_encoder` — user picture, vision=None, non-family. RED
      on main: count_tokens answers 200 with the placeholder count; the requirement is the chat's 400 ("this
      server was started without the vision encoder …").
- [ ] `test_family_engine_that_says_images_0_gives_the_chats_own_reason` — `engine.nemochonk_engine = True`,
      `engine.info = {"images": 0}`, no vision. RED on main: /tokenize answers 400 with "started without the
      vision encoder" instead of `nemochonk_kind.NO_IMAGES_REPLY`; count_tokens answers 200 with the placeholder
      count. After: both answer 400 with the family's own reason.
- [ ] `test_family_engine_not_started_counts_as_today` — nemochonk stand-in, `engine.info = {}`,
      `engine.alive = lambda: False`. Red against the plan as written (the gate would refuse a picture the model
      does read); on main and after the fix: 200 and today's number.
- [ ] `test_count_tokens_does_not_wait_for_a_running_answer` — `svc.fifo` held (as a running answer holds it), a
      conversation with a cached tool picture, the reader given `requires_engine_turn = False`, `lock`, and
      `all_cached -> True`. Red against the plan as written (the note pass would wait for the FIFO); on main and
      after the fix: the count answers within a second or two.
- [ ] `test_a_foreign_page_cannot_count_a_local_file` (one leg per route) — POST with `Origin: http://evil.example`
      and a picture that names a local file path -> 400 "a web page of another origin cannot have a file on this
      computer read as an image". RED on main: count_tokens answers 200 (it never opens pictures),
      /tokenize reads the path and answers 200.
- [ ] `test_text_only_count_is_unchanged` — the explicit text-only leg (the existing
      `test_count_tokens_is_the_prompt_messages_reads` also keeps pinning it).

## Validation and delivery

- [ ] Baseline (main @ 1b7dea2bd) and after, counts recorded:
      `python3 -m pytest terminal/serve/test_server.py terminal/serve/test_remote.py terminal/serve/test_request_hardening.py terminal/serve/test_anthropic_base_url.py -q`
- [ ] Other touched serve test files (`test_has_vision.py`, `test_hy4_flash.py`, `test_dsv41_1214.py`) and
      counts.
- [ ] `python3 tools/check_no_ggml.py --sources` reports 0 problems.
- [ ] Diff check: `git --no-pager diff --stat` — under 320 changed lines with tests (the reviewer's budget with
      the two fault tests); no new files, no renames.
- [ ] Scratch artifacts stay under `.scratch/` and are cleaned before committing.
- [ ] Push the branch, say "ready for review" and stop. The coordinator opens the pull request; fill `pr-draft.md`
      in the specs folder into `.github/pull_request_template.md` then, with the real counts and the Limits line
      about the `strata-tool-media:` references.

## Reviewer decisions (2026-12-24, folded into the tasks above)

1. User picture on a server that cannot read it: the chat's own 400 on both routes.
2. The `strata-tool-media:` loop: `_prepare` stays byte for byte as it is; the references are left out of the
   count (such a tool picture may count as its note). No extraction, no copy.
3. `_no_local_images(messages)` on both routes, as the first thing after the messages are built, before any
   picture is opened. One test per route.
4. Claude Code with a 400 from count_tokens: "not known" is a fine answer.
- FAULT 1: the count must not wait for a running answer — skip the note pass when every tool picture is in the
  reader's cache (hold `self.vision.lock` around the look-up, as `expand_image_tokens` does).
- FAULT 2: a count before the engine's first start (`svc.loaded()` false, `engine.info` without an `images` key)
  answers today's number — no 400, no note.
- Also checked: `anthropic_to_messages` / `openai_to_messages` build fresh part dicts (`_parts_of`), so the note
  pass's in-place edits never reach the request; `hy4_kind.write_images` unlinks everything it wrote when a later
  picture is broken (L191-194).
