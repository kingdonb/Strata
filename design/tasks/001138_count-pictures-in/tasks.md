# Implementation Tasks: Count Pictures in count_tokens and tokenize

Branch `feature/001138-count-pictures-in` (base main @ 1b7dea2bd, merged with origin/main @ ffcbf92c7 before the
push). Changes in `terminal/serve/server.py` and `terminal/serve/test_server.py` only: 315 insertions, 5
deletions — 320 changed lines with tests, at the reviewer's budget. Reviewer decisions and both faults are folded
in; the reviewer fault fix landed as its own commit (`eb74c26b4`).

## Server changes (`terminal/serve/server.py`)

- [x] `Service.count_tool_image_notes(messages, cancel=None) -> dict` after `_note_unreadable_tool_images`: no
      tool pictures -> `{}`; no engine started and `info` without an `images` key -> `{}`; `has_vision()` false ->
      the note pass (it runs nothing then); a reader where every tool picture is in its cache (`all_cached` under
      `self.vision.lock`, as `expand_image_tokens` holds it) -> `{}` (the note pass's encode probe is an engine
      FIFO turn even for a cached picture — a count must not queue behind a running answer); otherwise the note
      pass.
- [x] `Service.count_prompt_images(messages, ids, cancel=None, fetched=None) -> list[int]` after
      `expand_image_tokens`, mirroring `_prepare`'s road order: images empty -> ids; the family gate (no engine
      started, no `images` key -> ids unchanged; `images != 1` -> `kind_mod.NO_IMAGES_REPLY`; offline + URL -> the
      chat's ValueError); nemochonk + `expands_in_serve` -> `nemochonk_kind.write_images` +
      `nemochonk_images.expand(ids, paths)`, every path unlinked in `finally` (also when `expand` raises);
      engine-only families -> ids unchanged; offline check; Hy4FlashPictures/DsPictures -> `prepare()` + `span()`
      / `span_length()` per picture, no DSI1 file, the same mismatch ValueError `build()` raises; MuseVision ->
      ids unchanged; otherwise `expand_image_tokens(..., count_only=True)`. Never assigns `self.embeddings.*`.
- [x] `_count_tokens`: `self._no_local_images(messages)` first (before any picture is opened), the remote branch
      unchanged, then the not-started guard (answers today's count and returns), `fetched =
      svc.count_tool_image_notes(messages)`, the unchanged `encode_prompt(..., store=False)`,
      `svc.count_prompt_images(...)`, answer `len(ids)`.
- [x] `_tokenize` (chat form): `self._no_local_images(messages)` after `openai_to_messages`; and — the reviewer's
      fault 1, fixed — `fetched = svc.count_tool_image_notes(messages)` BEFORE `encode_prompt` (a noted picture's
      marker must not be left in the ids); the `images_of` + `expand_image_tokens` tail replaced with the helper
      call. Red test pinned first (see below), then the fix.
- [x] Comments name functions only, no line numbers (they rot at the next sync).

## Tests (new class `CountTokensPictures` in `terminal/serve/test_server.py`, 12 tests)

All reds were verified by running the class against main's `server.py` (9 failed for the named reasons) and the
/tokenize-order test against the faulty order (1 failed). The 3 green-on-main tests are guards (text-only
unchanged, not-started answers today, no-wait — main never opens pictures).

- [x] `test_user_picture_count_tokens_matches_tokenize_and_prepare` — red on main: count_tokens answered the
      placeholder count while /tokenize and `prepare()` answer 3 rows per picture.
- [x] `test_tool_result_picture_count_tokens_matches_tokenize_and_prepare` — red on main: the same mismatch; each
      route's count equals its own `prepare()` (the two shapes render the tool call a little differently, so the
      cross-shape equality is per route, not across them).
- [x] `test_tool_picture_counts_as_its_note_without_an_encoder` — red on main: count_tokens answered the marker
      count; the chat's prompt carries the note text and no marker.
- [x] `test_user_picture_refused_like_the_chat_without_an_encoder` — red on main: count_tokens answered 200 with
      the placeholder count; now the chat's 400 ("started without the vision encoder"), the same on /tokenize.
- [x] `test_family_engine_that_says_images_0_gives_the_chats_own_reason` — red on main: /tokenize said "started
      without the vision encoder"; now both routes answer `nemochonk_kind.NO_IMAGES_REPLY`.
- [x] `test_family_engine_not_started_counts_as_today` — red against the plan as written; on main and after: 200
      and today's number.
- [x] `test_count_tokens_does_not_wait_for_a_running_answer` — red against the plan as written (the note pass
      queued on the FIFO); on main and after: answers within the second.
- [x] `test_tokenize_counts_a_tool_picture_as_its_note_without_an_encoder` — red with the notes call after
      `encode_prompt` (verified: the count kept the placeholder, the note conversation counted higher); green
      after the order fix (commit `eb74c26b4`).
- [x] `test_a_foreign_page_cannot_count_a_local_file` — one leg per route; red on main (count_tokens answered
      200, /tokenize read the path with the fake reader); now 400 on both, with the cors_origins setup the
      existing `ImageSources` test uses.
- [x] `test_nemochonk_ncx_counts_the_grid` — direct Service-level (the ncx template/tokenizer is not in this
      harness): `tokens(3, 3)` for a 64x64 PNG, the count leaves the `strata-nemochonk-images` folder untouched,
      and a broken second picture leaves nothing behind (`write_images`' own cleanup, pinned).
- [x] `test_dsi_pictures_count_their_spans` — direct Service-level: the span of `prepare()` + `span()`, no
      `*.dsi` file, and the same length `build()` produces.
- [x] `test_text_only_count_is_unchanged` — the explicit text-only leg (the existing
      `test_count_tokens_is_the_prompt_messages_reads` also keeps passing).

## Validation and delivery

- [x] Before (main @ 1b7dea2bd): `python3 -m pytest terminal/serve/test_server.py terminal/serve/test_remote.py
      terminal/serve/test_request_hardening.py terminal/serve/test_anthropic_base_url.py -q` — **621 passed, 5
      skipped, 820 subtests passed**; `test_has_vision.py test_hy4_flash.py test_dsv41_1214.py -q` — **54 passed**.
- [x] After (branch, merged with main): the four named files — **633 passed, 5 skipped, 820 subtests passed**
      (+12, none of the existing changed); the family files plus `test_nemochonk_images.py` — **69 passed, 1
      skipped**; all eight files together — **702 passed, 6 skipped, 820 subtests passed**.
- [x] `python3 tools/check_no_ggml.py --sources` — 0 problems.
- [x] Diff: 315 insertions(+), 5 deletions(-) — 320 changed lines with tests, at the budget; no new files, no
      renames, `_prepare` byte for byte as it is.
- [x] Scratch artifacts under `.scratch/`, cleaned.
- [x] Merged origin/main (ffcbf92c7) into the branch before the push; pushed `feature/001138-count-pictures-in`;
      the coordinator opens the pull request from `pr-draft.md` in the specs folder.

## Reviewer decisions (2026-12-24, all folded in)

1. User picture on a server that cannot read it: the chat's own 400 on both routes.
2. The `strata-tool-media:` loop: `_prepare` untouched; the references left out of the count (such a tool picture
   may count as its note). One line in the PR's Limits.
3. `_no_local_images(messages)` on both routes, first thing after the messages are built. One test per route.
4. Claude Code with a 400 from count_tokens: "not known".
- Fault 1 (the FIFO wait): `count_tool_image_notes` skips the note pass when every tool picture is in the
  reader's cache, holding `self.vision.lock` around the look-up.
- Fault 2 (no engine started): the not-started guard answers today's count — no 400, no note.
- Checked: `anthropic_to_messages` / `openai_to_messages` build fresh part dicts (`_parts_of`), so the note
  pass's in-place edits never reach the request; `hy4_kind.write_images` unlinks everything it wrote when a
  later picture is broken (pinned by the ncx test).
