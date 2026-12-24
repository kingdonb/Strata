# Implementation Tasks: Count Pictures in count_tokens and tokenize

Branch from fork `main` (kingdonb/Strata). All changes in `terminal/serve/` — `server.py` and `test_server.py`.
Under 250 changed lines with tests; rebase onto `main` before the PR and say which commit.

## Server changes

- [ ] Extract the inline `strata-tool-media:` loop (`server.py` L7291-7308) into a Service method
      (`resolve_tool_media_refs(messages)`), call it at the same point in `_prepare`. Every line identical. (OQ2:
      if the review rejects any `_prepare` touch, inline a copy in the count path instead and leave `_prepare`
      byte-identical.)
- [ ] Add `Service.count_prompt_images(messages, ids, cancel=None, fetched=None) -> list[int]` next to
      `expand_image_tokens`, mirroring the road order of `_prepare` exactly (see design.md): images empty -> ids;
      offline + URL -> the chat's ValueError; family gate -> `kind_mod.NO_IMAGES_REPLY`; nemochonk ncx/ncsy ->
      `nemochonk_kind.write_images` + `nemochonk_images.expand(ids, paths)` with every path unlinked in
      `finally`; other families with images=1 -> ids unchanged; MuseVision -> ids unchanged;
      Hy4FlashPictures/DsPictures -> `prepare()` + `span()` / `span_length()` per picture, no DSI1 file, the same
      mismatch ValueError `build()` raises; otherwise `expand_image_tokens(..., count_only=True)` and return the
      ids. Never assign `self.embeddings.*`.
- [ ] `_count_tokens`: after the remote branch add `self._no_local_images(messages)`, the media-reference
      resolution, `fetched = svc._note_unreadable_tool_images(messages)`, then after the unchanged
      `encode_prompt(..., store=False)` call `svc.count_prompt_images(messages, ids, fetched=fetched)` and answer
      `len(ids)`.
- [ ] `_tokenize` (chat form): add `self._no_local_images(messages)`, `fetched = ...` before `encode_prompt`, and
      replace the `images_of` + `expand_image_tokens` tail with the helper call. The prompt shape stays untouched.

## Tests (new, in `terminal/serve/test_server.py`; each red on main for the named reason)

- [ ] A small HTTP harness class like `TokenizeEndpoint` (Service + `ImageMarkers.FakeVision` + `serve(port=0)`),
      plus a second Service without a vision and MockEngine-based family services (family flag + `engine.info`).
- [ ] `test_user_picture_count_tokens_matches_tokenize_and_prepare` — RED on main:
      `AssertionError: 23 != 25`-shaped — count_tokens answers the placeholder count (text + 1) while /tokenize
      and `prepare()` answer text + 3 (the fake reader's 3 rows per picture).
- [ ] `test_tool_result_picture_count_tokens_matches_tokenize_and_prepare` — Anthropic `tool_result` with a
      base64 image (as `test_anthropic_tool_result_image` builds them). RED on main: same placeholder-vs-3-rows
      mismatch. The /tokenize leg sends the same conversation in the OpenAI shape; if `openai_to_messages` drops
      tool image parts, record what it does and keep the count_tokens-vs-prepare parity as the assertion.
- [ ] `test_tool_picture_counts_as_its_note_without_an_encoder` — vision=None service, tool picture. RED on
      main: count_tokens answers text + 1 (the marker); the chat's prompt carries the note text (about 40 tokens)
      and no marker, so prepare() differs.
- [ ] `test_user_picture_refused_like_the_chat_without_an_encoder` — user picture, vision=None, non-family. RED
      on main: count_tokens answers 200 with the placeholder count; the requirement is the chat's 400 ("this
      server was started without the vision encoder …").
- [ ] `test_family_engine_that_says_images_0_gives_the_chats_own_reason` — `engine.nemochonk_engine = True`,
      `engine.info = {"images": 0}`, vision=None. RED on main: /tokenize answers 400 with "started without the
      vision encoder" instead of `nemochonk_kind.NO_IMAGES_REPLY`; count_tokens answers 200 with the placeholder
      count. After: both answer 400 with the family's own reason.
- [ ] `test_nemochonk_ncx_counts_the_grid` — `engine.nemochonk_engine = True`,
      `engine.info = {"images": 1, "engine": "ncx-cuda"}`, a real small PNG (PIL, as `test_hy4_flash.py`'s
      `png()`) as a data: URL. RED on main: count_tokens answers the placeholder count; the grid of a 64x64 PNG
      is 3x3 -> 12 tokens per picture. After: count_tokens == /tokenize == `prepare()`, and the
      `strata-nemochonk-images` temp folder holds no file afterwards.
- [ ] `test_dsi_pictures_count_their_spans` — Service with `vision=Hy4FlashPictures(tmp)` and no family flags, a
      real PNG as a data: URL. RED on main: /tokenize answers 500 (TypeError on the road — unconfirmed static
      analysis, the test pins it) and count_tokens answers the placeholder count. After: count_tokens == /tokenize
      == `prepare()`, and no `*.dsi` file is left in the tmp dir.
- [ ] `test_text_only_count_is_unchanged` — explicit text-only leg (the existing
      `test_count_tokens_is_the_prompt_messages_reads` also keeps pinning it).

## Validation and delivery

- [ ] Run before the change (baseline @ e0ddef962) and after, and record both counts:
      `python3 -m pytest terminal/serve/test_server.py terminal/serve/test_remote.py terminal/serve/test_request_hardening.py terminal/serve/test_anthropic_base_url.py -q`
- [ ] Run the other touched serve test files (`test_has_vision.py`, `test_hy4_flash.py`, `test_dsv41_1214.py`,
      `test_muse_vision.py` if touched by behaviour) and record counts.
- [ ] `python3 tools/check_no_ggml.py --sources` reports 0 problems.
- [ ] Diff check: `git --no-pager diff --stat` — under 250 changed lines with tests; no new files, no renames.
- [ ] Scratch artifacts stay under `.scratch/` and are cleaned before committing.
- [ ] Rebase onto `main` (say which commit), push the branch, stop. The coordinator opens the pull request; fill
      `pr-draft.md` in this folder into `.github/pull_request_template.md` verbatim and in order at PR time, with
      the real counts.
