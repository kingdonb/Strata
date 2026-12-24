# Requirements: Count Pictures in count_tokens and tokenize

## Background

`POST /v1/messages/count_tokens` is the route Claude Code asks for its context figures. Reproduced on
2026-12-24, server 0.2.41, fork main @ e0ddef962, NemoChonk-Nano-95B-A7B, one 768x768 PNG, the question
"What colours are in this picture?":

| Call | text only | with the picture |
| --- | --- | --- |
| POST /v1/messages/count_tokens | 200, 22 | 200, **23** |
| POST /tokenize (the same chat, OpenAI shape) | 200, 22 | **400** "this server was started without the vision encoder …" |
| POST /v1/messages, max_tokens 1 | 200 | 400 "this NemoChonk-Nano-95B-A7B engine does not read pictures over its serve line protocol yet; …" |

From `terminal/serve/server.py` on main:

- `_count_tokens` (L11169) renders and encodes the prompt and never looks at the pictures: a picture counts as
  its one template placeholder token. On a server that reads pictures a picture takes hundreds to thousands of
  tokens, so the figure is far too low for the client that plans with it.
- `_tokenize` (L11098) calls `svc.expand_image_tokens(images, ids, count_only=True)` after `encode_prompt`
  (L11147-11149), so it counts pictures — but only for the separate picture-reader road, and for the models whose
  engine reads the picture itself it answers with the wrong refusal ("started without the vision encoder",
  `expand_image_tokens` L7156-7158) instead of the chat's own.
- `_prepare` (L7286) has more roads than `/tokenize` covers: the engine that reads pictures itself (hy4, inkling,
  ling32, nemochonk, muse), the DSI picture builders (`Hy4FlashPictures` / `DsPictures`), `MuseVision`, and the
  separate reader.
- `_note_unreadable_tool_images` (L7223): a picture a TOOL returned that the server cannot read becomes a short
  text note, not an error. Claude Code sends the whole history each time, so a count must follow the same rule.

## Requirements

- **R1 — count what the request would read.** `/v1/messages/count_tokens` returns the number of prompt tokens the
  same request to `/v1/messages` would read, pictures included, on every road where the server knows that number
  without running the engine (at least the roads `/tokenize` covers today). Where only the engine knows the
  number, the count stays what it is today. Never guess a number, never invent an estimate. The per-road table
  and decisions are in design.md.
- **R2 — the same refusal as the chat.** Where `/v1/messages` would refuse the request because the model cannot
  read pictures, `/tokenize` answers 400 with the chat's own reason (`kind_mod.NO_IMAGES_REPLY`, the constant each
  family raises at `server.py` L7327), not "started without the vision encoder".
- **R3 — count_tokens on a server that cannot read pictures.** A picture inside a tool result is counted as the
  note `_note_unreadable_tool_images` would write (the chat's prompt carries that note, so its token count does
  too). A picture the user sent gets the chat's own 400. Decision and rationale:
  - Chosen: the chat's 400, for both routes.
  - Why: Anthropic's own count_tokens answers 400 for a request that is not valid, the same validation the
    messages API applies; a request /v1/messages refuses must not get a number from count_tokens — the client
    would send it anyway and get the 400 there, with the correct reason. Giving a number instead would undercount
    by hundreds of tokens and make the client plan on a false figure.
  - Claude Code's behaviour on a 400 from this route: **not known** (not in public documentation). The design
    follows the documented API contract instead: count_tokens validates like messages.
- **R4 — a count is cheap and harmless.** It does not start the picture encoder when the picture is already in
  the reader's cache (the existing `count_only` fast path, `server.py` L7171-7178); it leaves no files behind; it
  does not touch the state a running request uses (`self.embeddings` stays untouched); it does not store the
  prompt (`store=False` stays); offline mode keeps refusing to download an image URL.
- **R5 — text only is unchanged.** A text-only request gives the same number as today on every route
  (`/v1/messages/count_tokens`, `/tokenize`, `/v1/messages`, `/v1/chat/completions`).
- **R6 — scope limits.** Upstream's own code (`terminal/serve/server.py`), the smallest change that is right: no
  refactor of `_prepare`, no new files, no renames, under 250 changed lines with tests. One exception is called
  out in design.md (a mechanical extraction of the inline `strata-tool-media` loop, every line identical), listed
  as an open question. Roads the helper cannot cover without more refactor are left as they are and listed.
- **R7 — no downloads, no upstream writes.** Do not download a model. Do not write to, comment at or open
  anything at upstream Niko1221/Strata, and no links or "owner/repo#number" references to it in commits or PR
  text. Push the branch and stop; the coordinator opens the pull request.

## Tests (each red on main for the reason it names)

In the existing test files of `terminal/serve` (`test_server.py` has
`test_count_tokens_is_the_prompt_messages_reads` and the fake picture encoder the image tests use):

1. Picture from the user, separate reader: count_tokens == /tokenize == the ids `prepare()` builds.
2. Picture inside a tool result: the same three numbers.
3. The same with a server that has no reader: the tool picture counts as its note.
4. A model whose engine reads pictures itself but says images=0: the reason of /tokenize is the chat's own.
5. Text only: unchanged (the existing test keeps passing).

Every new test is red on main for a named reason; the red outputs are written in tasks.md.

## Open Questions

1. **User-picture refusal on count_tokens (R3):** the chat's 400 is chosen over today's 200-with-low-number. This
   is a behaviour change for that one case — confirm it is wanted, or say so and keep today's answer instead.
2. **The one `_prepare` touch:** the inline `strata-tool-media:` loop (`server.py` L7291-7308) is extracted into a
   small method, called at the same point in `_prepare` and by the count, every line identical. Without it, a
   count of a conversation that carries a live tool-media reference 400s where the chat counts the file's tokens
   (Claude Code resends history, so this is the common case). Confirm the extraction is acceptable; otherwise the
   count inlines a copy and `_prepare` stays byte-identical (drift risk).
3. **A local-image guard on /tokenize:** the OpenAI chat route refuses local-file images for a foreign-origin page
   (`_no_local_images`, L10694). /tokenize reads local files today without that guard, and the new roads read
   more. One line is added to mirror the chat. Confirm, or leave /tokenize as it is today.
4. **Claude Code with a 400 from count_tokens:** not known from public docs. If the owner can check a live Claude
   Code against a refusing count_tokens, R3's decision can be revisited.
