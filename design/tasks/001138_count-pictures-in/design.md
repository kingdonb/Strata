# Design: Count Pictures in count_tokens and tokenize

## The road table

Every road of `_prepare` (`terminal/serve/server.py` L7286-7523) a picture can take, whether the server knows the
picture's token count without running the engine or the encoder, and where from. Line numbers from fork main @
e0ddef962.

| # | Road | Where | Count known without engine/encoder? | Where from | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Muse Glimmer tool-image reservation | L7289 `muse_vision.prepare_tool_images` | validation only (max 4 images, 8 MiB) | `muse_vision.py` L33-43 | not a count road; part of the count's prompt build, as in the chat |
| 2 | `strata-tool-media:` references | L7291-7308 | cache lookup into `self.mcp.media_dir`, or the part becomes a note | inline loop | count resolves them the same way (one extracted method, see OQ2) |
| 3 | Unreadable tool pictures become notes | L7311, def L7223-7272 | yes — `has_vision()` False is a note with no run; else a probe encode (the reader's answer; cached -> cheap) | `server.py` L7223-7272; `images_of` `frontend.py` L601-605 | count runs the same step (both routes) |
| 4 | Template render | L7313 `encode_prompt` | one marker per picture | the family's chat template | already shared (`store=False` on the count routes) |
| 5 | In-process engine gate (hy4, inkling, ling32, nemochonk, muse without MuseVision) | L7324-7327: `info.images != 1` -> 400 `kind_mod.NO_IMAGES_REPLY` | refusal, not a number | `hy4_kind.py` L49-50, `inkling_kind.py` L42, `ling32_kind.py` L131-132, `nemochonk_kind.py` L64-65, `muse_kind.py` L118 | both routes answer with the chat's own refusal (R2/R3). (`dsv41_kind.py` L31 defines a NO_IMAGES_REPLY but `_prepare` never raises it.) |
| 6 | NemoChonk ncx/ncsy (expands in serve) | L7372-7373 `nemochonk_images.expand(ids, written)` | **YES** — the grid comes from the picture file header (max side 1540, 28 px cells); no engine or encoder run | `nemochonk_images.py`: `expands_in_serve` L24-26, `file_grid` L114-127, `grid` L95-102, `tokens` L105-111, `expand` L130-144 | **count it** (both routes) |
| 7 | NemoChonk nc_main (community engine) | `expands_in_serve` False | **NO** — the engine expands one [IMG] per picture itself; serve never computes the grid | `nemochonk_images.py` L12 docstring; engine `nc_main.cpp` (unconfirmed static analysis) | leave as today |
| 8 | Muse Glimmer engine reads itself (images=1, no MuseVision) | L7366-7371 `muse_kind.extra_prompt_tokens`, applied at L7440 | **YES** — projected rows per picture + 1 boundary (+2 for the first picture when the template wrote no marker); needs the written files' dims | `muse_kind.py`: `extra_prompt_tokens` L315-333, `projected_rows` L300-312, `_image_dims` L284-294, `_header_dims` L130-140 | left for a later ticket |
| 9 | Hy4-Flash .strata build / Inkling-2-Mini / Ling-3.2-Air | L7353-7363: written files -> `embeddings.hy4` / `embeddings.inkling` | **NO** — the engine reads the written pictures and inserts its own spans; serve computes none | `server.py` L7353-7363 | leave as today |
| 10 | Hy4FlashPictures (hy4-flash GGUF, --vision-shard, --engine strata) | L7389-7392 `self.vision.build(ids, ...)` | **YES** — each placeholder becomes `span(w,h)` = (h//32)*(w//32+1) after `prepare()`'s PIL resize; but `build` also writes the DSI1 file | `hy4_flash_pictures.py`: `span` L15-16, `prepare` L18-37, `build` L59-88 | **count it**, without the file (both routes) |
| 11 | DsPictures (dsv41 --mmproj / --pack) | L7389-7392 | **YES** — same, `span_length(w,h,patch,merge)` after `fit_size` | `ds_pictures.py`: `build` L168-196, `prepare` L152-159 | **count it**, without the file (both routes) |
| 12 | MuseVision (muse + in-process reader) | L7393-7395 `muse_vision.markers` + L7403-7431 | with the reader's per-picture rows (cached -> cheap; uncached -> encoder turn); `markers` itself is pure id arithmetic | `muse_vision.py` `markers` L66-80; `server.py` L7403-7431 | left for a later ticket |
| 13 | Generic Vision reader (Flash-Next, Qwen4-35B-A3B, qwen families) | L7396-7398 + L7403-7431 | with the reader's count (cached -> cheap): `expand_image_tokens(count_only=True)` — the road /tokenize covers today | `server.py` L7149-7206; `qwen4_kind.py` L3 (Qwen4 goes the Flash-Next way) | **count it** (count_tokens joins /tokenize) |
| 14 | No reader, no family, pictures left | L7375-7380 -> 400 "started without the vision encoder" | refusal | `server.py` L7378-7380 | both routes answer the same (falls out of `expand_image_tokens` L7156-7158) |

Notes on the table:

- **Road 8, known but left.** `extra_prompt_tokens` returns only the total. `/tokenize`'s response must satisfy
  `count == len(tokens)` (`test_prompt_form_counts_the_plain_text`), and representing the extra positions per
  picture needs per-picture sizing the function does not expose; duplicating its loop drifts. A later ticket can
  add the per-picture helper to `muse_kind`. Until then a muse conversation with pictures undercounts on both
  count routes (as today).
- **Road 12, left.** The count needs the reader's rows (road 13's class) plus muse marker handling in
  `expand_image_tokens` (additive `pad`/`start` parameters). Kept out for the line budget; the helper returns the
  ids unchanged there so a MuseVision server is never mis-routed onto the generic markers.
- **Road order is mirrored exactly.** A hy4 engine with a `Hy4FlashPictures` reader takes road 9 in `_prepare`
  (the L7324 gate runs first and empties `images`), so the helper checks the family gate before the DSI check —
  the DSI road is for the `--engine strata` GGUF start (`server.py` L12460) and for dsv41, where no family flag
  is set.
- **Found while reading (unconfirmed static analysis, not run):** `/tokenize` with a picture on a road-10/11
  server 500s today — `expand_image_tokens` L7177-7185 calls `Hy4FlashPictures.encode` / `DsPictures.encode`,
  both return `None`, and L7198 `encoded[k][1]` raises TypeError. The DSI branch in the helper repairs that road
  as a side effect; the new test pins it.

## Implementation

One new Service method, two route changes, one extraction. No new files, no renames.

### The helper: `Service.count_prompt_images(messages, ids, cancel=None, fetched=None) -> list[int]`

Mirrors `_prepare`'s roads in the same order, without any side effect a count may not have:

1. `images = images_of(messages)`; none -> ids unchanged (R5).
2. Offline + an http(s) URL -> the chat's ValueError (as `_prepare` L7328-7329 / L7376-7377; R4).
3. Family gate (hy4 / inkling / ling32 / nemochonk / muse without MuseVision), as L7324-7327: `info.images != 1`
   -> `ValueError(kind_mod.NO_IMAGES_REPLY)` (R2, R3). With images=1:
   - nemochonk + `expands_in_serve(info)`: write the normalized pictures with the same `nemochonk_kind.write_images`
     the chat uses, call the same `nemochonk_images.expand(ids, paths)`, then unlink every path in a `finally` —
     road 6, counted, no file left behind.
   - otherwise (road 7 / 9 / 8) -> ids unchanged, as today.
4. `isinstance(self.vision, MuseVision)` -> ids unchanged (road 12, left; keeps a MuseVision server off the
   generic markers).
5. `isinstance(self.vision, (Hy4FlashPictures, ds_pictures.DsPictures))` -> roads 10/11: `_fetch_images`
   (reuses `fetched`, no double download), then for each placeholder `self.vision.prepare(data)` and the span
   (`self.vision.span(w, h)`, or `ds_pictures.span_length(w, h, self.vision.patch, self.vision.merge)`) — the
   same functions `build()` uses, without the DSI1 file. A marker-count mismatch is the same ValueError
   `build()` raises.
6. Otherwise -> `self.expand_image_tokens(images, ids, cancel=cancel, fetched=fetched, count_only=True)` (road
   13/14): offline refusal, encoder-message refusal, the cached-CPU fast path, the FIFO turn for an uncached
   picture — all inherited unchanged from the shared function /tokenize already uses.

### The routes

- `_count_tokens` (L11169-11185): after the remote branch, add `self._no_local_images(messages)` (as `_anthropic`
  L11192 — the route starts reading pictures), resolve the media references, `fetched =
  svc._note_unreadable_tool_images(messages)` (tool pictures become the notes the chat's prompt carries, R3),
  `ids = svc.encode_prompt(messages, tools, kw, store=False)` (unchanged), then `ids =
  svc.count_prompt_images(messages, ids, fetched=fetched)` and answer `len(ids)`.
- `_tokenize` (L11126-11151), chat form: add `self._no_local_images(messages)` (as `_openai` L10694),
  `fetched = svc._note_unreadable_tool_images(messages)` before `encode_prompt`, and replace the
  `images_of` + `expand_image_tokens` tail (L11147-11149) with the helper call. The remote shape is untouched.

### The extraction (the one `_prepare` touch, OQ2)

The inline `strata-tool-media:` loop (L7291-7308) moves into a small Service method
(`resolve_tool_media_refs(messages)`), called at the same point in `_prepare` (L7291) and by the count. Every
line identical; without it a count of a conversation carrying a live tool-media reference 400s where the chat
counts the file's tokens, and Claude Code resends history. If the review prefers zero `_prepare` touches, the
count inlines a copy instead (drift risk) — decide at review (requirements.md OQ2).

## Harmlessness checklist (R4)

- Cached pictures: road 13 keeps `expand_image_tokens`'s `count_only` fast path (L7171-7178) — no reader start,
  no engine turn. Roads 6/10/11 never touch the reader at all.
- Files: the nemochonk road unlinks its temp files in `finally`; the DSI road never writes; `store=False` stays
  on `encode_prompt`; the prompt cache is not touched.
- Running requests: the helper never assigns `self.embeddings.*` (the chat's `written` files go there; the
  count's go to temporaries that are removed).
- Offline: the helper refuses URL downloads up front (step 2); road 13 inherits the same refusal inside
  `expand_image_tokens` (L7154-7155); tool URLs keep the note-refusal inside `_note_unreadable_tool_images`
  (L7243-7244).
- Text-only: every step is a no-op without pictures; the existing text-only tests pin the numbers.

## Validation plan

Targeted pytest only (Helix policy for Python/serve changes; the full `tools/check` is not run here):

`python3 -m pytest terminal/serve/test_server.py terminal/serve/test_remote.py terminal/serve/test_request_hardening.py terminal/serve/test_anthropic_base_url.py -q`

plus the other touched serve test files, before and after, counts recorded in the PR. No model is downloaded; the
tests run on `MockEngine` and the fake picture reader. `python3 tools/check_no_ggml.py --sources` stays clean
(Python-only change; the fork check runs it anyway). Metal / CUDA builds: n/a — no engine file is touched.

## Learnings for the next agent

- `_prepare` is the single place the serve-side picture roads live; `/tokenize` and the count routes must mirror
  its order (gate -> ncx expand / engine files -> DSI -> MuseVision -> generic reader), not re-derive it.
- `has_vision()` (L6098-6119) means "this server can read pictures", not "this model reads pictures": for the
  in-process families it is family flags AND `info.images == 1`; for a reader object it is the spawn flags.
- The fake reader pattern in `test_server.py` (`ImageMarkers.FakeVision`, `TokenizeEndpoint.FakeVision`) encodes
  to a fixed token count (3) and needs no engine; family roads need real PNG bytes (PIL in the test, as
  `test_hy4_flash.py` `png()` does) because `nemochonk_images.image_size` and `Hy4FlashPictures.prepare` read
  real headers.
- `_count_tokens` does not call `_restore_reasoning` (the chat does at L7312) — a pre-existing gap for
  reasoning-replay conversations. Deliberately NOT fixed here: it would change today's text-only counts (R5).
- `dsv41_kind.NO_IMAGES_REPLY` is defined but never raised by `_prepare`; the dsv41 refusal on a reader-less
  start comes from the generic message (L7378-7380).
