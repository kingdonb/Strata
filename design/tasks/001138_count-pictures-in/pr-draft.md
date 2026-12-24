# PR draft — fill `.github/pull_request_template.md` with this at PR time

**Title:** `[Engine] count_tokens and /tokenize count what the prompt reads, pictures included`

---

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

## Problem and result

POST /v1/messages/count_tokens counted a picture as its one template placeholder token on every server: with one
768x768 PNG it answered 23 where the chat's own prompt (reproduced on server 0.2.41, NemoChonk-Nano-95B-A7B) reads
hundreds of picture tokens. Claude Code asks this route for its context figures, so every picture-carrying
conversation under-planned by that much. POST /tokenize counted pictures, but only for the separate picture
reader: on a server whose engine reads pictures itself it answered 400 with the wrong reason ("started without the
vision encoder"), and on the DSI picture-builder roads it answered 500 (TypeError); its tool pictures were probed
after the prompt was rendered, so an unreadable one kept its placeholder.

After: both count routes answer the prompt the same request to the chat route would read, on every road where the
server knows the picture's token count without running the engine — the separate reader (with the cached-CPU fast
path), NemoChonk's ncx/ncsy serve-side grid expansion, and the DSI picture builders' spans. Where only the engine
knows the count (Hy4-Flash .strata builds, Inkling-2-Mini, Ling-3.2-Air, the NemoChonk community engine, Muse
Glimmer), the count stays what it was. Where the chat would refuse the request, both count routes answer the
chat's own 400 (the family's NO_IMAGES_REPLY, or the started-without-the-vision-encoder message); a picture a tool
returned that the server cannot read counts as the note the chat's prompt carries. A count of a cached tool
picture never queues behind a running answer, a count before the engine's first start answers what it answered
before (no model is loaded for it), and a page of another origin can name no local file on either count route.
Text-only counts are unchanged on every route.

## Related discussion

n/a — no linked issue; the work was requested directly in the fork's task queue.

## Scope and cleanroom

Single area: `terminal/serve/server.py` and `terminal/serve/test_server.py` (the serve layer only; no engine
files, no other families' modules changed; `_prepare` is byte for byte as it was). Cleanroom: `python3
tools/check_no_ggml.py --sources` — 0 problems; no ggml/llama.cpp/MMQ/MITNC-1.0 code anywhere in the change
(Python serve logic only). AI assistance was used to write the change; every line was read and every check below
run by the author.

## Approach

A new `Service.count_prompt_images(messages, ids, ...)` mirrors `_prepare`'s picture roads in the same order and
answers the count routes' question without side effects a count may not have: no encoder start for a cached
picture (the existing `count_only` fast path is inherited), no files left behind (the ncx road's temporary
pictures are unlinked in `finally` — also when the expansion raises; the DSI spans are computed with the same
`prepare()`/`span()` functions `build()` uses, without writing the DSI1 file), no `self.embeddings` writes,
`store=False` stays, offline mode keeps refusing URL downloads. Both count routes run the same steps the chat
route runs before it renders: `_no_local_images` (a security rule — from this change on count_tokens opens picture
files), then the tool-picture notes through `count_tool_image_notes`, which skips the note pass when every tool
picture is already in the reader's cache (the note pass's encode probe takes the engine's FIFO turn even for a
cached picture, and a count must not wait for a running answer). Where the chat would refuse, the count refuses
with the chat's own reason; before the engine's first start (`svc.loaded()` false, no `images` key in
`engine.info`) whether the model reads pictures is not known, so the count answers what it answered before. Muse
roads (the engine reading itself, MuseVision) are left as they are: the per-picture sizing is not exposed yet, and
the /tokenize response keeps its `count == len(tokens)` invariant. The fix for the /tokenize note order is its own
commit (`eb74c26b4`), red test first.

## Validation

**Passed:**
<!-- exact command, commit SHA / Strata version, GPU/VRAM/OS, observed result or log -->
- `python3 -m pytest terminal/serve/test_server.py terminal/serve/test_remote.py terminal/serve/test_request_hardening.py terminal/serve/test_anthropic_base_url.py -q` — before (main @ 1b7dea2bd): **621 passed, 5 skipped, 820 subtests passed**; after (feature/001138-count-pictures-in @ 52302039d, merged with main @ ffcbf92c7): **633 passed, 5 skipped, 820 subtests passed** (+12 new tests, no existing test changed).
- `python3 -m pytest terminal/serve/test_has_vision.py terminal/serve/test_hy4_flash.py terminal/serve/test_dsv41_1214.py -q` — before: **54 passed**; after, with `test_nemochonk_images.py`: **69 passed, 1 skipped**.
- All eight files together, after: `python3 -m pytest terminal/serve/test_server.py terminal/serve/test_remote.py terminal/serve/test_request_hardening.py terminal/serve/test_anthropic_base_url.py terminal/serve/test_has_vision.py terminal/serve/test_hy4_flash.py terminal/serve/test_dsv41_1214.py terminal/serve/test_nemochonk_images.py -q` — **702 passed, 6 skipped, 820 subtests passed**.
- The new class was also run against main's `terminal/serve/server.py`: **9 of 12 failed for the reasons the tests name** (the placeholder-count mismatches, the missing notes, the wrong refusal reasons, the 500-free DSI road check, the ncx road); the /tokenize note-order test failed against the pre-fix order. The three that pass on main are guards (text-only unchanged, not-started answers today, no-wait).
- `python3 tools/check_no_ggml.py --sources` — 0 problems.
- Diff: 315 insertions(+), 5 deletions(-) — 320 changed lines with tests.
Machine: Helix sandbox (Linux, no GPU used; MockEngine and the fake picture reader only — no model run, no model downloaded).

**Failed:**
<!-- exact command and failure, or "none observed" -->
none observed

**Not run:**
<!-- check, why, and what stays unverified -->
- The full `tools/check` suite — not run per this repository's validation policy for Python-only serve changes in
  this sandbox; the fork check on GitHub runs it.
- Any real model or real engine — no model was downloaded; the picture-road behaviour on real hardware (a
  NemoChonk ncx engine's grid counts against the engine's own refusal, the DSI spans against the engine's GENI
  line, a real reader's cache behaviour) stays unverified.
- Metal / CUDA / HIP / SYCL builds — n/a: no engine file is touched.

## Quality and parity

n/a — no model math or kernels changed; this is serve-layer request validation and counting only.

## Limits

- Roads where only the engine knows the picture count (Hy4-Flash .strata builds, Inkling-2-Mini, Ling-3.2-Air,
  the NemoChonk community engine) and the Muse roads (the engine reading itself, MuseVision) still undercount a
  picture as its placeholder token — as before this change; a later ticket can cover Muse once per-picture sizing
  is exposed.
- `strata-tool-media:` references are left out of the counts: `_prepare` resolves them, but they come from
  Strata's own web page with `strata_mcp` (which /tokenize refuses) and never over /v1/messages; such a tool
  picture may count as its note.
- Claude Code's behaviour on a 400 from count_tokens was not verifiable from public documentation; the refusal
  choice follows the documented API contract (count_tokens validates like the messages API).
