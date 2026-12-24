# Design: Carry custom tool calls, tool searches and namespaces through a delegated /v1/responses round

## Context

```
Codex ──> front Strata (--engine remote) ──> upstream Strata (owns model + parser)
              remote_responses()                /v1/responses handler
                └─ _responses_round() reads the upstream's SSE
                     and re-emits Service.run-style Events
              └─ front Assembler (responses.py) rebuilds the client's items
```

Both servers build their Assembler `names` map from the same request
(`server.py::_responses_prepare_remote` L10988-11014): `request_tools(req)` + `client_found_tools(req)`.
The map is `{flat name: (namespace, short name, kind)}`, kinds `function | custom | tool_search`
(`responses.py::_declare` L361-381). The template declares a namespaced tool under its **flat** name
`namespace.name`, a custom tool as a function with one `input` string parameter, and a client
`tool_search` under the shared constant `CLIENT_TOOL_SEARCH = "tool_search"` (responses.py L41).
The model therefore writes flat names; the parser emits flat names; `Assembler._call_item`
(responses.py L920-933) resolves each call back to (namespace, short name, kind) and writes the item.

`remote.py` already imports from `serve.frontend` only; `serve.responses` imports only `serve.frontend`
too, so `from serve.responses import CALL_ITEMS, CLIENT_TOOL_SEARCH` in `remote.py` adds no import cycle.

## The three cases: exact event sequences

All sequences below are what the **real Assembler** writes for the `Service.run` events it receives
(verified against `responses.py` `feed` L837-896, `close` L808-835, `_call_item` L920-933). The tests
will script these by driving a real `Assembler`, not by hand-written literals.

### Case 1 — custom tool call (apply_patch), patch text P

Service events: `tool_start`(name `apply_patch`, id `call_1`), `tool_args` (pieces of the JSON
`{"input": P}` — the parser streams every call the same way), `tool_call`(arguments `{"input": P}`).

| # | Upstream SSE event | Payload essence |
|---|---|---|
| 1 | `response.output_item.added` | item `{"id": "ctc_…", "type": "custom_tool_call", "status": "in_progress", "call_id": "call_1", "name": "apply_patch", "input": ""}` |
| 2 | `response.custom_tool_call_input.delta` | `{"delta": P}` — the whole input, one delta (`feed` holds `tool_args` for non-function items) |
| 3 | `response.custom_tool_call_input.done` | `{"input": P}` |
| 4 | `response.output_item.done` | the item, `status: "completed"`, `input: P` |

**Today:** the front handles only `function_call` on (1), `function_call_arguments.delta`, and
`function_call` + `completed` on (4). Events 1-4 are all dropped → the client gets no item at all;
the turn ends looking done. **After:** (1) yields `tool_start(name="apply_patch")` → the front
Assembler opens its own `custom_tool_call` item; (2)/(3) stay unhandled (no `tool_args`: the Assembler
sends its input whole, at the end); (4) with status `completed` yields one
`tool_call(name="apply_patch", arguments={"input": P})` → the front Assembler unpacks the input and
closes the item. Client event names then match a direct client's exactly.

### Case 2 — tool_search_call (arguments object A)

Service events: `tool_start`(name `tool_search`, id `call_2`), `tool_args` (held), `tool_call`(A).

| # | Upstream SSE event | Payload essence |
|---|---|---|
| 1 | `response.output_item.added` | item `{"id": "tsc_…", "type": "tool_search_call", "status": "in_progress", "call_id": "call_2", "execution": "client", "arguments": {}}` |
| 2 | `response.output_item.done` | same item, `status: "completed"`, `arguments: A` (an **object**; no argument deltas ever) |

**Today:** both dropped → the call never reaches the client. **After:** (1) yields
`tool_start(name="tool_search")` — the item carries no name, so `_responses_round` uses
`CLIENT_TOOL_SEARCH`; (2) yields `tool_call(name="tool_search", arguments=A)` → the front Assembler
sets the object and closes. Client gets added + item done with the object, as a direct client does.

### Case 3 — namespaced function call (namespace `mcp__fs`, tool `read`)

Service events: `tool_start`(name `mcp__fs.read`, id `call_3`), `tool_args` pieces, `tool_call`.

| # | Upstream SSE event | Payload essence |
|---|---|---|
| 1 | `response.output_item.added` | item `{"id": "fc_…", "type": "function_call", "status": "in_progress", "call_id": "call_3", "name": "read", "arguments": "", "namespace": "mcp__fs"}` — **short name** + namespace |
| 2 | `response.function_call_arguments.delta` × N | argument JSON pieces |
| 3 | `response.function_call_arguments.done` | `{"name": "read", "arguments": "…"}` |
| 4 | `response.output_item.done` | item completed, name `read`, `namespace: "mcp__fs"`, arguments JSON string |

**Today:** the front's `tool_start`/`tool_args`/`tool_call` all carry the short name `read` (the
namespace field is dropped). The front Assembler's `self.names` is keyed by the flat `mcp__fs.read`,
so the lookup misses and `_call_item`'s fallback `(None, name, "function")` writes a plain
function call without the namespace. **After:** `_responses_round` reconstructs the flat name
(`namespace` + `name`) for the `tool_start` and `tool_call` events; the front Assembler then hits its
own entry and writes `name: "read"`, `namespace: "mcp__fs"` — exactly a direct client's item.
Argument deltas keep flowing as `tool_args` (the Assembler buffers them into the item).

## The fix (terminal/serve/remote.py only)

One helper beside the round functions, plus two widened branches in `_responses_round`:

```python
def _call_name(item: dict) -> str:
    """The name the front's own Assembler looks its names entry up by: the template's flat name
    (`namespace.name`; the upstream item carries the short one), or the tool_search template name
    (the item carries no name)."""
    name = CLIENT_TOOL_SEARCH if item.get("type") == "tool_search_call" else (item.get("name") or "")
    ns = item.get("namespace")
    return f"{ns}.{name}" if isinstance(ns, str) and ns and name else name
```

- `response.output_item.added`: gate on `item.get("type") in CALL_ITEMS` (was `== "function_call"`);
  entry keeps the item type as `kind`, `name` = `_call_name(item)`; same `tool_start` yield.
- `response.output_item.done`:

```python
t = item.get("type")
whole = t in CALL_ITEMS and item.get("status") == "completed"
if t == "custom_tool_call":                    # the input is text, sent whole at its end
    arguments = {"input": item.get("input")} if whole else None
elif t == "tool_search_call":                  # the client reads an object, sent whole
    a = item.get("arguments")
    arguments = (a if isinstance(a, dict) else {}) if whole else None
else:                                          # function_call, as today
    arguments = _tool_arguments(item.get("arguments") or "") if whole else None
if arguments is not None:
    yield "event", Event("tool_call", call=ToolCall(name=_call_name(item), arguments=arguments,
                                                    id=item.get("call_id") or item.get("id")))
```

- `response.custom_tool_call_input.delta` / `.done` / `function_call_arguments.done` stay unhandled:
  the front Assembler regenerates all three itself at close, from the `tool_args` text or the
  `tool_call` event's arguments.

**Why `remote_responses` stays unchanged:** the request's tool names are not needed. The upstream
item itself carries `namespace` + short name (the flat name is reconstructible) and the item type
identifies the call; the front Assembler resolves the kind from its own `names` map, built from the
same request both servers parsed. Only the tool-search item carries no name, and that name is the
shared constant `CLIENT_TOOL_SEARCH`, not request data.

**Decisions taken (and why):**

- **Take a custom call's input from the `output_item.done` item**, not from accumulating
  `custom_tool_call_input.delta`s: the upstream writes the final input in that item, one handler, one
  source; a cut stream (no `done`) raises `stream.cut()` before anything is passed on (remote.py L791-792).
- **A non-str `input`** (impossible between same-version servers, which always write a str): pass
  `{"input": <value>}` verbatim; the front Assembler's own fallback re-wraps non-str input with
  `json.dumps` — degraded, not silent.
- **Version drift fallback (accepted):** if the front's `names` map misses the flat name, its
  Assembler's existing fallback writes a plain `function_call` under the flat name — the same
  fallback a local server uses for an undeclared tool. Visible, never a silent drop.
- The done-side handler does not consult the added-side entry (unchanged shape): an unannounced call
  item still round-trips through the Assembler's "not announced while written" branch, which
  reconstructs the right item from the flat name.

## Found, not changed

- **`_openai_round` (chat completions): no equivalent loss.** The upstream's `openai_chunks`
  (server.py L8997-9012) writes `function.name = ev.call.name` — the flat template name — and the
  front passes the name through verbatim, so a delegated client gets the same call a direct one does.
  Chat has no `custom_tool_call`/`tool_search_call` item types at all (a custom tool is a plain
  function with an `input` parameter on that route).
- **`_anthropic_round` (/v1/messages): no equivalent loss.** `anthropic_events` (server.py L9168-9172)
  writes `block.name = ev.call.name` (flat); the front passes it through unchanged.
- The Responses route is the only one where an Assembler *rewrites* the name (short + namespace) and
  invents name-less item types — which is why only `_responses_round` needed the fix.

## Test design (terminal/serve/test_remote.py)

One new `ScriptedBase` class with a driver that scripts **the real Assembler's** output:

```python
class DelegatedCallItems(ScriptedBase):
    """A custom tool call, a client tool search and a namespaced function reach the front-end's client
    as a direct client gets them: the host scripts what the real Assembler writes for the same Service
    events, and the front's items are compared against that Assembler's own output."""

    def round(self, req, *events):
        _, names, _ = request_tools(req)
        asm = Assembler(req, "scripted", 0, names, False)
        out = asm.start()
        for ev in events:
            out += asm.feed(ev)
        out += asm.finish({"finish": "stop", "completion_tokens": 5, "prompt_tokens": 100})
        self.host.script([out])
        body = post(self.base, RESPONSES, {**ASK[RESPONSES], **req})[1]
        return body, [{k: v for k, v in it.items() if k != "id"} for it in asm.response["output"]]
```

- `test_custom_tool_call`: req tools `[{"type": "custom", "name": "apply_patch", …}]`; events
  `tool_start` + a `tool_args` piece (realistic, held) + `tool_call({"input": P})`. Assert front items
  == Assembler items (id excluded) and `output[0]["input"] == P` verbatim, status `completed`.
- `test_tool_search_call`: req tools `[{"type": "tool_search"}]`; events `tool_start` + two
  `tool_args` pieces (held) + `tool_call({"query": "read a file"})`. Assert the item arrives with
  `arguments` the object, `execution: "client"`.
- `test_namespaced_function_call`: req tools a namespace holding `read`; events with flat name
  `mcp__fs.read`. Assert the item carries `name: "read"`, `namespace: "mcp__fs"`, the JSON-string
  arguments, `status: "completed"`.
- `test_an_incomplete_custom_call_is_not_passed_on`: the scripted round's `tool_call` is omitted and
  the done item says `incomplete`; the front's item is `("custom_tool_call", "incomplete")` (the
  Assembler closes its open item at finish), mirroring `UnfinishedCall.test_responses` L750-762.
- `test_a_custom_call_streams_as_a_direct_client_sees_it`: same scripted round via `post_stream`;
  the front client's event-name sequence equals `[e["type"] for e in scripted_events]` (added →
  input delta → input done → item done → completed). These tests run in milliseconds, so the front's
  15 s keep-alive never fires.

New imports in the test: `Event`, `ToolCall` (serve.frontend), `Assembler`, `request_tools`
(serve.responses). Expected size: ~55-65 test lines, ~25 fix lines — well under the 200-line budget.

## Notes for future agents (learnings)

- The Assembler's `names` map is keyed by the **flat** template name and the item carries the **short**
  name + namespace; anything translating items between servers must rebuild the flat name
  (`namespace.name`) before handing a call to an Assembler.
- The upstream Assembler never streams a custom call's input (held until `tool_call`) and never
  streams tool-search arguments; argument deltas exist only for `function_call` items. A translator
  can therefore treat `custom_tool_call_input.*` and `tool_search_call` as "whole at item done".
- `tool_search` has no name of its own; its template name is the shared constant `CLIENT_TOOL_SEARCH`
  (responses.py L41). Import it; do not re-type the literal.
- `stream.cut()` (remote.py L791-792) means a cut upstream round never delivers a half call — the
  incomplete-call rule only needs to gate the `output_item.done` status.
- In this fork, `serve/` tests run from `terminal/` with the repo-root `.venv`
  (`../.venv/bin/python -m pytest serve/test_remote.py -q`); `timeout` the run, as sandbox turns are short.

## Implementation notes (added while implementing)

- **`ScriptedHost.script(*rounds)` takes one LIST per request round.** Passing `script([out])` wraps the
  round in a second list, so the whole round goes out as ONE `data:` line containing a JSON array; the
  front's `_json_of` sees a list, skips it, and the round ends `finish is None` → `stream.cut()` (503
  "without a finish reason"). The correct call is `self.host.script(out)`. Symptom to remember: a
  scripted-host test where the front reports "0 tokens (delegated, error)".
- **A client-side `tool_search` tool must carry `"execution": "client"`** (responses.py `_declare_tools`
  L406). Without it the tool is treated as a hosted OpenAI tool and skipped, so `request_tools` never
  declares the `tool_search` template name and the Assembler writes a plain `function_call` instead of
  a `tool_search_call`.
- The three reviewer additions are in: the JSON-text rule (a custom input of `{"input": "x"}` and
  `[1, 2]` arrives as exactly that text — second and third cases of `test_a_custom_tool_call`), the
  mixed turn (text → custom call → function call, same three items, same order, same call ids), and
  the `_call_name` foreign-item check (no `namespace`, and `namespace: null`).
- Counts: red commit `0824a8f61` (6 tests red, old 51 green); fix commit `5bc4abdb0` (136 passed,
  1 skipped, 40 subtests; baseline at the branch point `ffcbf92c7` was 129 passed, 1 skipped,
  40 subtests). Whole diff vs `origin/main`: 2 files, 146 insertions, 8 deletions.
