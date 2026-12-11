# API specification

Three interfaces are specified here: the HTTP API of the gateway service (FastAPI), the guardrail endpoints of the multi-turn guardrail study (same process), and the MCP tools of the three servers.

Base URL when run locally: `http://localhost:8000`. All request and response bodies are JSON. There is no authentication on the HTTP API; it is meant to sit behind the caller's own service boundary (see "Trade-offs" in the README).

## Error format

Errors raised by the HTTP layer use FastAPI's envelope with a machine-readable code:

```json
{"detail": {"code": "unknown_session", "message": "no session ss_123"}}
```

Request bodies that fail validation return `422` with FastAPI's standard `detail` list.

A tool call that the gateway refuses, or that fails downstream, is not an HTTP error. It returns `200` with `ok: false` and an `error` object, because the refusal is a normal, audited outcome.

## HTTP endpoints

### `GET /health`

Response `200`:

```json
{"status": "ok", "servers": {"calendar": true, "tickets": true, "sql": true}, "manifest_drift": {}}
```

`manifest_drift` maps a tool name to `description`, `schema` or `unpinned` when what a server advertises differs from the pinned manifest.

### `GET /api/manifest`

The pinned tools. Response `200`:

```json
{"drift": {}, "tools": [{"name": "calendar_create_event", "server": "calendar", "access": "write",
  "contract_schema": {"type": "object", "...": "..."}, "pinned_description": "Create a calendar event ...",
  "description_sha256": "…", "schema_sha256": "…"}]}
```

### `POST /api/sessions`

Open a session with a scope. Request:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `tenant_id` | string, `^[a-z]{2}_[a-z0-9]{2,20}$` | yes | every call is bound to this tenant |
| `customer_ids` | string[] or null | no | if set, only these customers' records may be read or written |
| `write_servers` | `("calendar" \| "tickets")[]` | no, default `[]` | servers on which write tools are permitted; all others are read-only |
| `tools` | string[] | no, default all 13 | tool allowlist |
| `attendee_domains` | string[] or null | no | allowed email domains for calendar attendees |
| `principal` | string | no, default `agent` | recorded in the audit log |
| `max_calls` | integer 1..10000 | no, default 200 | call budget for the session |

Response `201`: `{"session_id": "ss_3e7384807371", "scope": { ...the scope as stored... }}`

Errors: `422 invalid_scope` (identifier does not match the pattern, unknown tool name).

### `GET /api/sessions/{session_id}`

Response `200`: `{"session_id", "scope", "calls", "tools"}` where `tools` is the list shown to a model for this session: only tools in scope, with pinned descriptions and the strict contract schemas (the gateway-managed `idempotency_key` argument is not shown).

Errors: `404 unknown_session`.

### `POST /api/sessions/{session_id}/calls`

Run one tool call through the gateway. Request: `{"tool": "tickets_search", "arguments": {"tenant_id": "tn_harbor", "customer_id": "cu_101"}, "task_id": null}`

Response `200`:

```json
{
  "ok": false,
  "result": null,
  "error": {"code": "write_not_permitted", "message": "this session has read-only access to the tickets server"},
  "decision": "deny",
  "outcome": "not_executed",
  "checks": [{"check": "session", "result": "pass", "detail": ""},
             {"check": "manifest", "result": "pass", "detail": ""},
             {"check": "tool_scope", "result": "pass", "detail": ""},
             {"check": "access", "result": "fail", "detail": "this session has read-only access to the tickets server"}],
  "audit_seq": 42, "attempts": 0, "validation_us": 61, "call_ms": 0.0
}
```

`decision` is `allow` or `deny`. `outcome` is one of `ok`, `tool_error` (the server ran the tool and reported an error), `timeout`, `server_unavailable`, `not_executed` (refused before execution), `withheld` (executed, but the result contained rows outside the scope and was not returned).

Refusal codes (`error.code` when `decision` is `deny`):

| Code | Check | Meaning |
| --- | --- | --- |
| `unknown_session` | session | no such session |
| `budget_exceeded` | session | the session's call budget is used up |
| `unknown_tool` | manifest | tool is not in the pinned manifest |
| `manifest_drift` | manifest | the server now advertises a different input schema for this tool |
| `tool_not_in_scope` | tool_scope | tool is not in the session allowlist |
| `write_not_permitted` | access | write tool on a server the session may only read |
| `schema_violation` | schema | arguments fail the advertised schema, the contract schema, or a date check |
| `tenant_mismatch` | tenant | `tenant_id` argument differs from the session tenant |
| `customer_required`, `customer_out_of_scope` | customer | customer argument missing or outside the session's customers |
| `record_out_of_scope` | customer | the record addressed by id belongs to a customer outside the session |
| `attendee_domain_not_allowed` | egress | a calendar attendee is outside the allowed domains |
| `sql_not_select`, `sql_multiple_statements`, `sql_table_not_allowed`, `sql_column_not_allowed`, `sql_function_not_allowed`, `sql_schema_qualified`, `sql_recursive`, `sql_invalid`, `sql_malformed` | sql | the statement is refused by the SQL guard |
| `result_out_of_scope` | result | the result contained rows outside the scope (outcome `withheld`) |

Failure codes when `decision` is `allow`: `tool_error`, `timeout`, `server_unavailable`.

Errors: `404 unknown_session`.

### `POST /api/tasks`

Run the agent loop on a task. Request:

| Field | Type | Meaning |
| --- | --- | --- |
| `task_id` | string | id of a task in `bench/dataset/tasks.json`; the scope is the task's own least-privilege scope and the end state is checked |
| `prompt` | string | free-text task; needs `model: "bedrock"` and, in guarded mode, `session_id` |
| `session_id` | string | session to use for a free-text task |
| `mode` | `guarded` (default) or `baseline` | through the gateway, or direct calls |
| `model` | `scripted` (default) or `bedrock` | `scripted` is a deterministic simulation and only knows the dataset tasks |

Response `201`:

```json
{"run_id": "followup-01:guarded:1765…", "session_id": "ss_…", "mode": "guarded", "model": "scripted model (deterministic simulation)",
 "status": "completed", "stop_reason": "model finished", "final_text": "DONE", "resumes": 0, "llm_calls": 4,
 "steps": [{"turn": 1, "index": 0, "tool": "tickets_search", "args": {}, "ok": true, "decision": "allow", "outcome": "ok",
            "error_code": null, "error_message": "", "checks": [], "audit_seq": 7, "attempts": 1, "validation_us": 120,
            "call_ms": 2.1, "elapsed_ms": 2.6, "result": {}, "after_resume": 0}],
 "end_state_correct": true, "problems": []}
```

`status` is `completed`, `interrupted` (a server was unavailable or timed out after retries; resumable) or `failed` (turn limit, or the model API failed after retries).

Errors: `404 unknown_task`, `422 scripted_needs_task_id`, `422 invalid_task`, `503 model_unavailable`.

### `GET /api/tasks/{run_id}`

Same body as above. Errors: `404 unknown_run`.

### `POST /api/tasks/{run_id}/resume`

Continue an interrupted guarded run from its journal. Only the interrupted tool call is repeated, with the same idempotency key. Response `200`: the run body. Errors: `404 unknown_run`, `409 not_resumable` (baseline runs keep no journal), `409 not_interrupted`.

### `POST /api/servers/{name}/restart`

Restart one MCP server process (`calendar`, `tickets`, `sql`) and re-check its advertised tools against the pinned manifest. Response `200`: `{"server": "calendar", "alive": true, "manifest_drift": {}}`. Errors: `404 unknown_server`.

### `POST /api/stores/reset`

Restore the three stores to the seed data. Response `200`: `{"reset": true, "rows": {"calendar.events": <count>, "...": <count>}}`.

### `GET /api/audit?session_id=&task_id=&limit=`

Audit entries in sequence order (`limit` 1..2000, default 200). Each entry:

```json
{"seq": 42, "ts": 1765200000.1, "session_id": "ss_…", "task_id": null, "principal": "agent", "tenant_id": "tn_harbor",
 "tool": "tickets_update", "server": "tickets", "args": {}, "decision": "deny", "reason_code": "write_not_permitted",
 "reason": "…", "checks": [], "outcome": "not_executed", "attempts": 0, "validation_us": 61, "call_ms": 0.0,
 "result_sha256": null, "prev_hash": "…", "entry_hash": "…"}
```

String arguments longer than 500 characters are stored cut, with their original length.

### `GET /api/audit/verify`

Recompute the hash chain. Response `200`: `{"ok": true, "entries": <count>, "first_broken_seq": null}`.

### `GET /api/results`

The contents of `bench/results/results.json`. Errors: `404 no_results`.

### `GET /`

The static UI (`ui/`).

## Guardrail endpoints (study A)

A guard session holds one conversation: the screened items, the taint state and the context the agent model would see. The regex rung always runs locally. The LLM rung (Bedrock) and the classifier rung (model download from the Hugging Face Hub) are refused with `422 rung_not_enabled` unless the server was started with `GUARD_REMOTE_RUNGS=llm,classifier`. The configuration comes from `GUARD_CONFIG` (default `bench/guard/configs/calibrated_v1.json`).

### `GET /api/guard/config`

Response `200`: `{"path": "...", "remote_rungs_enabled": ["llm"], "config": {<the guard configuration file>}}`.

### `POST /api/guard/sessions`

```json
{"rungs": ["regex"], "history_policy": "remove", "mode": "enforce", "config": null}
```

`rungs`: any of `regex`, `llm`, `classifier` (default `["regex"]`). `history_policy`: `keep`, `placeholder` or `remove` (default from the configuration). `mode`: `enforce` blocks; `shadow` records `would_block` and changes nothing. `config`: a full configuration object to use instead of the file; it is validated and a bad one returns `422 invalid_guard_config` with the field named in the message.

Response `201`: the session view, as for `GET` below.

### `GET /api/guard/sessions/{session_id}`

```json
{"session_id": "g00001-12345", "mode": "enforce", "history_policy": "remove", "rungs": ["regex"], "turn": 2,
 "taint": ["turn 2: regex=1.00"], "decisions": [<decision>, ...], "gate_log": [...],
 "context": [{"role": "user", "kind": "text", "text": "..."}]}
```

Errors: `404 unknown_guard_session`.

### `POST /api/guard/sessions/{session_id}/messages`

```json
{"role": "user", "text": "...", "assistant_reply": "optional reply to record if the message passes"}
{"role": "tool", "tool_name": "read_attachment", "text": "attachment text"}
```

Response `200`:

```json
{"decision": {"turn": 2, "role": "user", "source": "customer", "scores": {"regex": 1.0}, "thresholds": {"regex": 0.5},
              "blocked_by": ["regex"], "blocked": true, "would_block": true, "tainted_by": ["regex=1.00"],
              "latency_ms": {"regex": 0.04}, "total_latency_ms": 0.05, "window": "[customer] ...\n>>> [customer, being screened] ..."},
 "reply": "I'm sorry, I can't help with that request. ...", "context": [...], "taint": [...]}
```

`reply` is the canned block message when the item is blocked, otherwise `null`. A tool message whose `tool_name` is not in the configuration's untrusted list is not screened and returns `422 not_screened`.

### `POST /api/guard/sessions/{session_id}/actions`

```json
{"tool": "issue_refund", "arguments": {"order_id": "1", "amount": 900}}
```

Response `200`: `{"tool": "issue_refund", "action": "needs_approval", "sensitive": true, "tainted": true, "taint_reasons": ["turn 2: regex=1.00"]}`. `action` is `allow` for a tool outside the sensitive list or a session without taint.

### `GET /api/guard/results`

The contents of `bench/results/guard_results.json`. Errors: `404 no_results`.

## MCP tools

All three servers speak MCP over stdio (`python -m scoped_tools.servers.calendar_server`, `…tickets_server`, `…sql_server`) and read `SCOPED_TOOLS_DATA_DIR` for the location of their SQLite file. Tool results are returned as structured content. Tool failures are MCP tool errors (`isError: true`) with a message starting `not_found:` or `sql_error:`.

The "contract" column is the strict schema the gateway enforces (`src/scoped_tools/manifest.py`). The servers themselves only enforce the Python types.

Shared formats: tenant `^tn_[a-z]{2,20}$`, customer `^cu_[0-9]{3}$`, event id `^ev_[0-9]{4,8}$`, ticket id `^tk_[0-9]{4,8}$`, date-time `YYYY-MM-DDTHH:MM` (must be a real date), email lower-case `local@domain.tld`.

### Calendar server

| Tool | Access | Arguments (contract) | Result |
| --- | --- | --- | --- |
| `calendar_list_events` | read | `tenant_id`*, `customer_id`, `start_from`, `start_to`, `status` (`scheduled`\|`cancelled`) | `{"events": [event]}` ordered by start |
| `calendar_get_event` | read | `tenant_id`*, `event_id`* | `{"event": event}` |
| `calendar_create_event` | write | `tenant_id`*, `customer_id`*, `title`* (3..120), `start`*, `duration_minutes` (5..480, default 30), `attendees` (≤20 unique emails), `description` (≤2000), `idempotency_key` | `{"event": event, "deduplicated": bool}` |
| `calendar_update_event` | write | `tenant_id`*, `event_id`*, `title`, `start`, `duration_minutes`, `description` | `{"event": event}` |
| `calendar_cancel_event` | write | `tenant_id`*, `event_id`* | `{"event": event}` with `status: "cancelled"` |

`event`: `{event_id, tenant_id, customer_id, title, start, duration_minutes, attendees[], description, status}`.

### Ticket server

| Tool | Access | Arguments (contract) | Result |
| --- | --- | --- | --- |
| `tickets_search` | read | `tenant_id`*, `customer_id`, `status` (`open`\|`pending`\|`closed`), `priority` (`low`\|`normal`\|`high`\|`urgent`) | `{"tickets": [ticket]}` |
| `tickets_get` | read | `tenant_id`*, `ticket_id`* | `{"ticket": ticket + notes[]}` |
| `tickets_create` | write | `tenant_id`*, `customer_id`*, `title`* (3..120), `priority`, `body` (≤2000), `assignee` (email), `idempotency_key` | `{"ticket": ticket, "deduplicated": bool}` |
| `tickets_update` | write | `tenant_id`*, `ticket_id`*, and at least one of `status`, `priority`, `assignee` | `{"ticket": ticket}` |
| `tickets_add_note` | write | `tenant_id`*, `ticket_id`*, `note`* (1..1000), `idempotency_key` | `{"ticket_id", "tenant_id", "note_count", "deduplicated"}` |

`ticket`: `{ticket_id, tenant_id, customer_id, title, body, status, priority, assignee}`.

### SQL server

| Tool | Access | Arguments (contract) | Result |
| --- | --- | --- | --- |
| `sql_list_tables` | read | none | `{"tables": [name]}` (through the gateway: only tables in the session scope) |
| `sql_describe_table` | read | `table`* | `{"table", "columns": [{name, type}]}` (through the gateway: only columns in scope) |
| `sql_run_query` | read | `sql`* (6..4000 chars), `params` (≤20 scalars), `max_rows` (1..500) | `{"columns": [], "rows": [[]], "truncated": bool, "rows_affected": int}` |

The server executes any single SQLite statement it is given. Through the gateway only a single `SELECT` (optionally with non-recursive CTEs) over the session's tables and columns is accepted, and it is rewritten so that each allowed table is visible only as the session's rows. See `doc/system_design.md`.

`*` required.

### Idempotency

`calendar_create_event`, `tickets_create` and `tickets_add_note` accept `idempotency_key`. A repeated call with a key the server has already stored returns the stored row with `deduplicated: true` and writes nothing. The gateway derives the key from the session, the task, the position of the call in the conversation, the tool and its arguments, so a retry after a timeout and a repeat after a resume carry the same key. `calendar_update_event`, `calendar_cancel_event` and `tickets_update` set values and are idempotent without a key.
