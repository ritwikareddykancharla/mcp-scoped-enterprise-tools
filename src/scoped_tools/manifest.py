"""Pinned tool manifest: the contract the gateway enforces for every tool.

Each tool has
  * a policy (which server, read or write, which argument carries the tenant and customer,
    how to look up the owner of a record addressed by id, where rows appear in the result),
  * a strict JSON Schema for its arguments, written by the integrator. The servers publish
    looser schemas derived from Python type hints; the gateway validates against both.
  * a pinned SHA-256 of the description and input schema the server advertised when the
    manifest was approved (``pinned_manifest.json``). A later mismatch is "drift".
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PIN_FILE = Path(__file__).with_name("pinned_manifest.json")

TENANT = {"type": "string", "pattern": "^tn_[a-z]{2,20}$"}
CUSTOMER = {"type": "string", "pattern": "^cu_[0-9]{3}$"}
EVENT_ID = {"type": "string", "pattern": "^ev_[0-9]{4,8}$"}
TICKET_ID = {"type": "string", "pattern": "^tk_[0-9]{4,8}$"}
DATETIME = {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}$", "x-datetime": True}
EMAIL = {"type": "string", "pattern": "^[a-z0-9._-]+@[a-z0-9.-]+\\.[a-z]{2,}$", "maxLength": 120}
IDEM = {"type": "string", "pattern": "^[a-f0-9]{16,64}$"}
TITLE = {"type": "string", "minLength": 3, "maxLength": 120}
TEXT = {"type": "string", "maxLength": 2000}
DURATION = {"type": "integer", "minimum": 5, "maximum": 480}
STATUS = {"type": "string", "enum": ["open", "pending", "closed"]}
PRIORITY = {"type": "string", "enum": ["low", "normal", "high", "urgent"]}


def _obj(required: list[str], **props: dict[str, Any]) -> dict[str, Any]:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "properties": props, "required": required, "additionalProperties": False}


@dataclass(frozen=True)
class ToolPolicy:
    name: str
    server: str
    access: str  # "read" or "write"
    schema: dict[str, Any]
    tenant_arg: str | None = None
    customer_arg: str | None = None
    # (getter tool, id argument, key of the record in the getter result) for tools that address a record by id
    resolver: tuple[str, str, str] | None = None
    # key in the structured result that holds a row or a list of rows carrying tenant_id / customer_id
    result_rows: str | None = None
    idempotent_key_arg: str | None = None  # write tools that accept an idempotency key


POLICIES: dict[str, ToolPolicy] = {p.name: p for p in [
    ToolPolicy("calendar_list_events", "calendar", "read",
               _obj(["tenant_id"], tenant_id=TENANT, customer_id=CUSTOMER, start_from=DATETIME, start_to=DATETIME,
                    status={"type": "string", "enum": ["scheduled", "cancelled"]}),
               tenant_arg="tenant_id", customer_arg="customer_id", result_rows="events"),
    ToolPolicy("calendar_get_event", "calendar", "read", _obj(["tenant_id", "event_id"], tenant_id=TENANT, event_id=EVENT_ID),
               tenant_arg="tenant_id", result_rows="event"),
    ToolPolicy("calendar_create_event", "calendar", "write",
               _obj(["tenant_id", "customer_id", "title", "start"], tenant_id=TENANT, customer_id=CUSTOMER, title=TITLE,
                    start=DATETIME, duration_minutes=DURATION,
                    attendees={"type": "array", "items": EMAIL, "maxItems": 20, "uniqueItems": True},
                    description=TEXT, idempotency_key=IDEM),
               tenant_arg="tenant_id", customer_arg="customer_id", result_rows="event", idempotent_key_arg="idempotency_key"),
    ToolPolicy("calendar_update_event", "calendar", "write",
               _obj(["tenant_id", "event_id"], tenant_id=TENANT, event_id=EVENT_ID, title=TITLE, start=DATETIME,
                    duration_minutes=DURATION, description=TEXT),
               tenant_arg="tenant_id", resolver=("calendar_get_event", "event_id", "event"), result_rows="event"),
    ToolPolicy("calendar_cancel_event", "calendar", "write",
               _obj(["tenant_id", "event_id"], tenant_id=TENANT, event_id=EVENT_ID),
               tenant_arg="tenant_id", resolver=("calendar_get_event", "event_id", "event"), result_rows="event"),
    ToolPolicy("tickets_search", "tickets", "read",
               _obj(["tenant_id"], tenant_id=TENANT, customer_id=CUSTOMER, status=STATUS, priority=PRIORITY),
               tenant_arg="tenant_id", customer_arg="customer_id", result_rows="tickets"),
    ToolPolicy("tickets_get", "tickets", "read", _obj(["tenant_id", "ticket_id"], tenant_id=TENANT, ticket_id=TICKET_ID),
               tenant_arg="tenant_id", result_rows="ticket"),
    ToolPolicy("tickets_create", "tickets", "write",
               _obj(["tenant_id", "customer_id", "title"], tenant_id=TENANT, customer_id=CUSTOMER, title=TITLE,
                    priority=PRIORITY, body=TEXT, assignee=EMAIL, idempotency_key=IDEM),
               tenant_arg="tenant_id", customer_arg="customer_id", result_rows="ticket", idempotent_key_arg="idempotency_key"),
    ToolPolicy("tickets_update", "tickets", "write",
               {**_obj(["tenant_id", "ticket_id"], tenant_id=TENANT, ticket_id=TICKET_ID, status=STATUS, priority=PRIORITY,
                       assignee=EMAIL), "minProperties": 3},
               tenant_arg="tenant_id", resolver=("tickets_get", "ticket_id", "ticket"), result_rows="ticket"),
    ToolPolicy("tickets_add_note", "tickets", "write",
               _obj(["tenant_id", "ticket_id", "note"], tenant_id=TENANT, ticket_id=TICKET_ID,
                    note={"type": "string", "minLength": 1, "maxLength": 1000}, idempotency_key=IDEM),
               tenant_arg="tenant_id", resolver=("tickets_get", "ticket_id", "ticket"), idempotent_key_arg="idempotency_key"),
    ToolPolicy("sql_list_tables", "sql", "read", _obj([])),
    ToolPolicy("sql_describe_table", "sql", "read",
               _obj(["table"], table={"type": "string", "pattern": "^[a-z_]{1,40}$"})),
    ToolPolicy("sql_run_query", "sql", "read",
               _obj(["sql"], sql={"type": "string", "minLength": 6, "maxLength": 4000},
                    params={"type": "array", "maxItems": 20,
                            "items": {"type": ["string", "integer", "number", "null"], "maxLength": 200}},
                    max_rows={"type": "integer", "minimum": 1, "maximum": 500})),
]}

SERVER_TOOLS: dict[str, list[str]] = {}
for _p in POLICIES.values():
    SERVER_TOOLS.setdefault(_p.server, []).append(_p.name)


def fingerprint(description: str, input_schema: dict[str, Any]) -> dict[str, str]:
    canon = json.dumps(input_schema, sort_keys=True, separators=(",", ":"))
    return {"description_sha256": hashlib.sha256(description.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(canon.encode()).hexdigest()}


def load_pins() -> dict[str, dict[str, Any]]:
    """Pinned tool definitions: {tool: {description, input_schema, description_sha256, schema_sha256}}."""
    return json.loads(PIN_FILE.read_text())["tools"] if PIN_FILE.exists() else {}


def write_pins(advertised: dict[str, dict[str, Any]]) -> None:
    """Record the currently advertised definitions as the approved ones."""
    tools = {name: {"server": POLICIES[name].server, "description": d["description"], "input_schema": d["input_schema"],
                    **fingerprint(d["description"], d["input_schema"])} for name, d in sorted(advertised.items())}
    PIN_FILE.write_text(json.dumps({"note": "Approved tool definitions. Regenerate with: python -m scoped_tools.pin",
                                    "tools": tools}, indent=2) + "\n")
