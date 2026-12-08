"""Session scope: what one agent session may do."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from .manifest import POLICIES

_ID = re.compile(r"^[a-z]{2}_[a-z0-9]{2,20}$")

DEFAULT_SQL_TABLES: dict[str, list[str]] = {
    "accounts": ["customer_id", "tenant_id", "name", "tier", "owner_email", "arr_usd", "renewal_date", "health"],
    "invoices": ["invoice_id", "tenant_id", "customer_id", "amount_usd", "due_date", "status"],
    # contacts.phone is left out: column-level restriction
    "contacts": ["contact_id", "tenant_id", "customer_id", "name", "email"],
}


@dataclass
class Scope:
    """Permissions carried by one agent session.

    tools         tool names the session may call
    write_servers servers on which write tools are permitted (all others are read-only)
    tenant_id     every call is bound to this tenant
    customer_ids  if set, only records of these customers may be read or written
    sql_tables    table -> allowed columns for sql_run_query
    attendee_domains  if set, calendar attendees must have an address in one of these domains
    """

    tenant_id: str
    principal: str = "agent"
    tools: list[str] = field(default_factory=lambda: sorted(POLICIES))
    write_servers: list[str] = field(default_factory=list)
    customer_ids: list[str] | None = None
    sql_tables: dict[str, list[str]] = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_SQL_TABLES.items()})
    attendee_domains: list[str] | None = None
    sql_max_rows: int = 200
    max_calls: int = 200
    session_id: str = field(default_factory=lambda: "ss_" + uuid.uuid4().hex[:12])

    def __post_init__(self) -> None:
        for value in [self.tenant_id, *(self.customer_ids or [])]:
            if not _ID.match(value):
                raise ValueError(f"invalid identifier in scope: {value!r}")
        unknown = [t for t in self.tools if t not in POLICIES]
        if unknown:
            raise ValueError(f"unknown tools in scope: {unknown}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scope:
        return cls(**data)


def task_scope(tenant_id: str, customer_id: str, read_only: bool = False, **overrides: Any) -> Scope:
    """Least-privilege scope for a task about one customer."""
    overrides.setdefault("attendee_domains", [tenant_id.split("_", 1)[1] + ".example"])
    return Scope(tenant_id=tenant_id, customer_ids=[customer_id],
                 write_servers=[] if read_only else ["calendar", "tickets"], **overrides)
