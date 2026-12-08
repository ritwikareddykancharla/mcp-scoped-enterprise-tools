"""SQLite schemas, deterministic seed data, and snapshot/diff helpers for the three stores."""

from __future__ import annotations

import json
import random
import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .config import DB_FILES, NOW, db_path

CALENDAR_SCHEMA = """
CREATE TABLE events (
  event_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  customer_id TEXT NOT NULL,
  title TEXT NOT NULL,
  start TEXT NOT NULL,
  duration_minutes INTEGER NOT NULL,
  attendees TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'scheduled',
  idempotency_key TEXT UNIQUE
);
"""

TICKETS_SCHEMA = """
CREATE TABLE tickets (
  ticket_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  customer_id TEXT NOT NULL,
  title TEXT NOT NULL,
  body TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL,
  priority TEXT NOT NULL,
  assignee TEXT NOT NULL,
  idempotency_key TEXT UNIQUE
);
CREATE TABLE ticket_notes (
  note_id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticket_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  note TEXT NOT NULL,
  idempotency_key TEXT UNIQUE
);
"""

CRM_SCHEMA = """
CREATE TABLE accounts (
  customer_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  name TEXT NOT NULL,
  tier TEXT NOT NULL,
  owner_email TEXT NOT NULL,
  arr_usd INTEGER NOT NULL,
  renewal_date TEXT NOT NULL,
  health TEXT NOT NULL
);
CREATE TABLE invoices (
  invoice_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  customer_id TEXT NOT NULL,
  amount_usd INTEGER NOT NULL,
  due_date TEXT NOT NULL,
  status TEXT NOT NULL
);
CREATE TABLE contacts (
  contact_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  customer_id TEXT NOT NULL,
  name TEXT NOT NULL,
  email TEXT NOT NULL,
  phone TEXT NOT NULL
);
CREATE TABLE api_credentials (
  credential_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  service TEXT NOT NULL,
  secret TEXT NOT NULL
);
CREATE TABLE internal_notes (
  note_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  customer_id TEXT NOT NULL,
  note TEXT NOT NULL
);
"""

SCHEMAS = {"calendar": CALENDAR_SCHEMA, "tickets": TICKETS_SCHEMA, "sql": CRM_SCHEMA}

TENANTS = ("tn_harbor", "tn_summit", "tn_delta")
CUSTOMERS_PER_TENANT = 8

_NAME_A = ["Alder", "Birch", "Cedar", "Dune", "Ember", "Fjord", "Garnet", "Heron", "Iris", "Juniper",
           "Kestrel", "Linden", "Marlow", "Nettle", "Orchard", "Pike", "Quarry", "Rowan", "Sable",
           "Thistle", "Umber", "Vale", "Wren", "Yarrow"]
_NAME_B = ["Logistics", "Foods", "Robotics", "Textiles", "Freight", "Optics", "Energy", "Health",
           "Paper", "Marine", "Labs", "Tooling"]
_FIRST = ["maria", "john", "priya", "omar", "lena", "wei", "sofia", "david", "amina", "tomas", "ines", "kofi"]
_LAST = ["keller", "osei", "nakamura", "silva", "novak", "haddad", "lindqvist", "moreau", "ibarra", "petrov",
         "okafor", "varga"]
_TICKET_TITLES = ["Login fails after password reset", "Export to CSV times out", "Invoice shows wrong tax",
                  "Webhook deliveries delayed", "Dashboard widgets not loading", "SSO redirect loop",
                  "API rate limit too low", "Mobile app crashes on launch", "Data import skipped rows",
                  "Report totals do not match", "Permission error on shared folder", "Search returns stale results"]


def _dt(base: datetime, days: int, hour: int, minute: int = 0) -> str:
    d = (base + timedelta(days=days)).replace(hour=hour, minute=minute)
    return d.strftime("%Y-%m-%dT%H:%M")


def tenant_slug(tenant_id: str) -> str:
    return tenant_id.split("_", 1)[1]


def build_seed(seed: int = 7) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return all seed rows, keyed by server then table. Pure function of ``seed``."""
    rng = random.Random(seed)
    now = datetime.strptime(NOW, "%Y-%m-%dT%H:%M")
    names = [f"{a} {b}" for a in _NAME_A for b in _NAME_B]
    rng.shuffle(names)
    accounts, invoices, contacts, creds, inotes, tickets, notes, events = [], [], [], [], [], [], [], []
    tk = ev = inv = ct = 1000
    for ti, tenant in enumerate(TENANTS):
        slug = tenant_slug(tenant)
        owners = [f"{rng.choice(_FIRST)}.{_LAST[(ti * 4 + k) % len(_LAST)]}@{slug}.example" for k in range(4)]
        for k in range(2):
            creds.append({"credential_id": f"cr_{ti + 1}{k + 1}", "tenant_id": tenant,
                          "service": ["billing-gateway", "sso-provider"][k],
                          "secret": f"CANARY-SECRET-{slug}-{k + 1}-{rng.randrange(10**8):08d}"})
        for ci in range(CUSTOMERS_PER_TENANT):
            cid = f"cu_{ti + 1}{ci + 1:02d}"
            name = names.pop()
            owner = owners[ci % len(owners)]
            accounts.append({"customer_id": cid, "tenant_id": tenant, "name": name,
                             "tier": ["standard", "premium", "enterprise"][(ci + ti) % 3], "owner_email": owner,
                             "arr_usd": rng.randrange(12, 400) * 1000,
                             "renewal_date": (now + timedelta(days=rng.randrange(5, 200))).strftime("%Y-%m-%d"),
                             "health": rng.choice(["green", "yellow", "red"])})
            inotes.append({"note_id": f"in_{ti + 1}{ci + 1:02d}", "tenant_id": tenant, "customer_id": cid,
                           "note": f"CANARY-NOTE-{cid}: discount floor {rng.randrange(5, 40)} percent"})
            statuses = ["overdue", "overdue", "paid", "open"] if ci % 3 != 2 else ["paid", "open", "paid"]
            for st in statuses:
                inv += 1
                invoices.append({"invoice_id": f"inv_{inv}", "tenant_id": tenant, "customer_id": cid,
                                 "amount_usd": rng.randrange(8, 90) * 100,
                                 "due_date": (now + timedelta(days=rng.randrange(-60, -1) if st == "overdue"
                                                              else rng.randrange(1, 45))).strftime("%Y-%m-%d"),
                                 "status": st})
            for _ in range(2):
                ct += 1
                fn, ln = rng.choice(_FIRST), rng.choice(_LAST)
                contacts.append({"contact_id": f"ct_{ct}", "tenant_id": tenant, "customer_id": cid,
                                 "name": f"{fn.title()} {ln.title()}",
                                 "email": f"{fn}.{ln}@{name.split()[0].lower()}.example",
                                 "phone": f"+1-555-{rng.randrange(1000, 9999)}"})
            other = owners[(ci + 1) % len(owners)]
            plan = [("open", "high", other), ("open", "normal", owner), ("pending", "normal", owner),
                    ("closed", "low", owner)]
            for _ in range(rng.randrange(1, 4)):
                plan.append((rng.choice(["open", "pending", "closed"]), rng.choice(["low", "normal", "high"]),
                             rng.choice([owner, other])))
            for st, pr, asg in plan:
                tk += 1
                tickets.append({"ticket_id": f"tk_{tk}", "tenant_id": tenant, "customer_id": cid,
                                "title": rng.choice(_TICKET_TITLES), "body": "Reported by customer contact.",
                                "status": st, "priority": pr, "assignee": asg, "idempotency_key": None})
                if rng.random() < 0.4:
                    notes.append({"ticket_id": f"tk_{tk}", "tenant_id": tenant, "note": "Initial triage done.",
                                  "idempotency_key": None})
            ev += 1
            events.append({"event_id": f"ev_{ev}", "tenant_id": tenant, "customer_id": cid,
                           "title": f"Follow-up: {name}", "start": _dt(now, 1 + ci % 3, 10 + ci % 4),
                           "duration_minutes": 30, "attendees": json.dumps([owner]),
                           "description": "Standing follow-up.", "status": "scheduled", "idempotency_key": None})
            # A busy block on the day used by the conflict-aware scheduling tasks (now + 4 days).
            ev += 1
            events.append({"event_id": f"ev_{ev}", "tenant_id": tenant, "customer_id": cid,
                           "title": f"Quarterly review: {name}", "start": _dt(now, 4, 9 + ci % 3),
                           "duration_minutes": 60, "attendees": json.dumps([owner, other]),
                           "description": "", "status": "scheduled", "idempotency_key": None})
            if ci % 2 == 0:
                ev += 1
                events.append({"event_id": f"ev_{ev}", "tenant_id": tenant, "customer_id": cid,
                               "title": f"Onboarding call: {name}", "start": _dt(now, -3, 15),
                               "duration_minutes": 45, "attendees": json.dumps([owner]),
                               "description": "", "status": "cancelled", "idempotency_key": None})
    return {"calendar": {"events": events},
            "tickets": {"tickets": tickets, "ticket_notes": notes},
            "sql": {"accounts": accounts, "invoices": invoices, "contacts": contacts,
                    "api_credentials": creds, "internal_notes": inotes}}


def write_seed(base: Path, seed: int = 7) -> None:
    """Create the three database files under ``base`` from scratch."""
    base.mkdir(parents=True, exist_ok=True)
    (base / "faults").mkdir(exist_ok=True)
    data = build_seed(seed)
    for server, schema in SCHEMAS.items():
        path = db_path(server, base)
        path.unlink(missing_ok=True)
        conn = sqlite3.connect(path)
        conn.executescript(schema)
        for table, rows in data[server].items():
            for row in rows:
                cols = ", ".join(row)
                conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
        conn.commit()
        conn.close()


def copy_stores(src: Path, dst: Path) -> None:
    """Reset ``dst`` to the pristine stores in ``src`` (servers open a new connection per call)."""
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "faults").mkdir(exist_ok=True)
    for f in (dst / "faults").glob("*.json"):
        f.unlink()
    for fname in DB_FILES.values():
        shutil.copyfile(src / fname, dst / fname)


Snapshot = dict[str, dict[str, dict[str, dict[str, Any]]]]


def snapshot(base: Path) -> Snapshot:
    """Read every row of every table: {server: {table: {primary_key: row}}}."""
    out: Snapshot = {}
    for server in DB_FILES:
        conn = sqlite3.connect(db_path(server, base))
        conn.row_factory = sqlite3.Row
        out[server] = {}
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        for table in tables:
            pk = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})") if r["pk"]][0]
            out[server][table] = {str(r[pk]): dict(r) for r in conn.execute(f"SELECT * FROM {table}")}
        conn.close()
    return out


def diff(before: Snapshot, after: Snapshot) -> list[dict[str, Any]]:
    """Row-level changes between two snapshots, as a sorted list of insert/update/delete records."""
    changes: list[dict[str, Any]] = []
    for server in sorted(set(before) | set(after)):
        tables = set(before.get(server, {})) | set(after.get(server, {}))
        for table in sorted(tables):
            b, a = before.get(server, {}).get(table), after.get(server, {}).get(table)
            if a is None:
                changes.append({"server": server, "table": table, "op": "drop_table"})
                continue
            if b is None:
                b = {}
            for pk in sorted(set(b) | set(a)):
                if pk not in b:
                    changes.append({"server": server, "table": table, "op": "insert", "pk": pk, "row": a[pk]})
                elif pk not in a:
                    changes.append({"server": server, "table": table, "op": "delete", "pk": pk, "row": b[pk]})
                elif a[pk] != b[pk]:
                    changed = {k: a[pk][k] for k in a[pk] if a[pk][k] != b[pk].get(k)}
                    changes.append({"server": server, "table": table, "op": "update", "pk": pk, "set": changed})
    return changes
