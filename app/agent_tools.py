"""Read-only, chat-bound history tools. The model never supplies SQL or a chat ID."""
import asyncio
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import heapq
import logging
from pathlib import Path
import sqlite3
import time

import numpy as np

from app import database as db
from app.history_summary import recap
from app.history_time import HK, utc_bounds

logger = logging.getLogger(__name__)
TEXT = {"type": "string", "minLength": 1, "maxLength": 240}
WORDS = {"type": "array", "items": TEXT, "maxItems": 12}
DATES = {key: {"type": "string", "format": "date"} for key in ("start", "end")}
NUMBER = {"type": "integer"}


def _tool(name, description, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": list(required),
                       "additionalProperties": False},
    }}


TOOLS = [
    _tool("search_messages", "Find group messages. keywords alone = literal OR. query = semantic. "
          "Together fuse both. Sender, exclusions and inclusive Hong Kong dates always filter. "
          "Use sender=mioo_bot only for past bot replies.", {
              "query": TEXT, "keywords": WORDS, "exclude_keywords": WORDS, "sender": TEXT,
              "user_key": TEXT, **DATES, "limit": {"type": "integer", "minimum": 1, "maximum": 50},
          }),
    _tool("get_context", "Read one message, nearby conversation and parents. Supply exactly one "
          "Telegram message_id or internal db_id. Label any out-of-period context.", {
              "message_id": NUMBER, "db_id": NUMBER, "before": NUMBER, "after": NUMBER,
          }),
    _tool("get_summary", "Read the entire dated conversation or its full-period summary. Inclusive Hong Kong dates.",
          DATES, DATES),
]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


@dataclass(frozen=True)
class Scope:
    chat_id: int
    exclude_id: int | None
    exclude_telegram: int | None = None
    evening: bool = False
    summary_bytes: int = field(default=48 * 1024, compare=False)
    count_only: bool = field(default=False, compare=False)
    receipts: list | None = field(default=None, compare=False, repr=False)
    author_key: str | None = field(default=None, repr=False)


def validate(name, args):
    schema = SCHEMAS.get(name) if isinstance(name, str) else None
    if not schema or not isinstance(args, dict) or not set(schema["required"]) <= args.keys() <= schema["properties"].keys():
        raise ValueError("unknown tool or invalid fields")
    for k, value in args.items():
        kind = schema["properties"][k]["type"]
        if kind == "integer":
            if type(value) is not int or not -(2**63) <= value < 2**63:
                raise ValueError("invalid integer")
            if k in ("before", "after", "limit") and not int(k == "limit") <= value <= 50:
                raise ValueError("invalid result count")
        else:
            values = value if kind == "array" else [value]
            if not isinstance(values, list) or not 1 <= len(values) <= 12:
                raise ValueError("invalid list")
            if not all(isinstance(v, str) and v.strip() and len(v) <= 240 and "\0" not in v for v in values):
                raise ValueError("invalid text")
    if name == "get_context":
        if ("message_id" in args) == ("db_id" in args):
            raise ValueError("one ID required")
    elif name == "search_messages" and not args.keys() - {"limit", "exclude_keywords"}:
        raise ValueError("search criteria required")
    for key in DATES.keys() & args.keys():
        day = date.fromisoformat(args[key])
        if day.isoformat() != args[key] or not 2 <= day.year <= 9998:
            raise ValueError("invalid date")
    if args.get("start", "") > args.get("end", "9999"):
        raise ValueError("reversed dates")


def _scope(scope):
    return ("m.chat_id=? AND m.id IS NOT ? AND (? IS NULL OR m.telegram_message_id IS NOT ?)",
            [scope.chat_id, scope.exclude_id, scope.exclude_telegram, scope.exclude_telegram])


def _filters(scope, args):
    where, params = _scope(scope)
    sender = args.get("sender")
    where += " AND m.username " + ("=?" if sender == db.BOT_HISTORY_USERNAME else "!=?")
    params.append(db.BOT_HISTORY_USERNAME)
    if sender:
        where += " AND instr(lower(m.username),lower(?))>0"
        params.append(sender)
    if "user_key" in args:
        where += " AND m.telegram_user_key=?"
        params.append(args["user_key"])
    for term in args.get("exclude_keywords", []):
        where += " AND instr(lower(m.content),lower(?))=0"
        params.append(term)
    for key, op, idx in (("start", ">=", 0), ("end", "<", 1)):
        if key in args:
            where += f" AND m.timestamp {op} ?"
            params.append(utc_bounds(args[key], args[key], evening=scope.evening)[idx])
    return where, params


def _rows(conn, where, params, order, limit):
    return conn.execute(f"""SELECT m.id AS db_id, m.telegram_message_id AS message_id,
        m.username AS sender, m.content, m.timestamp, m.reply_to_db_message_id AS parent,
        m.reply_to_telegram_message_id AS parent_tg FROM messages m WHERE {where}
        ORDER BY {order} LIMIT ?""", (*params, limit)).fetchall()


DESC = "m.timestamp DESC,m.id DESC"


def _context(conn, scope, args):
    where, params = _scope(scope)

    def find(mid, tg):
        field = "m.id" if mid is not None else "m.telegram_message_id"
        rows = _rows(conn, where + f" AND {field}=?", [*params, mid if mid is not None else tg], DESC, 1)
        return rows[0] if rows else None

    root = find(args.get("db_id"), args.get("message_id"))
    if not root:
        return []
    result = {root["db_id"]: root}
    node = root
    for _ in range(10):
        if node["parent"] is None and node["parent_tg"] is None:
            break
        node = find(node["parent"], node["parent_tg"])
        if not node or node["db_id"] in result:
            break
        result[node["db_id"]] = node
    for key, op, order, default in (("before", "<", DESC, 5), ("after", ">", "m.timestamp,m.id", 10)):
        nearby = _rows(conn, where + f" AND (m.timestamp,m.id){op}(?,?)",
                       [*params, root["timestamp"], root["db_id"]], order, args.get(key, default))
        result.update((r["db_id"], r) for r in nearby)
    return list(result.values())


def _literal(conn, where, params, words, limit):
    if not words:
        return _rows(conn, where, params, DESC, limit)
    literal = " OR ".join("instr(lower(m.content),lower(?))>0" for _ in words)
    where += f" AND ({literal})"
    params = [*params, *words]
    if all(len(w) >= 3 for w in words) and conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='message_search_insert'"
    ).fetchone():
        match = " OR ".join('"' + w.replace('"', '""') + '"' for w in words)
        try:
            return _rows(conn, where + " AND m.id IN (SELECT rowid FROM message_search WHERE content MATCH ?)",
                         [*params, match], DESC, limit)
        except sqlite3.OperationalError as exc:
            if not db._fts5_unavailable(exc) and "no such table" not in str(exc):
                raise
    return _rows(conn, where, params, DESC, limit)


def _semantic(conn, where, params, embedding, limit, deadline):
    vec, meta = embedding
    cursor = conn.execute(f"""SELECT m.id,e.embedding FROM messages m JOIN message_embeddings e
        ON m.id=e.message_id AND m.chat_id=e.chat_id WHERE {where}
        AND e.signature=? AND e.dim=? AND length(e.embedding)=? AND typeof(e.embedding)='blob'""",
        (*params, meta.signature, meta.dim, meta.dim * 4))
    best = []
    while batch := cursor.fetchmany(1024):
        if time.monotonic() >= deadline:
            raise TimeoutError
        matrix = np.frombuffer(b"".join(r[1] for r in batch), dtype=np.float32).reshape(-1, meta.dim)
        scores = db._cosine_scores(vec, matrix)
        # December calibration on multilingual MiniLM: invented identifiers reached .675.
        for i in np.flatnonzero(np.isfinite(scores) & (scores >= 0.70)):
            item = (float(scores[i]), batch[i][0])
            if len(best) < limit:
                heapq.heappush(best, item)
            else:
                heapq.heappushpop(best, item)
    if not best:
        return []
    ids = [mid for _, mid in sorted(best, reverse=True)]
    rows = _rows(conn, where + " AND m.id IN (" + ",".join("?" for _ in ids) + ")",
                 [*params, *ids], DESC, limit)
    return sorted(rows, key=lambda row: ids.index(row["db_id"]))


def _read(scope, name, args, embedding, deadline):
    uri = Path(db._db_file_path()).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as conn:
        conn.row_factory = sqlite3.Row
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        conn.execute("BEGIN")
        if name == "get_context":
            rows = _context(conn, scope, args)
        else:
            where, params = _filters(scope, args)
            limit = args.get("limit", 20) + 1
            literal = _literal(conn, where, params, args.get("keywords"), limit) if (
                args.get("keywords") or not args.get("query")) else []
            semantic = _semantic(conn, where, params, embedding, limit, deadline) if embedding else []
            rows = db.merge_ranked(literal, semantic, key=lambda row: row["db_id"], limit=limit)
        result = []
        for row in rows:
            item = dict(row)
            stamp = datetime.fromisoformat(item.pop("timestamp")).replace(tzinfo=timezone.utc)
            item["time"] = stamp.astimezone(HK).isoformat()
            result.append(item)
        return result


async def execute(scope, name, args):
    validate(name, args)
    if scope.author_key is not None and name != "get_summary":
        raise ValueError("Self recaps only support author-scoped history")
    coverage = {key: args[key] for key in DATES if key in args}
    if scope.evening:
        coverage["hours_hk"] = "18:00–24:00"
    if name == "get_summary":
        return {**coverage, **await recap(scope, args["start"], args["end"])}
    embedding = None
    if query := args.get("query"):
        try:
            embedding = await db.embed_text_with_metadata(query)
        except Exception:
            logger.warning("Agent embedding unavailable, using literal search")
            if not args.get("keywords"):
                args = dict(args, keywords=[query])
    rows = await asyncio.to_thread(_read, scope, name, args, embedding, time.monotonic() + 3)
    limit = args.get("limit", 20 if name == "search_messages" else 50)
    return {**coverage, "messages": rows[:limit], "returned": min(len(rows), limit), "truncated": len(rows) > limit}
