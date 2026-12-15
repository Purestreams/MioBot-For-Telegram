import argparse
import asyncio
import aiosqlite
import contextlib
import datetime
import heapq
import json
import sqlite3
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import numpy as np

from app.history_time import utc_bounds
from app.rag_embeddings import (
    EmbeddingMetadata,
    embed_text_with_metadata,
    embed_texts_with_metadata,
    get_runtime_embedding_metadata,
    pack_embedding,
    unpack_embedding,
)
from app.runtime_config import get_runtime_bool, get_runtime_int, get_runtime_value

DB_FILE = get_runtime_value("DB_FILE")
logger = logging.getLogger(__name__)
BOT_HISTORY_USERNAME = "mioo_bot"
DB_SCHEMA_VERSION = 10
DB_SCHEMA_VERSION_KEY = "schema_version"
_EMBEDDING_VALUE_BYTES = np.dtype(np.float32).itemsize
_INVALID_EMBEDDING_SHAPE_SQL = "(e.dim IS NOT ? OR typeof(e.embedding) != 'blob' OR length(e.embedding) != ?)"
REPLY_BACKFILL_MARKER_KEY = "reply_backfill_done"
SQLITE_BUSY_TIMEOUT_MS = 5000

LLM_TOKEN_WINDOWS = (
    ("5m", 5 * 60),
    ("1h", 60 * 60),
    ("7d", 7 * 24 * 60 * 60),
    ("30d", 30 * 24 * 60 * 60),
)


def _db_file_path() -> str:
    # Prefer runtime env override while preserving compatibility with test monkeypatching.
    return get_runtime_value("DB_FILE") or DB_FILE


_ENSURED_DB_PARENT_DIRS: set[str] = set()


def _ensure_db_parent_dir(db_file: str) -> None:
    parent_dir = os.path.dirname(db_file)
    if not parent_dir:
        return
    # makedirs(exist_ok=True) on every DB call is pure syscall overhead; the
    # directory only needs to be ensured once per path per process.
    if parent_dir in _ENSURED_DB_PARENT_DIRS:
        return
    os.makedirs(parent_dir, exist_ok=True)
    _ENSURED_DB_PARENT_DIRS.add(parent_dir)


def _get_env_int(name: str, default: int) -> int:
    value = get_runtime_int(name, default)
    if value == default:
        raw = get_runtime_value(name)
        if raw and raw != str(default):
            logger.warning("Invalid %s=%r, using default=%d", name, raw, default)
    return value


def _rag_top_k() -> int:
    return _get_env_int("RAG_TOP_K", 12)


def _rag_enabled() -> bool:
    return get_runtime_bool("RAG_ENABLED", True)


def _message_review_back() -> int:
    return _get_env_int("MESSAGE_REVIEW_BACK", 80)


def _recent_context_max_chars() -> int:
    return _get_env_int("RECENT_CONTEXT_MAX_CHARS", 12000)


def _rag_context_max_chars() -> int:
    return _get_env_int("RAG_CONTEXT_MAX_CHARS", 6000)


def _rag_vector_candidate_limit() -> int:
    """Upper bound on embedding rows loaded per vector search (0 = unlimited)."""
    return _get_env_int("RAG_VECTOR_CANDIDATE_LIMIT", 0)


@dataclass(frozen=True)
class MessageRow:
    id: int
    chat_id: int
    username: str
    content: str
    timestamp: str
    reply_to_username: Optional[str] = None


@dataclass(frozen=True)
class StickerReplyCandidate:
    file_unique_id: str
    file_id: str
    emoji: Optional[str]
    set_name: Optional[str]
    description: str
    description_source: str
    tags: list[str]
    mood: Optional[str]
    safe_for_reply: bool = True
    is_animated: bool = False
    is_video: bool = False
    use_count: int = 0
    last_used_at: Optional[str] = None


@dataclass(frozen=True)
class UserMemoryRow:
    telegram_user_key: str
    latest_display_name: str
    memory_text: str
    last_refreshed_date: Optional[str] = None
    message_cursor: Optional[tuple[str, int]] = None


@dataclass(frozen=True)
class UserMemoryFactRow:
    id: int
    telegram_user_key: str
    fact_type: str
    fact_text: str
    confidence: float
    evidence_message_ids: list[int]
    first_observed_at: Optional[str] = None
    last_confirmed_at: Optional[str] = None


@dataclass(frozen=True)
class GlobalMemoryFactRow:
    id: int
    chat_id: int
    fact_type: str
    fact_text: str
    confidence: float
    evidence_message_ids: list[int]
    first_observed_at: Optional[str] = None
    last_confirmed_at: Optional[str] = None


@dataclass(frozen=True)
class GlobalMemoryChatOverviewRow:
    chat_id: int
    message_count: int
    global_fact_count: int
    latest_message_at: Optional[str]
    latest_message_username: Optional[str]
    latest_message_preview: Optional[str]


@dataclass(frozen=True)
class WebAdminLoginTokenRow:
    id: int
    token_hash: str
    admin_user_id: Optional[int]
    admin_username: str
    expires_at: str
    used_at: Optional[str]
    created_at: Optional[str]


@dataclass(frozen=True)
class WebAdminDashboardStats:
    message_count: int
    chat_count: int
    user_memory_count: int
    user_memory_fact_count: int
    pending_candidate_count: int
    global_memory_fact_count: int
    db_schema_version: int


@dataclass(frozen=True)
class WebAdminMessageRow:
    id: int
    chat_id: int
    username: str
    content: str
    timestamp: str
    telegram_user_key: Optional[str]
    telegram_message_id: Optional[int]
    reply_to_telegram_message_id: Optional[int]
    reply_to_db_message_id: Optional[int]
    reply_to_username: Optional[str]


@dataclass(frozen=True)
class UserMemoryOverviewRow:
    telegram_user_key: str
    latest_display_name: str
    memory_text: str
    last_refreshed_date: Optional[str]
    fact_count: int
    latest_message_at: Optional[str]


@dataclass(frozen=True)
class UserMemorySearchRow:
    telegram_user_key: str
    latest_display_name: str
    source: str
    text: str


@dataclass(frozen=True)
class UserMemoryCandidateRow:
    id: int
    telegram_user_key: str
    fact_type: str
    fact_text: str
    confidence: float
    evidence_message_ids: list[int]
    source_message_id: Optional[int]
    priority: str
    status: str
    created_at: Optional[str]
    updated_at: Optional[str]


def _format_message(row: MessageRow, *, max_chars: int = 800) -> str:
    content = (row.content or "").replace("\r\n", "\n").strip()
    if len(content) > max_chars:
        content = content[: max_chars - 1] + "…"
    if row.reply_to_username:
        content = f"[reply to {row.reply_to_username}] {content}"
    return f"[{row.timestamp}] {row.username}: {content}"


def _trim_context_lines(lines: list[str], *, max_chars: int, keep: str = "last") -> list[str]:
    if max_chars <= 0 or not lines:
        return lines

    selected: list[str] = []
    total = 0
    source = reversed(lines) if keep == "last" else iter(lines)

    for line in source:
        text = str(line)
        cost = len(text) + 1
        if selected and total + cost > max_chars:
            break
        if cost > max_chars:
            text = text[: max_chars - 1].rstrip() + "…"
            cost = len(text) + 1
        selected.append(text)
        total += cost

    if keep == "last":
        selected.reverse()
    return selected


_STICKER_SEARCH_STOPWORDS = {
    "and",
    "the",
    "this",
    "that",
    "with",
    "from",
    "input_type",
    "sticker",
    "reply",
    "message",
    "user",
    "true",
    "false",
    "none",
    "current_date_utc",
    "current_weekday_utc",
    "sender_display",
    "trigger_type",
    "direct_addressed",
}

_STICKER_QUERY_EXPANSIONS = (
    ("haha", ("laugh", "smile", "happy", "joy")),
    ("lol", ("laugh", "smile", "happy", "joy")),
    ("lmao", ("laugh", "smile", "happy", "joy")),
    ("thanks", ("thanks", "thank", "heart", "happy")),
    ("thank you", ("thanks", "thank", "heart", "happy")),
    ("cute", ("cute", "happy", "smile")),
    ("angry", ("angry", "mad", "annoyed")),
    ("sad", ("sad", "cry", "tears")),
    ("cry", ("cry", "sad", "tears")),
    ("ok", ("ok", "yes", "thumb", "nod")),
    ("哈哈", ("laugh", "smile", "happy", "joy")),
    ("笑死", ("laugh", "smile", "happy", "joy")),
    ("开心", ("happy", "smile", "joy")),
    ("可爱", ("cute", "happy", "smile")),
    ("谢谢", ("thanks", "thank", "heart", "happy")),
    ("感谢", ("thanks", "thank", "heart", "happy")),
    ("生气", ("angry", "mad", "annoyed")),
    ("难过", ("sad", "cry", "tears")),
    ("哭", ("cry", "sad", "tears")),
)


def _sticker_search_terms(query_text: str, *, max_terms: int = 16) -> list[str]:
    lowered = (query_text or "").lower()
    terms: list[str] = []

    for trigger, expanded_terms in _STICKER_QUERY_EXPANSIONS:
        if trigger in lowered:
            terms.extend(expanded_terms)

    for token in re.findall(r"[\w\u4e00-\u9fff]+", lowered):
        normalized = token.strip("_")
        if len(normalized) < 2 or normalized in _STICKER_SEARCH_STOPWORDS:
            continue
        terms.append(normalized[:64])

    unique_terms: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if term in seen:
            continue
        seen.add(term)
        unique_terms.append(term)
        if len(unique_terms) >= max_terms:
            break
    return unique_terms


def _sticker_reply_cooldown_minutes() -> int:
    return _get_env_int("STICKER_REPLY_COOLDOWN_MINUTES", 30)


def _decode_sticker_tags(value: Any) -> list[str]:
    try:
        decoded = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        decoded = value

    if isinstance(decoded, str):
        raw_tags = [part.strip() for part in decoded.replace(";", ",").split(",")]
    elif isinstance(decoded, list):
        raw_tags = [str(part).strip() for part in decoded]
    else:
        raw_tags = []

    tags: list[str] = []
    seen: set[str] = set()
    for raw_tag in raw_tags:
        tag = " ".join(raw_tag.lower().split())[:40]
        if not tag or tag in seen:
            continue
        seen.add(tag)
        tags.append(tag)
        if len(tags) >= 8:
            break
    return tags


def _encode_sticker_tags(tags: Optional[list[str]]) -> str:
    return json.dumps(_decode_sticker_tags(tags or []), ensure_ascii=False)


def _is_recent_sticker_use(last_used_at: Optional[str], *, cooldown_minutes: int) -> bool:
    if not last_used_at or cooldown_minutes <= 0:
        return False
    cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=cooldown_minutes)
    cutoff_text = cutoff.strftime("%Y-%m-%d %H:%M:%S")
    return str(last_used_at) >= cutoff_text


def _score_sticker_candidate(candidate: StickerReplyCandidate, terms: list[str]) -> int:
    description = (candidate.description or "").lower()
    emoji = (candidate.emoji or "").lower()
    set_name = (candidate.set_name or "").lower()
    tags = " ".join(candidate.tags or []).lower()
    mood = (candidate.mood or "").lower()
    score = 0
    for term in terms:
        if term in description:
            score += 4
        if tags and term in tags:
            score += 5
        if mood and term in mood:
            score += 3
        if emoji and term in emoji:
            score += 2
        if set_name and term in set_name:
            score += 1
    if not candidate.safe_for_reply:
        score -= 1000
    score -= min(max(candidate.use_count, 0), 20)
    if _is_recent_sticker_use(candidate.last_used_at, cooldown_minutes=_sticker_reply_cooldown_minutes()):
        score -= 100
    return score


def _sticker_candidate_from_row(row: tuple[Any, ...]) -> StickerReplyCandidate:
    return StickerReplyCandidate(
        file_unique_id=str(row[0]),
        file_id=str(row[1]),
        emoji=row[2] if isinstance(row[2], str) else None,
        set_name=row[3] if isinstance(row[3], str) else None,
        description=str(row[4] or ""),
        description_source=str(row[5] or ""),
        tags=_decode_sticker_tags(row[6]),
        mood=row[7] if isinstance(row[7], str) and row[7].strip() else None,
        safe_for_reply=bool(row[8]),
        is_animated=bool(row[9]),
        is_video=bool(row[10]),
        use_count=int(row[11] or 0),
        last_used_at=row[12] if isinstance(row[12], str) else None,
    )


async def _enable_foreign_keys(db: aiosqlite.Connection) -> None:
    try:
        await db.execute("PRAGMA foreign_keys = ON")
    except Exception:
        # Best effort; if it fails, DB still works but cascade deletes won't.
        pass


def _configure_sqlite_connection(db: sqlite3.Connection) -> None:
    db.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS}")
    db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA synchronous = NORMAL")
    db.execute("PRAGMA foreign_keys = ON")


async def _configure_async_sqlite_connection(db: aiosqlite.Connection) -> None:
    await db.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS}")
    await db.execute("PRAGMA journal_mode = WAL")
    await db.execute("PRAGMA synchronous = NORMAL")
    await _enable_foreign_keys(db)


def _connect(db_file: str):
    """Open a configured aiosqlite connection.

    Explicit factory instead of monkeypatching aiosqlite.connect globally:
    every runtime data-access path goes through here so PRAGMAs are applied
    exactly once per connection.
    """
    return _ConfiguredAioSqliteConnection(aiosqlite.connect(db_file))


class _ConfiguredAioSqliteConnection:
    def __init__(self, connection: aiosqlite.Connection):
        self._connection = connection

    async def __aenter__(self) -> aiosqlite.Connection:
        db = await self._connection.__aenter__()
        await _configure_async_sqlite_connection(db)
        return db

    async def __aexit__(self, exc_type, exc, tb):
        return await self._connection.__aexit__(exc_type, exc, tb)


def _get_message_columns(db: sqlite3.Connection) -> set[str]:
    cursor = db.execute("PRAGMA table_info(messages)")
    return {str(row[1]) for row in cursor.fetchall()}


def _table_exists(db: sqlite3.Connection, table_name: str) -> bool:
    row = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _get_table_columns(db: sqlite3.Connection, table_name: str) -> set[str]:
    cursor = db.execute(f"PRAGMA table_info({table_name})")
    return {str(row[1]) for row in cursor.fetchall()}


def _init_db_metadata_table(db: sqlite3.Connection) -> None:
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS db_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        '''
    )


def _get_db_schema_version(db: sqlite3.Connection) -> int:
    if not _table_exists(db, "db_metadata"):
        return 0
    row = db.execute(
        "SELECT value FROM db_metadata WHERE key = ?",
        (DB_SCHEMA_VERSION_KEY,),
    ).fetchone()
    if not row:
        return 0
    try:
        return int(row[0])
    except (TypeError, ValueError):
        return 0


def _set_db_schema_version(db: sqlite3.Connection, version: int) -> None:
    db.execute(
        '''
        INSERT INTO db_metadata (key, value, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = CURRENT_TIMESTAMP
        ''',
        (DB_SCHEMA_VERSION_KEY, str(version)),
    )


def get_db_schema_version() -> int:
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    with contextlib.closing(sqlite3.connect(db_file)) as db:
        _configure_sqlite_connection(db)
        return _get_db_schema_version(db)


def _migrate_messages_table(db: sqlite3.Connection) -> None:
    columns = _get_message_columns(db)

    if "telegram_message_id" not in columns:
        db.execute("ALTER TABLE messages ADD COLUMN telegram_message_id INTEGER")
    if "reply_to_telegram_message_id" not in columns:
        db.execute("ALTER TABLE messages ADD COLUMN reply_to_telegram_message_id INTEGER")
    if "reply_to_db_message_id" not in columns:
        db.execute("ALTER TABLE messages ADD COLUMN reply_to_db_message_id INTEGER")
    if "reply_to_username" not in columns:
        db.execute("ALTER TABLE messages ADD COLUMN reply_to_username TEXT")
    if "telegram_user_key" not in columns:
        db.execute("ALTER TABLE messages ADD COLUMN telegram_user_key TEXT")

    db.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat_tg ON messages (chat_id, telegram_message_id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_messages_reply_db ON messages (reply_to_db_message_id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_messages_user_date ON messages (telegram_user_key, timestamp)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat_id ON messages (chat_id, id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat_user ON messages (chat_id, telegram_user_key, id)")


_MESSAGE_SEARCH_TRIGGER_NAMES = ("message_search_insert", "message_search_delete", "message_search_update")


def _fts5_unavailable(exc: sqlite3.OperationalError) -> bool:
    return any(reason in str(exc) for reason in ("no such module: fts5", "no such tokenizer: trigram"))


def _probe_message_search(db: sqlite3.Connection) -> None:
    # IF NOT EXISTS on an existing virtual table does not load its module.
    db.execute(
        "EXPLAIN QUERY PLAN SELECT rowid FROM message_search WHERE message_search MATCH ?",
        ('"probe"',),
    ).fetchall()


def _init_history_daily(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS history_daily (
        chat_id INTEGER NOT NULL, day TEXT NOT NULL, sources TEXT NOT NULL,
        PRIMARY KEY(chat_id, day)
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS history_summary_cache (
        chat_id INTEGER NOT NULL, week_start TEXT NOT NULL, content_hash TEXT NOT NULL,
        model TEXT NOT NULL, prompt_version INTEGER NOT NULL, summary TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY(chat_id, week_start)
    ) WITHOUT ROWID""")
    for action, versions in (("INSERT", ("new",)), ("DELETE", ("old",)), ("UPDATE", ("old", "new"))):
        invalidate = " ".join(
            f"DELETE FROM history_daily WHERE chat_id={v}.chat_id AND day=date({v}.timestamp,'+8 hours');"
            for v in versions
        )
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS history_daily_{action.lower()} AFTER {action}
                       ON messages BEGIN {invalidate} END""")
        # Separate trigger names also install on v9 databases with daily triggers.
        clear_weeks = " ".join(
            f"DELETE FROM history_summary_cache WHERE chat_id={v}.chat_id AND "
            f"week_start=date({v}.timestamp,'+8 hours','weekday 0','-6 days');"
            for v in versions
        )
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS history_week_{action.lower()} AFTER {action}
                       ON messages BEGIN {clear_weeks} END""")


def _init_message_search(db: sqlite3.Connection) -> None:
    """Index existing messages once, then keep the index in sync via triggers."""
    already_indexed = _table_exists(db, "message_search")
    trigger_count = db.execute(
        "SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name IN (?, ?, ?)",
        _MESSAGE_SEARCH_TRIGGER_NAMES,
    ).fetchone()[0]
    try:
        db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS message_search USING fts5(
                content, username, reply_to_username,
                content='messages', content_rowid='id', tokenize='trigram'
            )
        """)
        _probe_message_search(db)
    except sqlite3.OperationalError as exc:
        if not _fts5_unavailable(exc):
            raise
        # A database may have been built on a host with FTS5. Leaving its
        # triggers enabled would make otherwise ordinary message writes fail.
        for trigger in _MESSAGE_SEARCH_TRIGGER_NAMES:
            db.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        logger.warning("SQLite has no FTS5 trigram index support; history search will scan within the chat")
        return
    delete = """
        INSERT INTO message_search(message_search, rowid, content, username, reply_to_username)
        VALUES ('delete', old.id, old.content, old.username, old.reply_to_username);
    """
    insert = """
        INSERT INTO message_search(rowid, content, username, reply_to_username)
        VALUES (new.id, new.content, new.username, new.reply_to_username);
    """
    for name, action, body in zip(
        _MESSAGE_SEARCH_TRIGGER_NAMES,
        ("INSERT", "DELETE", "UPDATE OF id, content, username, reply_to_username"),
        (insert, delete, delete + insert),
    ):
        db.execute(f"CREATE TRIGGER IF NOT EXISTS {name} AFTER {action} ON messages BEGIN {body} END")
    # Missing triggers mean the index may have missed writes in fallback mode.
    if not already_indexed or trigger_count != len(_MESSAGE_SEARCH_TRIGGER_NAMES):
        db.execute("INSERT INTO message_search(message_search) VALUES ('rebuild')")


def _init_group_memory_tables(db: sqlite3.Connection) -> None:
    first_install = not _table_exists(db, "group_memory_progress")
    db.execute("""
        CREATE TABLE IF NOT EXISTS group_memory_progress (
            chat_id INTEGER NOT NULL,
            telegram_user_key TEXT NOT NULL,
            last_message_id INTEGER NOT NULL,
            shared_last_message_id INTEGER NOT NULL DEFAULT 0,
            legacy_last_message_id INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (chat_id, telegram_user_key)
        )
    """)
    columns = {row[1] for row in db.execute("PRAGMA table_info(group_memory_progress)")}
    if "shared_last_message_id" not in columns:
        # Keep the old cursor and records intact. The independent v2 cursor
        # replays source messages to classify shared facts, never summaries.
        db.execute("ALTER TABLE group_memory_progress ADD COLUMN shared_last_message_id INTEGER NOT NULL DEFAULT 0")
    if "legacy_last_message_id" not in columns:
        db.execute("ALTER TABLE group_memory_progress ADD COLUMN legacy_last_message_id INTEGER NOT NULL DEFAULT 0")
        db.execute("UPDATE group_memory_progress SET legacy_last_message_id = last_message_id")
    create_records = """
        CREATE TABLE IF NOT EXISTS group_memory_records (
            id INTEGER PRIMARY KEY,
            chat_id INTEGER NOT NULL,
            telegram_user_key TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ('fact', 'event')),
            record_key TEXT NOT NULL,
            text TEXT NOT NULL,
            occurred_on TEXT NOT NULL,
            source_message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
            source_quote TEXT NOT NULL,
            superseded_by_message_id INTEGER,
            superseded_on TEXT,
            scope TEXT NOT NULL DEFAULT 'personal' CHECK (scope IN ('personal', 'group')),
            value TEXT NOT NULL DEFAULT '',
            legacy INTEGER NOT NULL DEFAULT 0 CHECK (legacy IN (0, 1)),
            UNIQUE (chat_id, telegram_user_key, scope, kind, record_key, source_message_id)
        )
    """
    columns = {row[1] for row in db.execute("PRAGMA table_info(group_memory_records)")}
    if columns and "scope" not in columns:
        db.execute(create_records.replace("group_memory_records", "group_memory_records_v8"))
        old_columns = ("id, chat_id, telegram_user_key, kind, record_key, text, occurred_on, "
                       "source_message_id, source_quote, superseded_by_message_id, superseded_on")
        db.execute(f"INSERT INTO group_memory_records_v8 ({old_columns}, legacy) SELECT {old_columns}, 1 FROM group_memory_records")
        db.execute("DROP TABLE group_memory_records")
        db.execute("ALTER TABLE group_memory_records_v8 RENAME TO group_memory_records")
    else:
        db.execute(create_records)
    db.execute("""CREATE INDEX IF NOT EXISTS idx_group_memory_lookup ON group_memory_records
                  (chat_id, kind, telegram_user_key, record_key, superseded_by_message_id)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_group_memory_source ON group_memory_records (source_message_id)")
    db.execute("""CREATE INDEX IF NOT EXISTS idx_group_memory_shared ON group_memory_records
                  (chat_id, scope, kind, record_key, superseded_by_message_id)""")
    db.execute("""CREATE TABLE IF NOT EXISTS group_memory_jobs (
        id INTEGER PRIMARY KEY,
        chat_id INTEGER NOT NULL,
        telegram_user_key TEXT NOT NULL,
        source_id INTEGER NOT NULL DEFAULT 0,
        generation INTEGER NOT NULL DEFAULT 1,
        priority INTEGER NOT NULL DEFAULT 0,
        available_at REAL NOT NULL DEFAULT 0,
        lease_token TEXT,
        lease_until REAL NOT NULL DEFAULT 0,
        attempts INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        UNIQUE (chat_id, telegram_user_key, source_id)
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_group_memory_jobs_due ON group_memory_jobs (available_at, lease_until, priority)")
    # A pre-memory installation may already contain an imported archive.
    # Index it locally, but do not silently replay years of private conversations
    # through the personal-fact model on first boot. Existing v7+ cursors survive.
    version = _get_db_schema_version(db)
    if first_install and version < 7:
        db.execute("""INSERT INTO group_memory_progress(
            chat_id, telegram_user_key, last_message_id, shared_last_message_id)
            SELECT chat_id, telegram_user_key, max(id), max(id) FROM messages
            WHERE telegram_user_key IS NOT NULL AND telegram_user_key != '' AND username != ?
            GROUP BY chat_id, telegram_user_key""", (BOT_HISTORY_USERNAME,))

    elif version < 9:
        # Earlier workers began at zero. Preserve their pending positive rows,
        # but never expand a missing/zero cursor to include the imported archive.
        db.execute("""INSERT INTO group_memory_progress(
            chat_id, telegram_user_key, last_message_id, shared_last_message_id)
            SELECT chat_id, telegram_user_key, max(id), max(id) FROM messages
            WHERE id < 0 AND telegram_user_key IS NOT NULL AND telegram_user_key != '' AND username != ?
            GROUP BY chat_id, telegram_user_key
            ON CONFLICT(chat_id,telegram_user_key) DO UPDATE SET
                last_message_id = CASE WHEN last_message_id=0 THEN excluded.last_message_id ELSE last_message_id END,
                shared_last_message_id = CASE WHEN shared_last_message_id=0 THEN excluded.shared_last_message_id
                                              ELSE shared_last_message_id END""", (BOT_HISTORY_USERNAME,))

    # Also discover legacy backlog after an upgrade or interrupted enqueue.
    # No owner is inferred for old rows that have no Telegram user key.
    db.execute("""INSERT OR IGNORE INTO group_memory_jobs(chat_id, telegram_user_key)
        SELECT DISTINCT m.chat_id, m.telegram_user_key FROM messages m
        LEFT JOIN group_memory_progress p ON p.chat_id = m.chat_id AND p.telegram_user_key = m.telegram_user_key
        WHERE m.telegram_user_key IS NOT NULL AND m.telegram_user_key != '' AND m.username != ?
          AND (p.last_message_id IS NULL OR MIN(p.last_message_id, p.shared_last_message_id) = 0
               OR m.id > MIN(p.last_message_id, p.shared_last_message_id))""",
        (BOT_HISTORY_USERNAME,),
    )


def _backfill_reply_metadata_from_content(db: sqlite3.Connection) -> None:
    """One-shot backfill for old rows that embedded reply target in content.

    The UPDATE is a full table scan; without a completion marker it re-ran on
    every startup forever. The marker makes it a no-op after the first success
    and stays compatible with rollbacks to older code (which simply re-runs it).
    """
    row = db.execute(
        "SELECT 1 FROM db_metadata WHERE key = ?",
        (REPLY_BACKFILL_MARKER_KEY,),
    ).fetchone()
    if row:
        return

    db.execute(
        '''
        UPDATE messages
        SET reply_to_username = TRIM(SUBSTR(content, 11, INSTR(SUBSTR(content, 11), ']') - 1))
        WHERE reply_to_username IS NULL
          AND content LIKE '[reply_to:%'
          AND INSTR(SUBSTR(content, 11), ']') > 0
        '''
    )
    db.execute(
        '''
        INSERT INTO db_metadata (key, value, updated_at)
        VALUES (?, '1', CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = CURRENT_TIMESTAMP
        ''',
        (REPLY_BACKFILL_MARKER_KEY,),
    )


def _get_message_embedding_columns(db: sqlite3.Connection) -> set[str]:
    cursor = db.execute("PRAGMA table_info(message_embeddings)")
    return {str(row[1]) for row in cursor.fetchall()}


def _migrate_message_embeddings_table(db: sqlite3.Connection) -> None:
    columns = _get_message_embedding_columns(db)
    if "backend" not in columns:
        db.execute("ALTER TABLE message_embeddings ADD COLUMN backend TEXT")
    if "signature" not in columns:
        db.execute("ALTER TABLE message_embeddings ADD COLUMN signature TEXT")
    db.execute("CREATE INDEX IF NOT EXISTS idx_embed_chat_signature ON message_embeddings (chat_id, signature)")


def _get_sticker_columns(db: sqlite3.Connection) -> set[str]:
    cursor = db.execute("PRAGMA table_info(sticker_descriptions)")
    return {str(row[1]) for row in cursor.fetchall()}


def _migrate_stickers_table(db: sqlite3.Connection) -> None:
    columns = _get_sticker_columns(db)
    if "sticker_tags" not in columns:
        db.execute("ALTER TABLE sticker_descriptions ADD COLUMN sticker_tags TEXT NOT NULL DEFAULT '[]'")
    if "mood" not in columns:
        db.execute("ALTER TABLE sticker_descriptions ADD COLUMN mood TEXT")
    if "safe_for_reply" not in columns:
        db.execute("ALTER TABLE sticker_descriptions ADD COLUMN safe_for_reply INTEGER NOT NULL DEFAULT 1")
    if "use_count" not in columns:
        db.execute("ALTER TABLE sticker_descriptions ADD COLUMN use_count INTEGER NOT NULL DEFAULT 0")
    if "last_used_at" not in columns:
        db.execute("ALTER TABLE sticker_descriptions ADD COLUMN last_used_at DATETIME")


def _init_stickers_table(db: sqlite3.Connection) -> None:
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS sticker_descriptions (
            file_unique_id TEXT PRIMARY KEY,
            file_id TEXT,
            emoji TEXT,
            set_name TEXT,
            description TEXT NOT NULL,
            description_source TEXT NOT NULL DEFAULT 'fallback',
            sticker_tags TEXT NOT NULL DEFAULT '[]',
            mood TEXT,
            safe_for_reply INTEGER NOT NULL DEFAULT 1,
            is_animated INTEGER NOT NULL DEFAULT 0,
            is_video INTEGER NOT NULL DEFAULT 0,
            use_count INTEGER NOT NULL DEFAULT 0,
            last_used_at DATETIME,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        '''
    )
    _migrate_stickers_table(db)
    db.execute("CREATE INDEX IF NOT EXISTS idx_sticker_set_name ON sticker_descriptions (set_name)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_sticker_file_id ON sticker_descriptions (file_id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_sticker_updated_at ON sticker_descriptions (updated_at)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_sticker_safe_reply ON sticker_descriptions (safe_for_reply, last_used_at, use_count)")


def _init_user_memories_table(db: sqlite3.Connection) -> None:
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS user_memories (
            telegram_user_key TEXT PRIMARY KEY,
            latest_display_name TEXT NOT NULL,
            memory_text TEXT NOT NULL DEFAULT '',
            last_refreshed_date TEXT,
            refresh_cursor_timestamp TEXT,
            refresh_cursor_id INTEGER,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        '''
    )
    columns = _get_table_columns(db, "user_memories")
    if "refresh_cursor_timestamp" not in columns:
        db.execute("ALTER TABLE user_memories ADD COLUMN refresh_cursor_timestamp TEXT")
    if "refresh_cursor_id" not in columns:
        db.execute("ALTER TABLE user_memories ADD COLUMN refresh_cursor_id INTEGER")


def _init_user_memory_facts_table(db: sqlite3.Connection) -> None:
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS user_memory_facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            telegram_user_key TEXT NOT NULL,
            fact_type TEXT NOT NULL,
            fact_text TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0.5,
            evidence_message_ids TEXT NOT NULL DEFAULT '[]',
            first_observed_at TEXT,
            last_confirmed_at TEXT,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(telegram_user_key, fact_type, fact_text)
        )
        '''
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_user_memory_facts_user ON user_memory_facts "
        "(telegram_user_key, is_active, fact_type, confidence)"
    )


def _init_global_memory_facts_table(db: sqlite3.Connection) -> None:
    legacy_backup_name: Optional[str] = None
    if _table_exists(db, "global_memory_facts"):
        columns = _get_table_columns(db, "global_memory_facts")
        if "chat_id" not in columns:
            base_backup_name = "global_memory_facts_unscoped_backup"
            legacy_backup_name = base_backup_name
            suffix = 1
            while _table_exists(db, legacy_backup_name):
                suffix += 1
                legacy_backup_name = f"{base_backup_name}_{suffix}"
            db.execute(f"ALTER TABLE global_memory_facts RENAME TO {legacy_backup_name}")

    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS global_memory_facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER NOT NULL,
            fact_type TEXT NOT NULL,
            fact_text TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0.5,
            evidence_message_ids TEXT NOT NULL DEFAULT '[]',
            first_observed_at TEXT,
            last_confirmed_at TEXT,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(chat_id, fact_type, fact_text)
        )
        '''
    )
    if legacy_backup_name:
        db.execute(
            f'''
            INSERT OR IGNORE INTO global_memory_facts (
                chat_id,
                fact_type,
                fact_text,
                confidence,
                evidence_message_ids,
                first_observed_at,
                last_confirmed_at,
                is_active,
                created_at,
                updated_at
            )
            SELECT
                0,
                fact_type,
                fact_text,
                confidence,
                evidence_message_ids,
                first_observed_at,
                last_confirmed_at,
                is_active,
                created_at,
                updated_at
            FROM {legacy_backup_name}
            '''
        )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_global_memory_facts_chat_active ON global_memory_facts "
        "(chat_id, is_active, fact_type, confidence)"
    )


def _init_user_memory_candidates_table(db: sqlite3.Connection) -> None:
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS user_memory_candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            telegram_user_key TEXT NOT NULL,
            fact_type TEXT NOT NULL,
            fact_text TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0.5,
            evidence_message_ids TEXT NOT NULL DEFAULT '[]',
            source_message_id INTEGER,
            priority TEXT NOT NULL DEFAULT 'slow',
            status TEXT NOT NULL DEFAULT 'pending',
            review_note TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            reviewed_at DATETIME
        )
        '''
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_user_memory_candidates_user_status ON user_memory_candidates "
        "(telegram_user_key, status, priority, id)"
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_user_memory_candidates_status ON user_memory_candidates "
        "(status, priority, id)"
    )


def _init_webadmin_login_tokens_table(db: sqlite3.Connection) -> None:
    db.execute(
        '''
        CREATE TABLE IF NOT EXISTS webadmin_login_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            token_hash TEXT NOT NULL UNIQUE,
            admin_user_id INTEGER,
            admin_username TEXT NOT NULL DEFAULT '',
            expires_at DATETIME NOT NULL,
            used_at DATETIME,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        '''
    )
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_webadmin_login_tokens_expiry "
        "ON webadmin_login_tokens (expires_at, used_at)"
    )


async def _embed_message_content(username: str, content: str) -> tuple[np.ndarray, EmbeddingMetadata]:
    return await embed_text_with_metadata(f"{username}: {content}")

def init_db():
    """Initializes the database and creates the messages table if it doesn't exist."""
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    # closing() fixes a connection handle leak: sqlite3's context manager only
    # commits, it never closes, which on Windows keeps the file locked.
    with contextlib.closing(sqlite3.connect(db_file)) as db:
        _configure_sqlite_connection(db)
        db.execute("BEGIN IMMEDIATE")
        _init_db_metadata_table(db)
        previous_schema_version = _get_db_schema_version(db)
        db.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                content TEXT NOT NULL,
                telegram_message_id INTEGER,
                reply_to_telegram_message_id INTEGER,
                reply_to_db_message_id INTEGER,
                reply_to_username TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        _migrate_messages_table(db)
        db.execute('CREATE INDEX IF NOT EXISTS idx_chat_timestamp ON messages (chat_id, timestamp)')

        db.execute('''
            CREATE TABLE IF NOT EXISTS message_embeddings (
                message_id INTEGER PRIMARY KEY,
                chat_id INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                dim INTEGER NOT NULL,
                model TEXT,
                backend TEXT,
                signature TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
            )
        ''')
        _migrate_message_embeddings_table(db)
        db.execute('CREATE INDEX IF NOT EXISTS idx_embed_chat ON message_embeddings (chat_id)')
        db.execute('CREATE INDEX IF NOT EXISTS idx_embed_chat_msg ON message_embeddings (chat_id, message_id)')
        _init_stickers_table(db)
        _init_user_memories_table(db)
        _init_user_memory_facts_table(db)
        _init_global_memory_facts_table(db)
        _init_user_memory_candidates_table(db)
        _init_webadmin_login_tokens_table(db)
        db.execute('''
            CREATE TABLE IF NOT EXISTS llm_token_usage (
                id INTEGER PRIMARY KEY,
                recorded_at INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL CHECK (total_tokens > 0)
            )
        ''')
        db.execute("CREATE INDEX IF NOT EXISTS idx_llm_token_usage_time ON llm_token_usage (recorded_at)")
        _init_history_daily(db)
        _init_message_search(db)
        _backfill_reply_metadata_from_content(db)
        _init_group_memory_tables(db)
        _set_db_schema_version(db, DB_SCHEMA_VERSION)

        db.commit()
        if previous_schema_version != DB_SCHEMA_VERSION:
            logger.info("Database schema version updated: %s -> %s", previous_schema_version, DB_SCHEMA_VERSION)
        logger.info("Database initialized: %s", db_file)


async def add_llm_token_usage(total_tokens: int, *, recorded_at: int) -> None:
    db_file = _db_file_path()
    async with _connect(db_file) as db:
        await db.execute(
            "INSERT INTO llm_token_usage (recorded_at, total_tokens) VALUES (?, ?)",
            (recorded_at, total_tokens),
        )
        await db.commit()


async def get_llm_token_usage(*, as_of: Optional[int] = None) -> dict[str, int]:
    """Return rolling totals plus all recorded usage, from one DB snapshot."""
    now = int(time.time()) if as_of is None else as_of
    aggregates = [
        "COALESCE(SUM(CASE WHEN recorded_at >= ? THEN total_tokens ELSE 0 END), 0)"
        for _ in LLM_TOKEN_WINDOWS
    ]
    aggregates.append("COALESCE(SUM(total_tokens), 0)")
    params = [now - seconds for _, seconds in LLM_TOKEN_WINDOWS] + [now]
    async with _connect(_db_file_path()) as db:
        async with db.execute(
            f"SELECT {', '.join(aggregates)} FROM llm_token_usage WHERE recorded_at <= ?",
            params,
        ) as cursor:
            totals = await cursor.fetchone()
    labels = [label for label, _ in LLM_TOKEN_WINDOWS] + ["all"]
    return dict(zip(labels, totals, strict=True))


async def add_message(
    chat_id: int,
    username: str,
    content: str,
    *,
    telegram_user_key: Optional[str] = None,
    telegram_message_id: Optional[int] = None,
    reply_to_telegram_message_id: Optional[int] = None,
    reply_to_username: Optional[str] = None,
) -> Optional[int]:
    """Adds a message to the history with optional reply-chain metadata."""
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        # Add the new message
        cursor = await db.execute(
            """
            INSERT INTO messages (
                chat_id,
                username,
                content,
                telegram_user_key,
                telegram_message_id,
                reply_to_telegram_message_id,
                reply_to_username
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (chat_id, username, content, telegram_user_key, telegram_message_id, reply_to_telegram_message_id, reply_to_username)
        )

        lastrowid = cursor.lastrowid
        if lastrowid is None:
            await db.commit()
            return None
        message_id = int(lastrowid)

        # Resolve parent DB row for reply chain when Telegram parent id is known.
        if reply_to_telegram_message_id is not None:
            parent_cursor = await db.execute(
                '''
                SELECT id
                FROM messages
                WHERE chat_id = ? AND telegram_message_id = ?
                ORDER BY id DESC
                LIMIT 1
                ''',
                (chat_id, reply_to_telegram_message_id),
            )
            parent_row = await parent_cursor.fetchone()
            if parent_row:
                await db.execute(
                    "UPDATE messages SET reply_to_db_message_id = ? WHERE id = ?",
                    (int(parent_row[0]), message_id),
                )

        if telegram_user_key and username != BOT_HISTORY_USERNAME:
            from app.long_memory import should_refresh_soon
            from app.memory_jobs import enqueue_message

            await enqueue_message(db, chat_id, telegram_user_key, message_id, urgent=should_refresh_soon(content))
        await db.commit()

    # Store local embedding best-effort after committing the message row. This
    # keeps slow model work from holding a SQLite write transaction open.
    try:
        vec, metadata = await _embed_message_content(username, content)
        blob, dim = pack_embedding(vec)
        async with _connect(db_file) as db:
            await db.execute(
                "INSERT OR REPLACE INTO message_embeddings (message_id, chat_id, embedding, dim, model, backend, signature) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (message_id, chat_id, blob, dim, metadata.model, metadata.backend, metadata.signature),
            )
            await db.commit()
    except Exception as e:
        logger.warning("Embedding failed for message %s: %s", message_id, e)

    return message_id


async def get_recent_messages(chat_id: int, *, limit: Optional[int] = None) -> list[MessageRow]:
    effective_limit = _message_review_back() if limit is None else limit
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            SELECT id, chat_id, username, content, timestamp, reply_to_username FROM messages
            WHERE chat_id = ?
            ORDER BY timestamp DESC, id DESC
            LIMIT ?
            ''',
            (chat_id, effective_limit),
        )
        rows = list(await cursor.fetchall())
        # reverse to chronological
        rows.reverse()
        return [MessageRow(*row) for row in rows]


async def get_oldest_messages(chat_id: int, *, limit: int) -> list[MessageRow]:
    """Return the oldest retained messages for an optional prompt-cache anchor."""
    if limit <= 0:
        return []
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            SELECT id, chat_id, username, content, timestamp, reply_to_username FROM messages
            WHERE chat_id = ?
            ORDER BY timestamp ASC, id ASC
            LIMIT ?
            ''',
            (chat_id, limit),
        )
        return [MessageRow(*row) for row in await cursor.fetchall()]


def _cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q = np.asarray(query_vec, dtype=np.float32)
    qn = np.linalg.norm(q) + 1e-8

    mn = np.linalg.norm(matrix, axis=1) + 1e-8
    return (matrix @ q) / (mn * qn)


def _cosine_top_k(query_vec: np.ndarray, matrix: np.ndarray, *, top_k: int) -> np.ndarray:
    sims = _cosine_scores(query_vec, matrix)
    if top_k <= 0:
        top_k = 1
    top_k = min(top_k, sims.shape[0])

    # argpartition for speed, then sort selected
    idx = np.argpartition(-sims, top_k - 1)[:top_k]
    idx = idx[np.argsort(-sims[idx])]
    return idx


async def vector_search_messages(
    chat_id: int,
    query: str,
    *,
    top_k: Optional[int] = None,
    time_range: tuple[str, str] | None = None,
) -> list[MessageRow]:
    if not query.strip():
        return []

    query_vec, query_metadata = await embed_text_with_metadata(query)

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    candidate_limit = _rag_vector_candidate_limit()
    sql = f'''
        SELECT m.id, e.embedding
        FROM message_embeddings e
        JOIN messages m ON m.id = e.message_id AND m.chat_id = e.chat_id
        WHERE e.chat_id = ? AND m.username != ?
          AND (e.signature = ? OR e.signature IS NULL OR e.signature = '')
          AND NOT {_INVALID_EMBEDDING_SHAPE_SQL}
    '''
    query_dim = int(query_metadata.dim)
    params: list[Any] = [chat_id, BOT_HISTORY_USERNAME, query_metadata.signature, query_dim, query_dim * _EMBEDDING_VALUE_BYTES]
    if time_range:
        sql += " AND m.timestamp >= ? AND m.timestamp < ?"
        params.extend(utc_bounds(*time_range))
    if candidate_limit > 0 and not time_range:
        # Optional work cap for installations that explicitly set one.
        sql += " ORDER BY e.message_id DESC LIMIT ?"
        params.append(candidate_limit)

    effective_top_k = max(1, _rag_top_k() if top_k is None else top_k)
    best: list[tuple[float, int]] = []
    async with _connect(db_file) as db:
        async with db.execute(sql, params) as cursor:
            while batch := await cursor.fetchmany(1024):
                ids, blobs = zip(*batch)
                scores = _cosine_scores(query_vec, np.vstack([unpack_embedding(blob, query_dim) for blob in blobs]))
                for score, message_id in zip(scores, ids):
                    if not np.isfinite(score):
                        continue
                    candidate = (float(score), message_id)
                    if len(best) < effective_top_k:
                        heapq.heappush(best, candidate)
                    else:
                        heapq.heappushpop(best, candidate)
        if not best:
            return []
        ranked_ids = [message_id for _, message_id in sorted(best, reverse=True)]
        placeholders = ",".join("?" for _ in ranked_ids)
        cursor = await db.execute(
            f"""SELECT id, chat_id, username, content, timestamp, reply_to_username FROM messages
                WHERE chat_id = ? AND id IN ({placeholders})""",
            (chat_id, *ranked_ids),
        )
        by_id = {row[0]: MessageRow(*row) for row in await cursor.fetchall()}
        return [by_id[message_id] for message_id in ranked_ids if message_id in by_id]


RAG_TERM_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "you", "your",
    "are", "was", "were", "been", "being", "about", "just", "what", "when", "where", "why",
}


def history_search_terms(query: str, *, max_terms: int = 24) -> list[str]:
    terms: dict[str, None] = {}
    for token in re.findall(r"[a-z0-9_]{2,}|[\u3400-\u9fff]{2,}", (query or "")[:1200].lower()):
        if token in RAG_TERM_STOPWORDS:
            continue
        if token.isascii() or len(token) == 2:
            terms[token] = None
        else:
            for offset in range(len(token) - 2):
                terms[token[offset:offset + 3]] = None
                terms[token[offset:offset + 2]] = None
            terms[token[-2:]] = None
    return list(terms)[:max_terms]


async def keyword_search_messages(
    chat_id: int,
    query: str,
    *,
    top_k: Optional[int] = None,
    time_range: tuple[str, str] | None = None,
) -> list[MessageRow]:
    terms = history_search_terms(query)
    if not terms:
        return []

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    limit = max(1, _rag_top_k() if top_k is None else top_k)
    fts_terms = [term for term in terms if len(term) >= 3]
    columns = "m.id, m.chat_id, m.username, m.content, m.timestamp, m.reply_to_username"
    time_sql = " AND m.timestamp >= ? AND m.timestamp < ?" if time_range else ""
    time_params = utc_bounds(*time_range) if time_range else ()

    async with _connect(db_file) as db:
        rows = []
        if fts_terms:
            match = " OR ".join(f'"{term}"' for term in fts_terms)
            try:
                async with db.execute(
                    f"""SELECT {columns} FROM message_search JOIN messages m ON m.id = message_search.rowid
                        WHERE message_search MATCH ? AND m.chat_id = ? AND m.username != ?
                          {time_sql}
                          AND EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'trigger' AND name = 'message_search_insert')
                        ORDER BY bm25(message_search, 1.0, 0.2, 0.2), m.id DESC LIMIT ?""",
                    (match, chat_id, BOT_HISTORY_USERNAME, *time_params, limit),
                ) as cursor:
                    rows = await cursor.fetchall()
            except sqlite3.OperationalError as exc:
                if "no such table: message_search" not in str(exc) and not _fts5_unavailable(exc):
                    raise
        if not rows or len(fts_terms) < len(terms):
            # Trigram MATCH cannot find two-character terms.
            score = " + ".join(
                "(CASE WHEN instr(lower(m.content), ?) > 0 THEN ? "
                "WHEN instr(lower(m.username || ' ' || coalesce(m.reply_to_username, '')), ?) > 0 THEN 1 ELSE 0 END)"
                for _ in terms
            )
            params = [value for term in terms for value in (term, len(term), term)]
            async with db.execute(
                f"""SELECT {columns} FROM messages m
                    WHERE m.chat_id = ? AND m.username != ? {time_sql} AND ({score}) > 0
                    ORDER BY ({score}) DESC, m.id DESC LIMIT ?""",
                (chat_id, BOT_HISTORY_USERNAME, *time_params, *params, *params, limit),
            ) as cursor:
                supplemental = [MessageRow(*row) for row in await cursor.fetchall()]
                return _merge_retrieved_messages([MessageRow(*row) for row in rows], supplemental, top_k=limit)
    return [MessageRow(*row) for row in rows[:limit]]


def _merge_retrieved_messages(*groups: list[MessageRow], top_k: int) -> list[MessageRow]:
    return merge_ranked(*groups, key=lambda row: row.id, limit=top_k)


def merge_ranked(*groups, key, limit):
    rows = {}
    scores = {}
    for group in groups:
        for rank, row in enumerate(group, start=1):
            mid = key(row)
            rows[mid] = row
            scores[mid] = scores.get(mid, 0.0) + 1.0 / (10 + rank)
    return [rows[mid] for mid in sorted(scores, key=lambda mid: (-scores[mid], -mid))[:limit]]


async def get_rag_context(
    chat_id: int,
    query: str,
    *,
    recent_n: Optional[int] = None,
    retrieved_k: Optional[int] = None,
) -> list[str]:
    """Return context lines where the last line is the newest message.

    We place retrieved history first, then recent chat, so the model's
    "last message is most recent" rule stays true.
    """
    recent_lines, retrieved_lines = await get_prompt_context_parts(
        chat_id,
        query,
        recent_n=recent_n,
        retrieved_k=retrieved_k,
    )

    lines: list[str] = []
    if retrieved_lines:
        lines.append("### RETRIEVED RELEVANT HISTORY")
        lines.extend(retrieved_lines)

    lines.append("### RECENT CHAT")
    lines.extend(recent_lines)
    return lines


async def get_prompt_context_parts(
    chat_id: int,
    query: str,
    *,
    recent_n: Optional[int] = None,
    retrieved_k: Optional[int] = None,
    cache_anchor_n: int = 0,
    time_range: tuple[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return context split into recent history and retrieved RAG lines.

    Returns:
        (recent_lines, retrieved_lines)
    """
    effective_recent_n = _message_review_back() if recent_n is None else recent_n
    effective_retrieved_k = _rag_top_k() if retrieved_k is None else retrieved_k
    effective_anchor_n = max(0, min(cache_anchor_n, max(effective_recent_n - 1, 0)))

    anchor = await get_oldest_messages(chat_id, limit=effective_anchor_n)
    recent = await get_recent_messages(chat_id, limit=max(1, effective_recent_n - len(anchor)))
    anchor_ids = {message.id for message in anchor}
    recent = [message for message in recent if message.id not in anchor_ids]

    retrieved: list[MessageRow] = []
    if _rag_enabled() and effective_retrieved_k > 0 and (query or "").strip():
        search_k = effective_retrieved_k * 2
        vector_retrieved: list[MessageRow] = []
        keyword_retrieved: list[MessageRow] = []
        try:
            vector_retrieved = await vector_search_messages(chat_id, query, top_k=search_k, **({"time_range": time_range} if time_range else {}))
        except Exception:
            logger.exception("Vector search failed")
        try:
            keyword_retrieved = await keyword_search_messages(chat_id, query, top_k=search_k, **({"time_range": time_range} if time_range else {}))
        except Exception:
            logger.exception("Keyword search failed")
        retrieved = _merge_retrieved_messages(vector_retrieved, keyword_retrieved, top_k=search_k)

    prompt_ids = anchor_ids | {m.id for m in recent}
    retrieved = [m for m in retrieved if m.id not in prompt_ids and m.username != BOT_HISTORY_USERNAME]
    # Apply the budget in rank order; chronological presentation must not
    # remove a strong match simply because its message is more recent.
    retrieved_by_id: dict[int, str] = {}
    remaining = _rag_context_max_chars()
    for match in retrieved[:effective_retrieved_k]:
        line = _format_message(match)
        if remaining > 0 and len(line) > remaining:
            if not retrieved_by_id:
                retrieved_by_id[match.id] = line[: max(0, remaining - 1)].rstrip() + "…"
            break
        retrieved_by_id[match.id] = line
        if remaining > 0:
            remaining = max(0, remaining - len(line) - 1)
            if remaining == 0:
                break

    anchor_lines = [_format_message(m) for m in anchor]
    recent_lines = [_format_message(m) for m in recent]
    retrieved_lines = [retrieved_by_id[row.id] for row in sorted(retrieved, key=lambda m: (m.timestamp, m.id))
                       if row.id in retrieved_by_id]
    recent_budget = _recent_context_max_chars()
    if anchor_lines:
        anchor_lines = _trim_context_lines(anchor_lines, max_chars=max(1, recent_budget // 3), keep="first")
        used_anchor_chars = sum(len(line) + 1 for line in anchor_lines)
        recent_lines = _trim_context_lines(recent_lines, max_chars=max(1, recent_budget - used_anchor_chars), keep="last")
        recent_lines = anchor_lines + recent_lines
    else:
        recent_lines = _trim_context_lines(recent_lines, max_chars=recent_budget, keep="last")
    return recent_lines, retrieved_lines

async def get_messages(chat_id: int) -> list[str]:
    """Retrieves the last messages for a given chat, formatted as strings."""
    # Back-compat: return recent chat only.
    recent = await get_recent_messages(chat_id, limit=_message_review_back())
    logger.info(recent[-1] if recent else "No messages found for this chat.")
    return [_format_message(m) for m in recent]


async def get_user_memory(telegram_user_key: str) -> Optional[UserMemoryRow]:
    if not telegram_user_key:
        return None

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            SELECT telegram_user_key, latest_display_name, memory_text, last_refreshed_date,
                   refresh_cursor_timestamp, refresh_cursor_id
            FROM user_memories
            WHERE telegram_user_key = ?
            ''',
            (telegram_user_key,),
        )
        row = await cursor.fetchone()

    if not row:
        return None
    cursor_timestamp, cursor_id = row[4:6]
    message_cursor = (cursor_timestamp, cursor_id) if cursor_timestamp is not None and cursor_id is not None else None
    return UserMemoryRow(*row[:4], message_cursor=message_cursor)


async def upsert_user_memory(
    telegram_user_key: str,
    *,
    latest_display_name: str,
    memory_text: str,
    last_refreshed_date: Optional[str],
    message_cursor: Optional[tuple[str, int]] = None,
) -> None:
    if not telegram_user_key:
        return

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        await db.execute(
            '''
            INSERT INTO user_memories (
                telegram_user_key,
                latest_display_name,
                memory_text,
                last_refreshed_date,
                refresh_cursor_timestamp,
                refresh_cursor_id,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(telegram_user_key) DO UPDATE SET
                latest_display_name = excluded.latest_display_name,
                memory_text = excluded.memory_text,
                last_refreshed_date = excluded.last_refreshed_date,
                refresh_cursor_timestamp = excluded.refresh_cursor_timestamp,
                refresh_cursor_id = excluded.refresh_cursor_id,
                updated_at = CURRENT_TIMESTAMP
            ''',
            (telegram_user_key, latest_display_name, memory_text, last_refreshed_date, *(message_cursor or (None, None))),
        )
        await db.commit()


def _decode_evidence_ids(raw_value: Any) -> list[int]:
    if not raw_value:
        return []
    if isinstance(raw_value, list):
        source = raw_value
    else:
        try:
            source = json.loads(str(raw_value))
        except json.JSONDecodeError:
            return []
    evidence_ids: list[int] = []
    for item in source if isinstance(source, list) else []:
        try:
            value = int(item)
        except (TypeError, ValueError):
            continue
        if value not in evidence_ids:
            evidence_ids.append(value)
    return evidence_ids


def _encode_evidence_ids(values: list[int]) -> str:
    unique: list[int] = []
    for value in values:
        if value not in unique:
            unique.append(value)
    return json.dumps(unique, ensure_ascii=False)


def _clamp_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        confidence = 0.5
    return min(1.0, max(0.0, confidence))


def _user_fact_from_row(row: tuple[Any, ...]) -> UserMemoryFactRow:
    return UserMemoryFactRow(
        id=int(row[0]),
        telegram_user_key=str(row[1]),
        fact_type=str(row[2]),
        fact_text=str(row[3]),
        confidence=float(row[4]),
        evidence_message_ids=_decode_evidence_ids(row[5]),
        first_observed_at=row[6],
        last_confirmed_at=row[7],
    )


def _global_fact_from_row(row: tuple[Any, ...]) -> GlobalMemoryFactRow:
    return GlobalMemoryFactRow(
        id=int(row[0]),
        chat_id=int(row[1]),
        fact_type=str(row[2]),
        fact_text=str(row[3]),
        confidence=float(row[4]),
        evidence_message_ids=_decode_evidence_ids(row[5]),
        first_observed_at=row[6],
        last_confirmed_at=row[7],
    )


async def _get_memory_facts(
    *,
    table: str,
    key_column: str,
    key_value: Any,
    row_factory: Callable[[tuple[Any, ...]], Any],
    limit: int,
    min_confidence: float,
) -> list[Any]:
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            f'''
            SELECT id, {key_column}, fact_type, fact_text, confidence,
                   evidence_message_ids, first_observed_at, last_confirmed_at
            FROM {table}
            WHERE {key_column} = ? AND is_active = 1 AND confidence >= ?
            ORDER BY confidence DESC, updated_at DESC, id DESC
            LIMIT ?
            ''',
            (key_value, min_confidence, limit),
        )
        rows = await cursor.fetchall()

    return [row_factory(row) for row in rows]


async def _get_memory_fact_by_id(
    *,
    table: str,
    key_column: str,
    row_factory: Callable[[tuple[Any, ...]], Any],
    fact_id: int,
) -> Any:
    if fact_id <= 0:
        return None

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            f'''
            SELECT id, {key_column}, fact_type, fact_text, confidence,
                   evidence_message_ids, first_observed_at, last_confirmed_at
            FROM {table}
            WHERE id = ? AND is_active = 1
            ''',
            (fact_id,),
        )
        row = await cursor.fetchone()

    return row_factory(row) if row else None


async def _upsert_memory_facts(
    *,
    table: str,
    key_column: str,
    key_value: Any,
    facts: list[Mapping[str, Any]],
) -> None:
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        for fact in facts:
            fact_type = str(fact.get("fact_type") or fact.get("type") or "note").strip().lower() or "note"
            fact_text = str(fact.get("fact_text") or fact.get("text") or "").strip()
            if not fact_text:
                continue

            confidence = _clamp_confidence(fact.get("confidence", 0.5))
            new_evidence_ids = _decode_evidence_ids(fact.get("evidence_message_ids") or fact.get("evidence_ids"))
            observed_at = fact.get("first_observed_at") or fact.get("observed_at")
            confirmed_at = fact.get("last_confirmed_at") or fact.get("observed_at")

            cursor = await db.execute(
                f'''
                SELECT evidence_message_ids, confidence, first_observed_at
                FROM {table}
                WHERE {key_column} = ? AND fact_type = ? AND fact_text = ?
                ''',
                (key_value, fact_type, fact_text),
            )
            existing = await cursor.fetchone()

            if existing:
                merged_evidence_ids = _decode_evidence_ids(existing[0]) + new_evidence_ids
                merged_confidence = max(float(existing[1] or 0.0), confidence)
                first_observed_at = existing[2] or observed_at
                await db.execute(
                    f'''
                    UPDATE {table}
                    SET confidence = ?,
                        evidence_message_ids = ?,
                        first_observed_at = ?,
                        last_confirmed_at = COALESCE(?, CURRENT_TIMESTAMP),
                        is_active = 1,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE {key_column} = ? AND fact_type = ? AND fact_text = ?
                    ''',
                    (
                        merged_confidence,
                        _encode_evidence_ids(merged_evidence_ids),
                        first_observed_at,
                        confirmed_at,
                        key_value,
                        fact_type,
                        fact_text,
                    ),
                )
                continue

            await db.execute(
                f'''
                INSERT INTO {table} (
                    {key_column},
                    fact_type,
                    fact_text,
                    confidence,
                    evidence_message_ids,
                    first_observed_at,
                    last_confirmed_at
                ) VALUES (?, ?, ?, ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))
                ''',
                (
                    key_value,
                    fact_type,
                    fact_text,
                    confidence,
                    _encode_evidence_ids(new_evidence_ids),
                    observed_at,
                    confirmed_at,
                ),
            )
        await db.commit()


def _build_fact_update_assignments(
    *,
    fact_text: Optional[str],
    fact_type: Optional[str],
    confidence: Optional[float],
) -> Optional[tuple[list[str], list[Any]]]:
    assignments: list[str] = []
    params: list[Any] = []
    if fact_text is not None:
        cleaned_text = fact_text.strip()
        if not cleaned_text:
            return None
        assignments.append("fact_text = ?")
        params.append(cleaned_text)
    if fact_type is not None:
        cleaned_type = fact_type.strip().lower() or "note"
        assignments.append("fact_type = ?")
        params.append(cleaned_type)
    if confidence is not None:
        assignments.append("confidence = ?")
        params.append(_clamp_confidence(confidence))
    if not assignments:
        return None
    return assignments, params


async def _update_memory_fact(
    *,
    table: str,
    key_column: Optional[str],
    key_value: Any,
    fact_id: int,
    fact_text: Optional[str],
    fact_type: Optional[str],
    confidence: Optional[float],
) -> bool:
    if fact_id <= 0:
        return False

    built = _build_fact_update_assignments(
        fact_text=fact_text,
        fact_type=fact_type,
        confidence=confidence,
    )
    if built is None:
        return False
    assignments, params = built

    assignments.append("updated_at = CURRENT_TIMESTAMP")
    where = f"id = ? AND is_active = 1"
    params.append(fact_id)
    if key_column is not None:
        where += f" AND {key_column} = ?"
        params.append(key_value)

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    async with _connect(db_file) as db:
        cursor = await db.execute(
            f"UPDATE {table} SET {', '.join(assignments)} WHERE {where}",
            tuple(params),
        )
        await db.commit()
        return cursor.rowcount > 0


async def _archive_memory_fact(
    *,
    table: str,
    key_column: Optional[str],
    key_value: Any,
    fact_id: int,
) -> bool:
    if fact_id <= 0:
        return False

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    if key_column is not None:
        sql = f"UPDATE {table} SET is_active = 0, updated_at = CURRENT_TIMESTAMP WHERE id = ? AND {key_column} = ? AND is_active = 1"
        params: tuple[Any, ...] = (fact_id, key_value)
    else:
        sql = f"UPDATE {table} SET is_active = 0, updated_at = CURRENT_TIMESTAMP WHERE id = ? AND is_active = 1"
        params = (fact_id,)
    async with _connect(db_file) as db:
        cursor = await db.execute(sql, params)
        await db.commit()
        return cursor.rowcount > 0


async def get_user_memory_facts(
    telegram_user_key: str,
    *,
    limit: int = 8,
    min_confidence: float = 0.0,
) -> list[UserMemoryFactRow]:
    if not telegram_user_key:
        return []

    return await _get_memory_facts(
        table="user_memory_facts",
        key_column="telegram_user_key",
        key_value=telegram_user_key,
        row_factory=_user_fact_from_row,
        limit=limit,
        min_confidence=min_confidence,
    )


async def get_global_memory_facts(
    chat_id: int,
    *,
    limit: int = 8,
    min_confidence: float = 0.0,
) -> list[GlobalMemoryFactRow]:
    return await _get_memory_facts(
        table="global_memory_facts",
        key_column="chat_id",
        key_value=chat_id,
        row_factory=_global_fact_from_row,
        limit=limit,
        min_confidence=min_confidence,
    )


async def upsert_global_memory_facts(chat_id: int, facts: list[Mapping[str, Any]]) -> None:
    if not facts:
        return
    await _upsert_memory_facts(
        table="global_memory_facts",
        key_column="chat_id",
        key_value=chat_id,
        facts=facts,
    )


async def archive_global_memory_fact(chat_id: int, fact_id: int) -> bool:
    return await _archive_memory_fact(
        table="global_memory_facts",
        key_column="chat_id",
        key_value=chat_id,
        fact_id=fact_id,
    )


async def list_global_memory_chat_overviews(*, limit: int = 40) -> list[GlobalMemoryChatOverviewRow]:
    if limit <= 0:
        return []
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            WITH message_summary AS (
                SELECT chat_id,
                       COUNT(*) AS message_count,
                       MAX(timestamp) AS latest_message_at
                FROM messages
                GROUP BY chat_id
            ), fact_summary AS (
                SELECT chat_id, COUNT(*) AS global_fact_count
                FROM global_memory_facts
                WHERE is_active = 1
                GROUP BY chat_id
            ), chat_ids AS (
                SELECT chat_id FROM message_summary
                UNION
                SELECT chat_id FROM fact_summary
            ), overview AS (
                SELECT chats.chat_id,
                       COALESCE(m.message_count, 0) AS message_count,
                       COALESCE(f.global_fact_count, 0) AS global_fact_count,
                       m.latest_message_at
                FROM chat_ids chats
                LEFT JOIN message_summary m ON m.chat_id = chats.chat_id
                LEFT JOIN fact_summary f ON f.chat_id = chats.chat_id
                ORDER BY COALESCE(m.latest_message_at, '') DESC,
                         global_fact_count DESC, message_count DESC, chats.chat_id DESC
                LIMIT ?
            )
            SELECT overview.chat_id, overview.message_count, overview.global_fact_count,
                   overview.latest_message_at, latest.username, latest.content
            FROM overview
            LEFT JOIN messages latest ON latest.id = (
                SELECT id
                FROM messages
                WHERE chat_id = overview.chat_id
                ORDER BY timestamp DESC, id DESC
                LIMIT 1
            )
            ORDER BY COALESCE(overview.latest_message_at, '') DESC,
                     overview.global_fact_count DESC, overview.message_count DESC,
                     overview.chat_id DESC
            ''',
            (limit,),
        )
        rows = await cursor.fetchall()

    return [
        GlobalMemoryChatOverviewRow(
            chat_id=int(row[0]),
            message_count=int(row[1]),
            global_fact_count=int(row[2]),
            latest_message_at=row[3],
            latest_message_username=row[4],
            latest_message_preview=row[5],
        )
        for row in rows
    ]


def _webadmin_token_from_row(row) -> WebAdminLoginTokenRow:
    return WebAdminLoginTokenRow(
        id=int(row[0]),
        token_hash=str(row[1]),
        admin_user_id=int(row[2]) if row[2] is not None else None,
        admin_username=str(row[3] or ""),
        expires_at=str(row[4]),
        used_at=row[5],
        created_at=row[6],
    )


def _utc_timestamp_after(seconds: int) -> str:
    expiry = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=max(1, seconds))
    return expiry.strftime("%Y-%m-%d %H:%M:%S")


async def create_webadmin_login_token(
    token_hash: str,
    *,
    admin_user_id: Optional[int] = None,
    admin_username: str = "",
    ttl_seconds: int = 600,
) -> WebAdminLoginTokenRow:
    cleaned_hash = (token_hash or "").strip()
    if not cleaned_hash:
        raise ValueError("token_hash is required")

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    expires_at = _utc_timestamp_after(ttl_seconds)

    async with _connect(db_file) as db:
        await db.execute("DELETE FROM webadmin_login_tokens WHERE expires_at <= datetime('now', '-1 day')")
        cursor = await db.execute(
            '''
            INSERT INTO webadmin_login_tokens (
                token_hash,
                admin_user_id,
                admin_username,
                expires_at
            ) VALUES (?, ?, ?, ?)
            ''',
            (cleaned_hash, admin_user_id, admin_username or "", expires_at),
        )
        token_id = int(cursor.lastrowid) if cursor.lastrowid is not None else 0
        await db.commit()

    return WebAdminLoginTokenRow(
        id=token_id,
        token_hash=cleaned_hash,
        admin_user_id=admin_user_id,
        admin_username=admin_username or "",
        expires_at=expires_at,
        used_at=None,
        created_at=None,
    )


async def consume_webadmin_login_token(token_hash: str) -> Optional[WebAdminLoginTokenRow]:
    cleaned_hash = (token_hash or "").strip()
    if not cleaned_hash:
        return None

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        await db.execute("BEGIN IMMEDIATE")
        cursor = await db.execute(
            '''
            SELECT id, token_hash, admin_user_id, admin_username, expires_at, used_at, created_at
            FROM webadmin_login_tokens
            WHERE token_hash = ?
              AND used_at IS NULL
              AND expires_at > CURRENT_TIMESTAMP
            LIMIT 1
            ''',
            (cleaned_hash,),
        )
        row = await cursor.fetchone()
        if not row:
            await db.commit()
            return None

        await db.execute(
            "UPDATE webadmin_login_tokens SET used_at = CURRENT_TIMESTAMP WHERE id = ? AND used_at IS NULL",
            (int(row[0]),),
        )
        await db.commit()

    return _webadmin_token_from_row(row)


async def get_webadmin_dashboard_stats() -> WebAdminDashboardStats:
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            SELECT
                (SELECT COUNT(*) FROM messages),
                (SELECT COUNT(DISTINCT chat_id) FROM messages),
                (SELECT COUNT(*) FROM user_memories),
                (SELECT COUNT(*) FROM user_memory_facts WHERE is_active = 1),
                (SELECT COUNT(*) FROM user_memory_candidates WHERE status = 'pending'),
                (SELECT COUNT(*) FROM global_memory_facts WHERE is_active = 1),
                COALESCE((SELECT value FROM db_metadata WHERE key = ?), '0')
            ''',
            (DB_SCHEMA_VERSION_KEY,),
        )
        row = await cursor.fetchone()

    if not row:
        return WebAdminDashboardStats(0, 0, 0, 0, 0, 0, 0)
    try:
        schema_version = int(row[6] or 0)
    except (TypeError, ValueError):
        schema_version = 0
    return WebAdminDashboardStats(
        message_count=int(row[0] or 0),
        chat_count=int(row[1] or 0),
        user_memory_count=int(row[2] or 0),
        user_memory_fact_count=int(row[3] or 0),
        pending_candidate_count=int(row[4] or 0),
        global_memory_fact_count=int(row[5] or 0),
        db_schema_version=schema_version,
    )


async def list_webadmin_chat_messages(
    chat_id: int,
    *,
    limit: int = 100,
    before_id: Optional[int] = None,
    search: Optional[str] = None,
) -> list[WebAdminMessageRow]:
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    params: list[Any] = [chat_id]
    query = '''
        SELECT id, chat_id, username, content, timestamp, telegram_user_key,
               telegram_message_id, reply_to_telegram_message_id, reply_to_db_message_id, reply_to_username
        FROM messages
        WHERE chat_id = ?
    '''
    if before_id is not None:
        query += " AND id < ?"
        params.append(before_id)
    needle = (search or "").strip().lower()
    if needle:
        query += " AND (LOWER(username) LIKE ? OR LOWER(content) LIKE ? OR LOWER(COALESCE(telegram_user_key, '')) LIKE ?)"
        like_value = f"%{needle}%"
        params.extend([like_value, like_value, like_value])
    query += " ORDER BY id DESC LIMIT ?"
    params.append(max(1, min(int(limit or 100), 500)))

    async with _connect(db_file) as db:
        cursor = await db.execute(query, tuple(params))
        rows = await cursor.fetchall()

    return [
        WebAdminMessageRow(
            id=int(row[0]),
            chat_id=int(row[1]),
            username=str(row[2] or ""),
            content=str(row[3] or ""),
            timestamp=str(row[4] or ""),
            telegram_user_key=str(row[5]) if row[5] is not None else None,
            telegram_message_id=int(row[6]) if row[6] is not None else None,
            reply_to_telegram_message_id=int(row[7]) if row[7] is not None else None,
            reply_to_db_message_id=int(row[8]) if row[8] is not None else None,
            reply_to_username=str(row[9]) if row[9] is not None else None,
        )
        for row in rows
    ]


async def update_global_memory_fact(
    chat_id: int,
    fact_id: int,
    *,
    fact_text: Optional[str] = None,
    fact_type: Optional[str] = None,
    confidence: Optional[float] = None,
) -> bool:
    return await _update_memory_fact(
        table="global_memory_facts",
        key_column="chat_id",
        key_value=chat_id,
        fact_id=fact_id,
        fact_text=fact_text,
        fact_type=fact_type,
        confidence=confidence,
    )


async def get_user_memory_fact_by_id(fact_id: int) -> Optional[UserMemoryFactRow]:
    fact = await _get_memory_fact_by_id(
        table="user_memory_facts",
        key_column="telegram_user_key",
        row_factory=_user_fact_from_row,
        fact_id=fact_id,
    )
    return fact if isinstance(fact, UserMemoryFactRow) else None


async def update_user_memory_fact(
    fact_id: int,
    *,
    fact_text: Optional[str] = None,
    fact_type: Optional[str] = None,
    confidence: Optional[float] = None,
) -> bool:
    return await _update_memory_fact(
        table="user_memory_facts",
        key_column=None,
        key_value=None,
        fact_id=fact_id,
        fact_text=fact_text,
        fact_type=fact_type,
        confidence=confidence,
    )


async def archive_user_memory_fact(fact_id: int) -> bool:
    return await _archive_memory_fact(
        table="user_memory_facts",
        key_column=None,
        key_value=None,
        fact_id=fact_id,
    )


async def archive_user_memory_facts(telegram_user_key: str, fact_ids: list[int]) -> int:
    valid_ids = [int(fact_id) for fact_id in fact_ids if int(fact_id) > 0]
    if not telegram_user_key or not valid_ids:
        return 0

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    placeholders = ",".join("?" for _ in valid_ids)
    async with _connect(db_file) as db:
        cursor = await db.execute(
            f'''
            UPDATE user_memory_facts
            SET is_active = 0, updated_at = CURRENT_TIMESTAMP
            WHERE telegram_user_key = ? AND id IN ({placeholders}) AND is_active = 1
            ''',
            (telegram_user_key, *valid_ids),
        )
        await db.commit()
        return cursor.rowcount


async def upsert_user_memory_candidate(
    telegram_user_key: str,
    *,
    fact_type: str,
    fact_text: str,
    confidence: float = 0.5,
    evidence_message_ids: Optional[list[int]] = None,
    source_message_id: Optional[int] = None,
    priority: str = "slow",
    status: str = "pending",
) -> Optional[int]:
    if not telegram_user_key or not fact_text.strip():
        return None

    cleaned_type = fact_type.strip().lower() or "note"
    cleaned_text = fact_text.strip()
    cleaned_priority = priority.strip().lower() if priority else "slow"
    if cleaned_priority not in {"fast", "slow"}:
        cleaned_priority = "slow"
    cleaned_status = status.strip().lower() if status else "pending"

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            SELECT id, confidence, evidence_message_ids, priority
            FROM user_memory_candidates
            WHERE telegram_user_key = ?
              AND fact_type = ?
              AND fact_text = ?
              AND status = 'pending'
            ORDER BY id DESC
            LIMIT 1
            ''',
            (telegram_user_key, cleaned_type, cleaned_text),
        )
        existing = await cursor.fetchone()
        evidence_ids = _decode_evidence_ids(evidence_message_ids or [])
        if source_message_id is not None and source_message_id not in evidence_ids:
            evidence_ids.append(source_message_id)

        if existing:
            candidate_id = int(existing[0])
            merged_evidence_ids = _decode_evidence_ids(existing[2]) + evidence_ids
            merged_priority = "fast" if cleaned_priority == "fast" or str(existing[3]) == "fast" else "slow"
            await db.execute(
                '''
                UPDATE user_memory_candidates
                SET confidence = ?,
                    evidence_message_ids = ?,
                    source_message_id = COALESCE(?, source_message_id),
                    priority = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                ''',
                (
                    max(float(existing[1] or 0.0), _clamp_confidence(confidence)),
                    _encode_evidence_ids(merged_evidence_ids),
                    source_message_id,
                    merged_priority,
                    candidate_id,
                ),
            )
            await db.commit()
            return candidate_id

        cursor = await db.execute(
            '''
            INSERT INTO user_memory_candidates (
                telegram_user_key,
                fact_type,
                fact_text,
                confidence,
                evidence_message_ids,
                source_message_id,
                priority,
                status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                telegram_user_key,
                cleaned_type,
                cleaned_text,
                _clamp_confidence(confidence),
                _encode_evidence_ids(evidence_ids),
                source_message_id,
                cleaned_priority,
                cleaned_status,
            ),
        )
        await db.commit()
        return int(cursor.lastrowid) if cursor.lastrowid is not None else None


def _candidate_from_row(row) -> UserMemoryCandidateRow:
    return UserMemoryCandidateRow(
        id=int(row[0]),
        telegram_user_key=str(row[1]),
        fact_type=str(row[2]),
        fact_text=str(row[3]),
        confidence=float(row[4]),
        evidence_message_ids=_decode_evidence_ids(row[5]),
        source_message_id=int(row[6]) if row[6] is not None else None,
        priority=str(row[7]),
        status=str(row[8]),
        created_at=row[9],
        updated_at=row[10],
    )


async def get_user_memory_candidate(candidate_id: int) -> Optional[UserMemoryCandidateRow]:
    if candidate_id <= 0:
        return None

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            SELECT id, telegram_user_key, fact_type, fact_text, confidence,
                   evidence_message_ids, source_message_id, priority, status, created_at, updated_at
            FROM user_memory_candidates
            WHERE id = ?
            ''',
            (candidate_id,),
        )
        row = await cursor.fetchone()

    return _candidate_from_row(row) if row else None


async def list_user_memory_candidates(
    telegram_user_key: Optional[str] = None,
    *,
    status: str = "pending",
    limit: int = 20,
) -> list[UserMemoryCandidateRow]:
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    params: list[Any] = []
    query = '''
        SELECT id, telegram_user_key, fact_type, fact_text, confidence,
               evidence_message_ids, source_message_id, priority, status, created_at, updated_at
        FROM user_memory_candidates
        WHERE 1 = 1
    '''
    if telegram_user_key:
        query += " AND telegram_user_key = ?"
        params.append(telegram_user_key)
    if status:
        query += " AND status = ?"
        params.append(status)
    query += " ORDER BY CASE priority WHEN 'fast' THEN 0 ELSE 1 END, id DESC LIMIT ?"
    params.append(limit)

    async with _connect(db_file) as db:
        cursor = await db.execute(query, tuple(params))
        rows = await cursor.fetchall()

    return [_candidate_from_row(row) for row in rows]


async def count_pending_user_memory_candidates(telegram_user_key: str) -> int:
    if not telegram_user_key:
        return 0

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            SELECT COUNT(*)
            FROM user_memory_candidates
            WHERE telegram_user_key = ? AND status = 'pending'
            ''',
            (telegram_user_key,),
        )
        row = await cursor.fetchone()
    return int(row[0] or 0) if row else 0


async def update_user_memory_candidate_status(
    candidate_id: int,
    status: str,
    *,
    review_note: Optional[str] = None,
) -> bool:
    if candidate_id <= 0:
        return False
    cleaned_status = status.strip().lower() or "pending"

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            UPDATE user_memory_candidates
            SET status = ?,
                review_note = ?,
                reviewed_at = CASE WHEN ? != 'pending' THEN CURRENT_TIMESTAMP ELSE reviewed_at END,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            ''',
            (cleaned_status, review_note, cleaned_status, candidate_id),
        )
        await db.commit()
        return cursor.rowcount > 0


async def mark_user_memory_candidates_status(
    candidate_ids: list[int],
    status: str,
    *,
    review_note: Optional[str] = None,
) -> int:
    valid_ids = [int(candidate_id) for candidate_id in candidate_ids if int(candidate_id) > 0]
    if not valid_ids:
        return 0
    cleaned_status = status.strip().lower() or "pending"
    placeholders = ",".join("?" for _ in valid_ids)

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    async with _connect(db_file) as db:
        cursor = await db.execute(
            f'''
            UPDATE user_memory_candidates
            SET status = ?,
                review_note = ?,
                reviewed_at = CASE WHEN ? != 'pending' THEN CURRENT_TIMESTAMP ELSE reviewed_at END,
                updated_at = CURRENT_TIMESTAMP
            WHERE id IN ({placeholders})
            ''',
            (cleaned_status, review_note, cleaned_status, *valid_ids),
        )
        await db.commit()
        return cursor.rowcount


async def list_user_memory_overviews(*, limit: Optional[int] = 50) -> list[UserMemoryOverviewRow]:
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    limit_clause = ""
    params: tuple[Any, ...] = ()
    if limit is not None and limit > 0:
        limit_clause = "\n            LIMIT ?"
        params = (limit,)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            f'''
            WITH memory_keys AS (
                SELECT telegram_user_key FROM user_memories
                UNION
                SELECT telegram_user_key FROM user_memory_facts WHERE is_active = 1
            ),
            fact_counts AS (
                SELECT telegram_user_key, COUNT(*) AS fact_count
                FROM user_memory_facts
                WHERE is_active = 1
                GROUP BY telegram_user_key
            ),
            latest_message_ids AS (
                SELECT telegram_user_key, MAX(id) AS latest_id
                FROM messages
                WHERE telegram_user_key IS NOT NULL
                GROUP BY telegram_user_key
            ),
            latest_messages AS (
                SELECT m.telegram_user_key, m.username, m.timestamp AS latest_message_at
                FROM messages m
                JOIN latest_message_ids l ON l.latest_id = m.id
            ),
            message_keys AS (
                SELECT telegram_user_key FROM messages WHERE telegram_user_key IS NOT NULL
            )
            SELECT
                k.telegram_user_key,
                COALESCE(NULLIF(um.latest_display_name, ''), lm.username, ''),
                COALESCE(um.memory_text, ''),
                um.last_refreshed_date,
                COALESCE(fc.fact_count, 0),
                lm.latest_message_at
            FROM (
                SELECT telegram_user_key FROM memory_keys
                UNION
                SELECT telegram_user_key FROM message_keys
            ) k
            LEFT JOIN user_memories um ON um.telegram_user_key = k.telegram_user_key
            LEFT JOIN fact_counts fc ON fc.telegram_user_key = k.telegram_user_key
            LEFT JOIN latest_messages lm ON lm.telegram_user_key = k.telegram_user_key
            ORDER BY COALESCE(um.updated_at, lm.latest_message_at, '') DESC, k.telegram_user_key ASC{limit_clause}
            ''',
            params,
        )
        rows = await cursor.fetchall()

    return [
        UserMemoryOverviewRow(
            telegram_user_key=str(row[0]),
            latest_display_name=str(row[1] or ''),
            memory_text=str(row[2] or ''),
            last_refreshed_date=row[3],
            fact_count=int(row[4] or 0),
            latest_message_at=row[5],
        )
        for row in rows
    ]


async def search_user_memories(query: str, *, limit: int = 20) -> list[UserMemorySearchRow]:
    needle = (query or '').strip().lower()
    if not needle:
        return []

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    like_query = f"%{needle}%"

    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            WITH display_names AS (
                SELECT telegram_user_key, latest_display_name FROM user_memories
                UNION
                SELECT telegram_user_key, username FROM messages WHERE telegram_user_key IS NOT NULL
            )
            SELECT um.telegram_user_key,
                   COALESCE(NULLIF(um.latest_display_name, ''), ''),
                   'summary' AS source,
                   um.memory_text
            FROM user_memories um
            WHERE LOWER(um.telegram_user_key) LIKE ?
               OR LOWER(um.latest_display_name) LIKE ?
               OR LOWER(um.memory_text) LIKE ?
            UNION ALL
            SELECT f.telegram_user_key,
                   COALESCE((
                       SELECT latest_display_name
                       FROM display_names d
                       WHERE d.telegram_user_key = f.telegram_user_key
                         AND COALESCE(d.latest_display_name, '') != ''
                       LIMIT 1
                   ), ''),
                   'fact:' || f.fact_type AS source,
                   f.fact_text
            FROM user_memory_facts f
            WHERE f.is_active = 1
              AND (
                  LOWER(f.telegram_user_key) LIKE ?
                  OR LOWER(f.fact_type) LIKE ?
                  OR LOWER(f.fact_text) LIKE ?
              )
            LIMIT ?
            ''',
            (like_query, like_query, like_query, like_query, like_query, like_query, limit),
        )
        rows = await cursor.fetchall()

    return [
        UserMemorySearchRow(
            telegram_user_key=str(row[0]),
            latest_display_name=str(row[1] or ''),
            source=str(row[2]),
            text=str(row[3] or ''),
        )
        for row in rows
    ]


async def get_latest_display_name_for_user(telegram_user_key: str) -> Optional[str]:
    if not telegram_user_key:
        return None

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            '''
            SELECT latest_display_name
            FROM user_memories
            WHERE telegram_user_key = ? AND COALESCE(latest_display_name, '') != ''
            ''',
            (telegram_user_key,),
        )
        row = await cursor.fetchone()
        if row and row[0]:
            return str(row[0])

        cursor = await db.execute(
            '''
            SELECT username
            FROM messages
            WHERE telegram_user_key = ? AND COALESCE(username, '') != ''
            ORDER BY id DESC
            LIMIT 1
            ''',
            (telegram_user_key,),
        )
        row = await cursor.fetchone()

    return str(row[0]) if row and row[0] else None


async def upsert_user_memory_facts(
    telegram_user_key: str,
    facts: list[Mapping[str, Any]],
) -> None:
    if not telegram_user_key or not facts:
        return
    await _upsert_memory_facts(
        table="user_memory_facts",
        key_column="telegram_user_key",
        key_value=telegram_user_key,
        facts=facts,
    )


async def get_user_messages_for_memory(
    telegram_user_key: str,
    *,
    start_date_exclusive: Optional[str],
    end_date_inclusive: str,
    after_message: Optional[tuple[str, int]] = None,
    limit: Optional[int] = 200,
) -> list[MessageRow]:
    if not telegram_user_key:
        return []

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    params: list[Any] = [telegram_user_key]
    query = (
        '''
        SELECT id, chat_id, username, content, timestamp, reply_to_username
        FROM messages
        WHERE telegram_user_key = ?
        '''
    )
    # Sargable equivalents of date(timestamp) > / <= date(?): wrapping the
    # column in date() defeated the (telegram_user_key, timestamp) index.
    # For 'YYYY-MM-DD' boundaries both forms select the same rows.
    if start_date_exclusive:
        query += " AND timestamp >= date(?, '+1 day')"
        params.append(start_date_exclusive)
    if after_message is not None:
        query += " AND (timestamp, id) > (?, ?)"
        params.extend(after_message)
    query += " AND timestamp < date(?, '+1 day') ORDER BY timestamp ASC, id ASC"
    params.append(end_date_inclusive)
    if limit and limit > 0:
        query += " LIMIT ?"
        params.append(limit)

    async with _connect(db_file) as db:
        cursor = await db.execute(query, tuple(params))
        rows = await cursor.fetchall()

    return [MessageRow(*row) for row in rows]


async def get_sticker_text(file_unique_id: str) -> Optional[str]:
    if not file_unique_id:
        return None

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        cursor = await db.execute(
            "SELECT description FROM sticker_descriptions WHERE file_unique_id = ?",
            (file_unique_id,),
        )
        row = await cursor.fetchone()
    if not row:
        return None
    description = row[0]
    return description if isinstance(description, str) and description.strip() else None


async def upsert_sticker_text(
    file_unique_id: str,
    *,
    file_id: Optional[str],
    emoji: Optional[str],
    set_name: Optional[str],
    description: str,
    description_source: str,
    tags: Optional[list[str]] = None,
    mood: Optional[str] = None,
    safe_for_reply: bool = True,
    is_animated: bool = False,
    is_video: bool = False,
) -> None:
    if not file_unique_id or not description.strip():
        return

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        await db.execute(
            '''
            INSERT INTO sticker_descriptions (
                file_unique_id,
                file_id,
                emoji,
                set_name,
                description,
                description_source,
                sticker_tags,
                mood,
                safe_for_reply,
                is_animated,
                is_video,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(file_unique_id) DO UPDATE SET
                file_id = excluded.file_id,
                emoji = excluded.emoji,
                set_name = excluded.set_name,
                description = excluded.description,
                description_source = excluded.description_source,
                sticker_tags = excluded.sticker_tags,
                mood = excluded.mood,
                safe_for_reply = excluded.safe_for_reply,
                is_animated = excluded.is_animated,
                is_video = excluded.is_video,
                updated_at = CURRENT_TIMESTAMP
            ''',
            (
                file_unique_id,
                file_id,
                emoji,
                set_name,
                description,
                description_source,
                _encode_sticker_tags(tags),
                (mood or None),
                int(safe_for_reply),
                int(is_animated),
                int(is_video),
            ),
        )
        await db.commit()


async def record_sticker_reply_usage(file_unique_id: str) -> None:
    if not file_unique_id:
        return

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    async with _connect(db_file) as db:
        await db.execute(
            '''
            UPDATE sticker_descriptions
            SET use_count = COALESCE(use_count, 0) + 1,
                last_used_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP
            WHERE file_unique_id = ?
            ''',
            (file_unique_id,),
        )
        await db.commit()


async def find_sticker_reply_candidates(query_text: str, *, limit: int = 12) -> list[StickerReplyCandidate]:
    if limit <= 0:
        return []

    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)
    terms = _sticker_search_terms(query_text)
    rows: list[tuple[Any, ...]] = []
    select_sql = '''
        SELECT
            file_unique_id,
            file_id,
            emoji,
            set_name,
            description,
            description_source,
                        sticker_tags,
                        mood,
                        safe_for_reply,
            is_animated,
                        is_video,
                        use_count,
                        last_used_at
        FROM sticker_descriptions
        WHERE file_id IS NOT NULL
          AND TRIM(file_id) <> ''
                    AND safe_for_reply = 1
    '''

    async with _connect(db_file) as db:
        if terms:
            clauses = []
            params: list[Any] = []
            for term in terms:
                like = f"%{term}%"
                clauses.append(
                    "(LOWER(description) LIKE ? OR LOWER(COALESCE(sticker_tags, '')) LIKE ? OR LOWER(COALESCE(mood, '')) LIKE ? OR LOWER(COALESCE(emoji, '')) LIKE ? OR LOWER(COALESCE(set_name, '')) LIKE ?)"
                )
                params.extend([like, like, like, like, like])
            cursor = await db.execute(
                f"{select_sql} AND ({' OR '.join(clauses)}) ORDER BY updated_at DESC LIMIT ?",
                tuple(params + [max(limit * 6, limit, 30)]),
            )
            rows = await cursor.fetchall()

        if not rows:
            cursor = await db.execute(
                f"{select_sql} ORDER BY updated_at DESC LIMIT ?",
                (max(limit * 4, limit, 30),),
            )
            rows = await cursor.fetchall()

    candidates = [_sticker_candidate_from_row(row) for row in rows]
    candidates.sort(key=lambda candidate: _score_sticker_candidate(candidate, terms), reverse=True)
    return candidates[:limit]


async def get_embedding_health_report() -> dict[str, Any]:
    runtime = await get_runtime_embedding_metadata()
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    report: dict[str, Any] = {
        "db_file": db_file,
        "runtime": {
            "backend": runtime.backend,
            "model": runtime.model,
            "dim": runtime.dim,
            "signature": runtime.signature,
        },
        "messages": 0,
        "embeddings": 0,
        "messages_without_embedding": 0,
        "invalid_embeddings": 0,
        "stored_profiles": [],
        "needs_reindex": False,
        "reasons": [],
    }

    async with _connect(db_file) as db:

        cursor = await db.execute("SELECT COUNT(*) FROM messages")
        report["messages"] = int((await cursor.fetchone() or [0])[0])

        cursor = await db.execute("SELECT COUNT(*) FROM message_embeddings")
        report["embeddings"] = int((await cursor.fetchone() or [0])[0])

        cursor = await db.execute(
            "SELECT COUNT(*) FROM messages WHERE id NOT IN (SELECT message_id FROM message_embeddings)"
        )
        report["messages_without_embedding"] = int((await cursor.fetchone() or [0])[0])

        cursor = await db.execute(
            f"SELECT COUNT(*) FROM message_embeddings e WHERE e.signature = ? AND {_INVALID_EMBEDDING_SHAPE_SQL}",
            (runtime.signature, runtime.dim, runtime.dim * _EMBEDDING_VALUE_BYTES),
        )
        report["invalid_embeddings"] = int((await cursor.fetchone() or [0])[0])

        cursor = await db.execute(
            '''
            SELECT COALESCE(signature, ''), COALESCE(backend, ''), COALESCE(model, ''), dim, COUNT(*)
            FROM message_embeddings
            GROUP BY signature, backend, model, dim
            ORDER BY COUNT(*) DESC
            '''
        )
        rows = await cursor.fetchall()

    stored_profiles = [
        {
            "signature": row[0],
            "backend": row[1],
            "model": row[2],
            "dim": row[3],
            "count": int(row[4]),
        }
        for row in rows
    ]
    report["stored_profiles"] = stored_profiles

    reasons: list[str] = []
    if report["messages_without_embedding"]:
        reasons.append(f"{report['messages_without_embedding']} messages do not have embeddings")
    if report["invalid_embeddings"]:
        reasons.append(f"{report['invalid_embeddings']} embeddings with the runtime signature have invalid dimensions or data")

    if stored_profiles:
        stored_signatures = {profile["signature"] for profile in stored_profiles if profile["signature"]}
        if runtime.signature not in stored_signatures:
            reasons.append(
                f"runtime signature {runtime.signature} is absent from stored embeddings"
            )
        if any(not profile["signature"] for profile in stored_profiles):
            reasons.append("legacy embeddings without signature metadata were found")
        if len(stored_signatures) > 1:
            reasons.append("multiple embedding signatures are mixed in the same database")

    report["needs_reindex"] = bool(reasons)
    report["reasons"] = reasons
    return report


async def log_embedding_health_report() -> dict[str, Any]:
    report = await get_embedding_health_report()
    if report["needs_reindex"]:
        logger.warning(
            "Embedding health check flagged reindex need. runtime=%s, reasons=%s",
            report["runtime"]["signature"],
            "; ".join(report["reasons"]),
        )
    else:
        logger.info(
            "Embedding health check OK. runtime=%s, embeddings=%s",
            report["runtime"]["signature"],
            report["embeddings"],
        )
    return report


async def reindex_message_embeddings(*, chat_id: Optional[int] = None) -> dict[str, Any]:
    runtime = await get_runtime_embedding_metadata()
    db_file = _db_file_path()
    _ensure_db_parent_dir(db_file)

    where_clause = f"""LEFT JOIN message_embeddings e ON e.message_id = m.id
        WHERE (e.signature IS NOT ? OR {_INVALID_EMBEDDING_SHAPE_SQL})"""
    params: list[Any] = [runtime.signature, runtime.dim, runtime.dim * _EMBEDDING_VALUE_BYTES]
    if chat_id is not None:
        where_clause += " AND m.chat_id = ?"
        params.append(chat_id)

    fetch_sql = f'''
        SELECT m.id, m.chat_id, m.username, m.content
        FROM messages m
        {where_clause}
    '''

    processed = 0
    batch_size = 64
    last_id = None
    # Page by id and close the read connection before embedding. A cursor held
    # open across model inference keeps a SQLite lock that concurrent message
    # writes then fail with "database is locked".
    while True:
        async with _connect(db_file) as db:
            cursor = await db.execute(
                fetch_sql + (" AND m.id > ?" if last_id is not None else "") + " ORDER BY m.id ASC LIMIT ?",
                (*params, *((last_id,) if last_id is not None else ()), batch_size),
            )
            chunk = await cursor.fetchall()
        if not chunk:
            break
        last_id = int(chunk[-1][0])

        texts = [f"{username}: {content}" for _, _, username, content in chunk]
        vectors, metadata = await embed_texts_with_metadata(texts)

        async with _connect(db_file) as db:
            for (message_id, row_chat_id, _username, _content), vec in zip(chunk, vectors):
                blob, dim = pack_embedding(vec)
                await db.execute(
                    '''
                    INSERT OR REPLACE INTO message_embeddings (
                        message_id,
                        chat_id,
                        embedding,
                        dim,
                        model,
                        backend,
                        signature,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ''',
                    (
                        int(message_id),
                        int(row_chat_id),
                        blob,
                        dim,
                        metadata.model,
                        metadata.backend,
                        metadata.signature,
                    ),
                )
                processed += 1
            await db.commit()

    return {
        "reindexed": processed,
        "chat_id": chat_id,
        "signature": runtime.signature,
        "backend": runtime.backend,
        "model": runtime.model,
        "dim": runtime.dim,
    }


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="RAG maintenance helpers for MioBot.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("health", help="Show embedding health and drift status.")
    subparsers.add_parser("migrate", help="Run DB schema migrations and print schema version.")

    reindex_parser = subparsers.add_parser("reindex", help="Rebuild message embeddings with the current runtime backend.")
    reindex_parser.add_argument("--chat-id", type=int, default=None, help="Optional chat id to reindex.")

    args = parser.parse_args()
    init_db()

    if args.command == "migrate":
        print(f"db_file={_db_file_path()}")
        print(f"schema_version={get_db_schema_version()}")
        return

    if args.command == "health":
        report = asyncio.run(get_embedding_health_report())
        print(f"db_file={report['db_file']}")
        print(f"runtime_signature={report['runtime']['signature']}")
        print(f"messages={report['messages']} embeddings={report['embeddings']} missing={report['messages_without_embedding']}")
        for profile in report["stored_profiles"]:
            print(
                "stored_profile="
                f"signature:{profile['signature'] or '(legacy)'} "
                f"backend:{profile['backend'] or '(unknown)'} "
                f"model:{profile['model'] or '(unknown)'} "
                f"dim:{profile['dim']} count:{profile['count']}"
            )
        if report["needs_reindex"]:
            print("needs_reindex=yes")
            for reason in report["reasons"]:
                print(f"reason={reason}")
        else:
            print("needs_reindex=no")
        return

    result = asyncio.run(reindex_message_embeddings(chat_id=args.chat_id))
    print(
        f"reindexed={result['reindexed']} chat_id={result['chat_id']} "
        f"signature={result['signature']} backend={result['backend']} model={result['model']} dim={result['dim']}"
    )


if __name__ == "__main__":
    cli_main()
