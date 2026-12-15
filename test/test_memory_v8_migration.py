import asyncio
import json
import sqlite3
from contextlib import closing

import pytest

import main
from app import database, long_memory
from app.reply2message import direct_reply_activation_decision
from test.test_long_memory_regression import ALICE, fixture_model, ingest


@pytest.fixture
def v7_store(tmp_path, monkeypatch):
    path = str(tmp_path / "v7.db")
    monkeypatch.setenv("DB_FILE", path)
    monkeypatch.setattr(database, "DB_FILE", path)
    # The changed tables' actual v7 layout, including a boundary whose source
    # has been forgotten. Other legacy tables are created by normal startup.
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, username TEXT NOT NULL,
                content TEXT NOT NULL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                telegram_user_key TEXT, telegram_message_id INTEGER);
            CREATE TABLE db_metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP);
            INSERT INTO db_metadata(key, value) VALUES ('schema_version', '7');
            CREATE TABLE group_memory_progress (
                chat_id INTEGER NOT NULL, telegram_user_key TEXT NOT NULL, last_message_id INTEGER NOT NULL,
                PRIMARY KEY(chat_id, telegram_user_key));
            CREATE TABLE group_memory_records (
                id INTEGER PRIMARY KEY, chat_id INTEGER NOT NULL, telegram_user_key TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('fact', 'event')), record_key TEXT NOT NULL, text TEXT NOT NULL,
                occurred_on TEXT NOT NULL, source_message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                source_quote TEXT NOT NULL, superseded_by_message_id INTEGER, superseded_on TEXT,
                UNIQUE(chat_id, telegram_user_key, kind, record_key, source_message_id));
            CREATE INDEX idx_group_memory_lookup ON group_memory_records(chat_id, kind, telegram_user_key, record_key, superseded_by_message_id);
            CREATE INDEX idx_group_memory_source ON group_memory_records(source_message_id);
        """)
        for chat, message, host in ((-10, 1, "GitLab"), (-20, 2, "Codeberg")):
            quote = f"2026-03-01 | group | {host}"
            db.execute("INSERT INTO messages(id, chat_id, username, telegram_user_key, content, timestamp, telegram_message_id) VALUES (?, ?, 'Alice', ?, ?, '2026-03-01 10:00:00', 1)",
                       (message, chat, ALICE, quote))
            db.execute("INSERT INTO group_memory_records VALUES (?, ?, ?, 'fact', 'beichen.repo_host', ?, '2026-03-01', ?, ?, ?, ?)",
                       (message, chat, ALICE, "北辰仓库在 " + host, message, quote,
                        99 if chat == -10 else None, "2026-07-01" if chat == -10 else None))
            db.execute("INSERT INTO group_memory_progress VALUES (?, ?, 100)", (chat, ALICE))
        db.execute("INSERT INTO messages(chat_id, username, content) VALUES (-30, 'unknown legacy user', 'do not guess ownership')")
        db.execute("UPDATE sqlite_sequence SET seq=100 WHERE name='messages'")
    return path


def test_v7_preserves_records_cursors_and_deleted_boundaries_and_replays_only_sources(v7_store, monkeypatch):
    database.init_db()
    database.init_db()
    with closing(sqlite3.connect(v7_store)) as db:
        assert db.execute("SELECT last_message_id, shared_last_message_id FROM group_memory_progress").fetchall() == [(100, 0), (100, 0)]
        assert db.execute("SELECT id, scope, superseded_by_message_id FROM group_memory_records ORDER BY id").fetchall() == [(1, "personal", 99), (2, "personal", None)]
        assert db.execute("SELECT chat_id FROM group_memory_jobs ORDER BY chat_id").fetchall() == [(-20,), (-10,)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    fixture_model(monkeypatch)

    async def run():
        assert not await long_memory.recall_group_memory(-10, "北辰", shared_only=True, historical=False)
        assert await ingest(-10, ALICE)
        assert await ingest(-20, ALICE)
        # Replay may add shared records, but cannot revive a forgotten state.
        assert not await long_memory.recall_group_memory(-10, "北辰", shared_only=True, historical=False)
        old = " ".join(await long_memory.recall_group_memory(-10, "2026-04 北辰", shared_only=True))
        other = " ".join(await long_memory.recall_group_memory(-20, "北辰", shared_only=True, historical=False))
        assert "GitLab" in old and "Codeberg" not in old
        assert "Codeberg" in other and "GitLab" not in other
        assert not await long_memory.recall_group_memory(-30, "北辰", shared_only=True, historical=False)

    asyncio.run(run())
    with closing(sqlite3.connect(v7_store)) as db:
        # The original checkpoint is preserved while the v2 cursor progresses.
        assert db.execute("SELECT last_message_id, shared_last_message_id FROM group_memory_progress WHERE chat_id=-10").fetchone() == (100, 1)


def test_failed_v7_migration_rolls_back_before_stamp_and_can_retry(v7_store, monkeypatch):
    with monkeypatch.context() as patch:
        def fail(*args):
            raise RuntimeError("synthetic interrupted migration")

        patch.setattr(database, "_set_db_schema_version", fail)
        with pytest.raises(RuntimeError, match="interrupted migration"):
            database.init_db()
    with closing(sqlite3.connect(v7_store)) as db:
        assert "scope" not in {row[1] for row in db.execute("PRAGMA table_info(group_memory_records)")}
        assert db.execute("SELECT value FROM db_metadata WHERE key='schema_version'").fetchone() == ("7",)
        assert db.execute("SELECT COUNT(*) FROM group_memory_records").fetchone() == (2,)
    database.init_db()
    with closing(sqlite3.connect(v7_store)) as db:
        assert db.execute("SELECT value FROM db_metadata WHERE key='schema_version'").fetchone() == (str(database.DB_SCHEMA_VERSION),)


@pytest.mark.parametrize("scope", ["group", "personal"])
def test_v7_reclassification_cannot_resurrect_ended_fact_under_a_renamed_key(v7_store, monkeypatch, scope):
    # v7 deduplication left no derived record for this repeated June source.
    # Both sources were inside its processed range before the July ending.
    with closing(sqlite3.connect(v7_store)) as db, db:
        db.execute("""INSERT INTO messages(id, chat_id, username, telegram_user_key, content, timestamp, telegram_message_id)
                   VALUES (10, -10, 'Alice', ?, '2026-06-01 | group | GitLab', '2026-06-01 10:00:00', 2)""", (ALICE,))
    database.init_db()
    fixture_model(monkeypatch)
    original = long_memory.chat_completion_text

    async def renamed(**kwargs):
        result = json.loads(await original(**kwargs))
        for fact in result["facts"]:
            fact["key"] = "beichen.repository_location"
            fact["scope"] = scope
        return json.dumps(result)

    monkeypatch.setattr(long_memory, "chat_completion_text", renamed)

    async def run():
        assert await ingest(-10, ALICE)
        assert not await long_memory.recall_group_memory(-10, "北辰", shared_only=True, historical=False)
        assert not await long_memory.recall_group_memory(-10, "北辰", user_key=ALICE)

    asyncio.run(run())


@pytest.mark.parametrize("with_event", [False, True])
def test_v7_late_report_projection_preserves_the_whole_legacy_interval(v7_store, monkeypatch, with_event):
    with closing(sqlite3.connect(v7_store)) as db, db:
        db.execute("UPDATE messages SET timestamp='2026-09-01 10:00:00' WHERE id=1")
        if with_event:
            db.execute("""INSERT INTO group_memory_records(chat_id, telegram_user_key, kind, record_key, text,
                       occurred_on, source_message_id, source_quote) VALUES (-10, ?, 'event', 'beichen.repo_host',
                       '北辰迁到 GitLab', '2026-03-01', 1, '2026-03-01 | group | GitLab')""", (ALICE,))
    database.init_db()
    fixture_model(monkeypatch)
    original = long_memory.chat_completion_text

    async def omit_effective_date(**kwargs):
        result = json.loads(await original(**kwargs))
        for fact in result["facts"]:
            fact.pop("effective_on")
        if with_event:
            for event in result["events"]:
                event.pop("occurred_on")
        else:
            result["events"] = []
        return json.dumps(result)

    monkeypatch.setattr(long_memory, "chat_completion_text", omit_effective_date)

    async def run():
        assert "GitLab" in " ".join(await long_memory.recall_group_memory(-10, "2026-04 北辰"))
        assert await ingest(-10, ALICE)
        historical = await long_memory.recall_group_memory(-10, "2026-04 北辰")
        assert len(historical) == 1 and "GitLab" in historical[0]
        assert not await long_memory.recall_group_memory(-10, "北辰", shared_only=True, historical=False)
        if with_event:
            events = await long_memory.recall_group_memory(-10, "2026-03 北辰发生什么变化")
            assert len(events) == 1 and "GitLab" in events[0] and "2026-03-01" in events[0]
        with closing(sqlite3.connect(v7_store)) as db:
            assert db.execute("SELECT occurred_on, superseded_on FROM group_memory_records WHERE scope='group' AND kind='fact' AND chat_id=-10").fetchone() == ("2026-03-01", "2026-07-01")

    asyncio.run(run())


def test_v7_reclassified_personal_copy_does_not_override_shared_correction(v7_store, monkeypatch):
    database.init_db()
    fixture_model(monkeypatch)

    async def run():
        assert await ingest(-20, ALICE)
        with closing(sqlite3.connect(v7_store)) as db, db:
            db.execute("INSERT INTO messages(chat_id, username, telegram_user_key, content, timestamp, telegram_message_id) VALUES (-20, 'Alice', ?, '2026-11-01 | group | GitHub', '2026-11-01 10:00:00', 3)", (ALICE,))
        assert await ingest(-20, ALICE)
        assert not await long_memory.recall_group_memory(-20, "北辰", user_key=ALICE)
        context = "\n".join(await main._load_group_reply_memory_context(
            chat_id=-20, memory_subjects=[dict(key="sender", telegram_user_key=ALICE, display="Alice")],
            decision=direct_reply_activation_decision(), query_text="北辰仓库在哪",
        ))
        assert "GitHub" in context and "Codeberg" not in context
        historical = "\n".join(await long_memory.recall_group_memory(-20, "2026-04 北辰"))
        assert "Codeberg" in historical and "GitHub" not in historical
        with closing(sqlite3.connect(v7_store)) as db:
            # The original personal record remains available for audit.
            assert db.execute("SELECT text FROM group_memory_records WHERE legacy=1 AND chat_id=-20").fetchone() == ("北辰仓库在 Codeberg",)

    asyncio.run(run())
