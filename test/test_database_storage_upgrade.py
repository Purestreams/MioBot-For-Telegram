import asyncio
from contextlib import asynccontextmanager
import sqlite3

import numpy as np
import pytest

from app import database
from app.rag_embeddings import EmbeddingMetadata


@pytest.fixture
def db_env(monkeypatch, tmp_path):
    db_path = tmp_path / "upgrade.db"
    monkeypatch.setenv("DB_FILE", str(db_path))
    monkeypatch.setattr(database, "DB_FILE", str(db_path))
    database._ENSURED_DB_PARENT_DIRS.clear()

    async def fake_embed_text_with_metadata(text, *, model_name=None):
        return np.array([1.0, 0.0], dtype=np.float32), EmbeddingMetadata(
            backend="test", model="test-model", dim=2, signature="test:2"
        )

    monkeypatch.setattr(database, "embed_text_with_metadata", fake_embed_text_with_metadata)
    return db_path


def test_init_db_is_idempotent_and_stamps_current_version(db_env):
    database.init_db()
    database.init_db()

    with sqlite3.connect(db_env) as db:
        version = db.execute(
            "SELECT value FROM db_metadata WHERE key = 'schema_version'"
        ).fetchone()
        marker = db.execute(
            "SELECT 1 FROM db_metadata WHERE key = 'reply_backfill_done'"
        ).fetchone()
        indexes = {
            row[1]
            for row in db.execute("PRAGMA index_list(messages)").fetchall()
        }

    assert version == (str(database.DB_SCHEMA_VERSION),)
    assert marker is not None
    assert "idx_messages_chat_id" in indexes


def test_init_db_adds_memory_cursor_to_existing_table(db_env):
    with sqlite3.connect(db_env) as db:
        db.execute("""
            CREATE TABLE user_memories (
                telegram_user_key TEXT PRIMARY KEY,
                latest_display_name TEXT NOT NULL,
                memory_text TEXT NOT NULL,
                last_refreshed_date TEXT,
                updated_at DATETIME
            )
        """)
        db.execute("INSERT INTO user_memories VALUES ('tg_user:1', 'User', 'legacy summary', '2026-04-26', NULL)")

    database.init_db()
    database.init_db()
    row = asyncio.run(database.get_user_memory("tg_user:1"))
    assert row is not None
    assert (row.memory_text, row.last_refreshed_date, row.message_cursor) == ("legacy summary", "2026-04-26", None)


def test_reply_backfill_runs_once_and_marks_completion(db_env):
    # Simulate a legacy database whose reply targets live inside content.
    with sqlite3.connect(db_env) as db:
        db.execute(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        db.execute(
            "INSERT INTO messages (chat_id, username, content) VALUES (1, 'u1', '[reply_to:Alice] hello')"
        )
        db.commit()

    database.init_db()

    with sqlite3.connect(db_env) as db:
        row = db.execute(
            "SELECT reply_to_username FROM messages WHERE id = 1"
        ).fetchone()

    assert row == ("Alice",)


def test_reply_backfill_marker_prevents_rerun(db_env):
    # If the marker already exists, legacy-looking content is left untouched.
    with sqlite3.connect(db_env) as db:
        db.execute(
            """
            CREATE TABLE db_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        db.execute(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        db.execute(
            "INSERT INTO db_metadata (key, value) VALUES ('reply_backfill_done', '1')"
        )
        db.execute(
            "INSERT INTO messages (chat_id, username, content) VALUES (1, 'u1', '[reply_to:Bob] skipped')"
        )
        db.commit()

    database.init_db()

    with sqlite3.connect(db_env) as db:
        row = db.execute(
            "SELECT reply_to_username FROM messages WHERE id = 1"
        ).fetchone()

    assert row == (None,)


def test_init_db_closes_sync_connection_handle(db_env):
    database.init_db()

    # On Windows an unclosed sqlite3 handle blocks unlink; a successful unlink
    # here proves init_db no longer leaks the connection.
    db_env.unlink()
    assert not db_env.exists()


def test_connect_applies_pragmas(db_env):
    database.init_db()

    async def _run():
        async with database._connect(str(db_env)) as db:
            mode = await (await db.execute("PRAGMA journal_mode")).fetchone()
            busy = await (await db.execute("PRAGMA busy_timeout")).fetchone()
            fkeys = await (await db.execute("PRAGMA foreign_keys")).fetchone()
        return mode[0], busy[0], fkeys[0]

    mode, busy, fkeys = asyncio.run(_run())
    assert str(mode).lower() == "wal"
    assert int(busy) == database.SQLITE_BUSY_TIMEOUT_MS
    assert int(fkeys) == 1


def test_vector_search_respects_candidate_limit(db_env, monkeypatch):
    monkeypatch.setenv("RAG_ENABLED", "1")
    monkeypatch.setenv("RAG_VECTOR_CANDIDATE_LIMIT", "1")
    database.init_db()

    async def fake_embed_text_with_metadata(text, *, model_name=None):
        return np.array([1.0, 0.0], dtype=np.float32), EmbeddingMetadata(
            backend="test", model="test-model", dim=2, signature="test:2"
        )

    monkeypatch.setattr(database, "embed_text_with_metadata", fake_embed_text_with_metadata)

    async def _seed():
        for index in range(3):
            await database.add_message(7, "u", f"cats message {index}")

    asyncio.run(_seed())

    rows = asyncio.run(database.vector_search_messages(7, "cats"))
    assert len(rows) == 1
    # The candidate cap keeps the newest message.
    assert rows[0].content == "cats message 2"


def test_vector_search_limit_ignores_drifted_signatures(db_env, monkeypatch):
    monkeypatch.setenv("RAG_ENABLED", "1")
    monkeypatch.setenv("RAG_VECTOR_CANDIDATE_LIMIT", "1")
    database.init_db()

    async def fake_embed_text_with_metadata(text, *, model_name=None):
        return np.array([1.0, 0.0], dtype=np.float32), EmbeddingMetadata(
            backend="test", model="test-model", dim=2, signature="test:current"
        )

    monkeypatch.setattr(database, "embed_text_with_metadata", fake_embed_text_with_metadata)

    async def _seed():
        await database.add_message(7, "u", "current cats")
        await database.add_message(7, "u", "drifted cats")

    asyncio.run(_seed())
    with sqlite3.connect(db_env) as db:
        db.execute("UPDATE message_embeddings SET signature = 'test:old' WHERE message_id = 2")
        db.commit()

    rows = asyncio.run(database.vector_search_messages(7, "cats"))

    assert [row.content for row in rows] == ["current cats"]


def test_invalid_embeddings_do_not_displace_valid_vectors_and_can_be_reindexed(db_env, monkeypatch):
    monkeypatch.setenv("RAG_ENABLED", "1")
    monkeypatch.setenv("RAG_VECTOR_CANDIDATE_LIMIT", "1")
    database.init_db()
    metadata = EmbeddingMetadata(backend="test", model="test-model", dim=2, signature="test:2")
    vector = np.array([1.0, 0.0], dtype=np.float32)
    selected_texts = []

    async def runtime_metadata():
        return metadata

    async def reembed(texts):
        selected_texts.extend(texts)
        return [vector] * len(texts), metadata

    monkeypatch.setattr(database, "get_runtime_embedding_metadata", runtime_metadata)
    monkeypatch.setattr(database, "embed_texts_with_metadata", reembed)

    async def run():
        for group, content in (
            (7, "valid"), (7, "short blob"), (7, "bad dimension"), (7, "wrong type"), (8, "other group"),
        ):
            await database.add_message(group, "u", content)
        with sqlite3.connect(db_env) as db:
            db.execute("UPDATE message_embeddings SET embedding = X'00000000' WHERE message_id IN (2, 5)")
            db.execute("UPDATE message_embeddings SET dim = 3 WHERE message_id = 3")
            db.execute("UPDATE message_embeddings SET embedding = '12345678' WHERE message_id = 4")
            db.execute("UPDATE message_embeddings SET dim = 'bad' WHERE message_id = 5")

        assert [row.content for row in await database.vector_search_messages(7, "cats")] == ["valid"]
        health = await database.get_embedding_health_report()
        assert health["needs_reindex"] is True
        assert health["invalid_embeddings"] == 4

        assert (await database.reindex_message_embeddings(chat_id=7))["reindexed"] == 3
        assert selected_texts == ["u: short blob", "u: bad dimension", "u: wrong type"]
        assert (await database.get_embedding_health_report())["invalid_embeddings"] == 1
        assert (await database.reindex_message_embeddings())["reindexed"] == 1
        assert (await database.get_embedding_health_report())["needs_reindex"] is False

    asyncio.run(run())


def test_reindex_pages_without_holding_the_read_connection(db_env, monkeypatch):
    database.init_db()
    metadata = EmbeddingMetadata(backend="test", model="current", dim=2, signature="test:current")
    open_during_embed = []
    connections = []
    original_connect = database._connect

    @asynccontextmanager
    async def tracking_connect(db_file):
        async with original_connect(db_file) as db:
            connections.append(db)
            try:
                yield db
            finally:
                connections.pop()

    async def fake_runtime_metadata():
        return metadata

    async def fake_batch(texts):
        # The read page must be closed before model work starts, otherwise a
        # concurrent writer blocks on the still-open cursor.
        open_during_embed.append(len(connections))
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts], metadata

    monkeypatch.setattr(database, "_connect", tracking_connect)
    monkeypatch.setattr(database, "get_runtime_embedding_metadata", fake_runtime_metadata)
    monkeypatch.setattr(database, "embed_texts_with_metadata", fake_batch)

    with sqlite3.connect(db_env) as db:
        for index in range(130):
            db.execute(
                "INSERT INTO messages (chat_id, username, content) VALUES (1, 'u', ?)",
                (f"row-{index}",),
            )
        db.commit()

    result = asyncio.run(database.reindex_message_embeddings())

    assert open_during_embed == [0, 0, 0]
    assert connections == []
    assert result["reindexed"] == 130


def test_vector_search_unlimited_when_limit_nonpositive(db_env, monkeypatch):
    monkeypatch.setenv("RAG_ENABLED", "1")
    monkeypatch.setenv("RAG_VECTOR_CANDIDATE_LIMIT", "0")
    database.init_db()

    async def fake_embed_text_with_metadata(text, *, model_name=None):
        return np.array([1.0, 0.0], dtype=np.float32), EmbeddingMetadata(
            backend="test", model="test-model", dim=2, signature="test:2"
        )

    monkeypatch.setattr(database, "embed_text_with_metadata", fake_embed_text_with_metadata)

    async def _seed():
        for index in range(3):
            await database.add_message(7, "u", f"cats message {index}")

    asyncio.run(_seed())

    rows = asyncio.run(database.vector_search_messages(7, "cats"))
    assert len(rows) == 3


def test_user_messages_for_memory_date_boundaries(db_env):
    database.init_db()

    async def _seed():
        rows = [
            ("2026-01-01 08:00:00", "day one"),
            ("2026-01-02 08:00:00", "day two"),
            ("2026-01-03 08:00:00", "day three"),
            ("2026-01-04 08:00:00", "day four"),
        ]
        for timestamp, content in rows:
            await database.add_message(5, "u", content)
        with sqlite3.connect(db_env) as raw:
            for index, (timestamp, _) in enumerate(rows, start=1):
                raw.execute(
                    "UPDATE messages SET timestamp = ?, telegram_user_key = 'tg_user:1' WHERE id = ?",
                    (timestamp, index),
                )
            raw.commit()

    asyncio.run(_seed())

    rows = asyncio.run(
        database.get_user_messages_for_memory(
            "tg_user:1",
            start_date_exclusive="2026-01-02",
            end_date_inclusive="2026-01-03",
            limit=None,
        )
    )
    # date(timestamp) > '2026-01-02' and date(timestamp) <= '2026-01-03'
    assert [row.content for row in rows] == ["day three"]


def test_user_messages_for_memory_without_start_date(db_env):
    database.init_db()

    async def _seed():
        rows = [
            ("2026-01-01 08:00:00", "day one"),
            ("2026-01-02 08:00:00", "day two"),
        ]
        for timestamp, content in rows:
            await database.add_message(5, "u", content)
        with sqlite3.connect(db_env) as raw:
            for index, (timestamp, _) in enumerate(rows, start=1):
                raw.execute(
                    "UPDATE messages SET timestamp = ?, telegram_user_key = 'tg_user:1' WHERE id = ?",
                    (timestamp, index),
                )
            raw.commit()

    asyncio.run(_seed())

    rows = asyncio.run(
        database.get_user_messages_for_memory(
            "tg_user:1",
            start_date_exclusive=None,
            end_date_inclusive="2026-01-01",
            limit=None,
        )
    )
    assert [row.content for row in rows] == ["day one"]


def test_reindex_skips_rows_already_matching_signature(db_env, monkeypatch):
    database.init_db()

    async def fake_runtime_metadata(*, model_name=None):
        return EmbeddingMetadata(
            backend="fastembed",
            model="new-model",
            dim=2,
            signature="fastembed:new-model",
        )

    async def fake_embed_texts_with_metadata(texts, *, model_name=None):
        raise AssertionError("matching rows must not be re-embedded")

    monkeypatch.setattr(database, "get_runtime_embedding_metadata", fake_runtime_metadata)
    monkeypatch.setattr(database, "embed_texts_with_metadata", fake_embed_texts_with_metadata)

    async def _seed():
        await database.add_message(9, "u", "already current")

    asyncio.run(_seed())

    with sqlite3.connect(db_env) as db:
        db.execute(
            "UPDATE message_embeddings SET signature = 'fastembed:new-model' WHERE message_id = 1"
        )
        db.commit()

    result = asyncio.run(database.reindex_message_embeddings())
    assert result["reindexed"] == 0


@pytest.mark.parametrize("chat_id", [None, 10])
def test_reindex_respects_chat_for_missing_legacy_and_drifted_embeddings(db_env, monkeypatch, chat_id):
    database.init_db()
    metadata = EmbeddingMetadata(backend="test", model="current", dim=2, signature="test:current")
    selected_texts = []

    async def fake_runtime_metadata():
        return metadata

    async def fake_batch(texts):
        selected_texts.extend(texts)
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts], metadata

    monkeypatch.setattr(database, "get_runtime_embedding_metadata", fake_runtime_metadata)
    monkeypatch.setattr(database, "embed_texts_with_metadata", fake_batch)
    with sqlite3.connect(db_env) as db:
        for group in (10, 20):
            for kind, signature in (("missing", None), ("legacy", None), ("drifted", "old"), ("current", metadata.signature)):
                cursor = db.execute(
                    "INSERT INTO messages (chat_id, username, content) VALUES (?, 'u', ?)",
                    (group, f"{group}-{kind}"),
                )
                if kind != "missing":
                    db.execute(
                        "INSERT INTO message_embeddings (message_id, chat_id, embedding, dim, model, backend, signature) VALUES (?, ?, ?, 2, 'test', 'test', ?)",
                        (cursor.lastrowid, group, np.array([0.0, 1.0], dtype=np.float32).tobytes(), signature),
                    )
        other_before = db.execute("SELECT * FROM message_embeddings WHERE chat_id = 20 ORDER BY message_id").fetchall()

    result = asyncio.run(database.reindex_message_embeddings(chat_id=chat_id))

    assert result["reindexed"] == (6 if chat_id is None else 3)
    assert all("current" not in text for text in selected_texts)
    with sqlite3.connect(db_env) as db:
        if chat_id is not None:
            assert all("10-" in text for text in selected_texts)
            assert db.execute("SELECT * FROM message_embeddings WHERE chat_id = 20 ORDER BY message_id").fetchall() == other_before
        assert db.execute("SELECT COUNT(*) FROM message_embeddings WHERE chat_id = 10 AND signature = ?", (metadata.signature,)).fetchone() == (4,)


def test_chat_overviews_limit_uses_complete_sort_with_tied_timestamps(db_env):
    database.init_db()
    with sqlite3.connect(db_env) as db:
        db.executemany(
            "INSERT INTO messages (chat_id, username, content, timestamp) VALUES (?, 'u', 'hello', '2026-10-27 00:00:00')",
            [(chat_id,) for chat_id in range(1, 131)],
        )
        db.execute("INSERT INTO global_memory_facts (chat_id, fact_type, fact_text) VALUES (1, 'note', 'remember this')")

    rows = asyncio.run(database.list_global_memory_chat_overviews(limit=2))

    assert [row.chat_id for row in rows] == [1, 130]
    assert rows[0].message_count == 1
    assert rows[0].global_fact_count == 1
    assert rows[0].latest_message_preview == "hello"
