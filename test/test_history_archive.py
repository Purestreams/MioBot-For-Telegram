import asyncio
import datetime as dt
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from app import database, long_memory, memory_jobs
from app.history_digest import history_digest, is_overview
from app.history_time import resolve_query_time
from app.rag_embeddings import EmbeddingMetadata

TODAY = dt.date(2026, 12, 15)
QUERY = "帮我看看去年12月群里在聊什么"


@pytest.mark.parametrize("text,start,end", [
    (QUERY, "2025-12-01", "2025-12-31"),
    ("去年十二月群里在聊什么", "2025-12-01", "2025-12-31"),
    ("去年5月", "2025-05-01", "2025-05-31"),
    ("12月1号到12月10号", "2026-12-01", "2026-12-10"),
    ("去年12月1日至十号", "2025-12-01", "2025-12-10"),
    ("去年12月到今年1月", "2025-12-01", "2026-01-31"),
    ("2025-12-01 ~ 2025-12-10", "2025-12-01", "2025-12-10"),
    ("上周五", "2026-12-11", "2026-12-11"),
    ("2024年第一季度", "2024-01-01", "2024-03-31"),
    ("上上个月", "2026-10-01", "2026-10-31"),
    ("最近半年", "2026-06-15", "2026-12-15"),
    ("去年年底", "2025-12-01", "2025-12-31"),
    ("今年年初", "2026-01-01", "2026-01-31"),
])
def test_calendar(text, start, end):
    period = resolve_query_time(text, today=TODAY)
    assert long_memory.wants_history(text)
    assert (period.start, period.end) == (start, end)
    assert "去年" not in period.topic


@pytest.mark.parametrize("text", ["去年2月29日", "去年13月", "2025-02-30", "12月10日至1日", "2025年12月到2025年1月"])
def test_invalid_dates(text):
    assert long_memory.wants_history(text)
    assert resolve_query_time(text, today=TODAY) is None


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = str(tmp_path / "chat.db")
    monkeypatch.setenv("DB_FILE", path)
    monkeypatch.setattr(database, "DB_FILE", path)
    database.init_db()
    with closing(sqlite3.connect(path)) as db, db:
        db.executemany("""INSERT INTO messages(id,chat_id,username,telegram_user_key,content,timestamp,telegram_message_id)
            VALUES(?,?,'Alice','tg_user:1',?,?,?)""", [
            (-105, -1, "needle before", "2025-11-30 15:59:59", 1),
            (-104, -1, "needle first", "2025-11-30 16:00:00", 2),
            (-103, -2, "needle private", "2025-12-01 00:00:01", 2),
            (-102, -1, "needle last", "2025-12-31 15:59:59", 3),
            (-101, -1, "needle after", "2025-12-31 16:00:00", 4),
            (1, -1, "needle middle", "2025-12-15 11:11:11", 5),
        ])
    database.init_db()
    return path


def test_daily_cache_scope_coverage_and_forgetting(store):
    period = resolve_query_time(QUERY, today=TODAY)
    assert is_overview(period.topic)
    assert not is_overview("北辰仓库是什么")
    def read():
        return asyncio.run(history_digest(-1, period))
    first = read()
    assert (first.total, first.days, first.requested_days) == (3, 3, 31)
    assert all(word in first.context for word in ("first", "last", "middle", "#2"))
    assert not any(word in first.context for word in ("private", "before", "after"))
    assert first == read()
    assert not asyncio.run(history_digest(-3, period)).total
    with closing(sqlite3.connect(store)) as db, db:
        assert db.execute("SELECT count(*) FROM history_daily").fetchone()[0] == 3
        db.execute("UPDATE messages SET content='new topic' WHERE id=-104")
        db.execute("INSERT INTO messages(chat_id,username,content,timestamp) VALUES(-1,'u','more topics','2025-12-15 10:00:00')")
        assert db.execute("SELECT count(*) FROM history_daily").fetchone()[0] == 1
    assert asyncio.run(long_memory.forget_source(-1, 3)) == 1
    updated = read()
    assert "new topic" in updated.context and "last" not in updated.context
    assert "more topics" in updated.context
    assert "new topic" not in asyncio.run(history_digest(-1, period, exclude_id=-104)).context


def test_negative_ids_reindex_retrieve_and_paginate(store, monkeypatch):
    meta = EmbeddingMetadata("test", "model", 2, "test:model")
    async def metadata():
        return meta
    async def batch(texts):
        return [np.array([1., 0.], dtype=np.float32) for _ in texts], meta
    async def single(text):
        return (await batch([text]))[0][0], meta
    monkeypatch.setattr(database, "get_runtime_embedding_metadata", metadata)
    monkeypatch.setattr(database, "embed_texts_with_metadata", batch)
    monkeypatch.setattr(database, "embed_text_with_metadata", single)
    monkeypatch.setenv("RAG_VECTOR_CANDIDATE_LIMIT", "1")

    async def check():
        assert (await database.reindex_message_embeddings(chat_id=-1))["reindexed"] == 5
        assert (await database.reindex_message_embeddings(chat_id=-1))["reindexed"] == 0
        for search in (database.vector_search_messages, database.keyword_search_messages):
            hits = await search(-1, "needle", time_range=("2025-12-01", "2025-12-31"))
            assert {m.id for m in hits} == {-104, -102, 1}
        assert [m.id for m in await database.list_webadmin_chat_messages(-1, before_id=-102)] == [-104,-105]
        assert (await database.get_recent_messages(-1, limit=1))[0].id == -101
    asyncio.run(check())


def test_negative_page_checkpoint_and_urgent_job(store, monkeypatch):
    monkeypatch.setattr(long_memory, "PAGE_SIZE", 2)
    async def check():
        key = "tg_user:1"
        assert await memory_jobs.has_pending(-1, key, -104)
        assert not await memory_jobs.has_pending(-2, key, -104)
        for expected in [[-105, -104], [-102, -101], [1]]:
            assert await memory_jobs.has_pending(-1, key)
            after, rows = await long_memory._load_page(-1, key)
            assert [r.id for r in rows] == expected
            records = [long_memory.Record("event", "project", r.content, r.timestamp[:10], r.id, r.content) for r in rows]
            assert await long_memory._save_page(-1, key, after, expected[-1], records)
            assert not await long_memory._save_page(-1, key, after, expected[-1], [])
        assert not await memory_jobs.has_pending(-1, key)
    asyncio.run(check())
    with closing(sqlite3.connect(store)) as db:
        assert db.execute("SELECT count(*) FROM group_memory_records WHERE chat_id=-1").fetchone()[0] == 5


def test_first_upgrade_keeps_archive_local_and_processes_new_sources(store):
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("DROP TABLE group_memory_progress")
        db.execute("DROP TABLE group_memory_jobs")
        db.execute("UPDATE db_metadata SET value='4' WHERE key='schema_version'")
    database.init_db()
    database.init_db()
    with closing(sqlite3.connect(store)) as db, db:
        assert not db.execute("SELECT 1 FROM group_memory_jobs").fetchone()
        db.execute("INSERT INTO messages(chat_id,username,telegram_user_key,content) VALUES(-2,'Alice','tg_user:1','new')")
    database.init_db()
    after, rows = asyncio.run(long_memory._load_page(-2, "tg_user:1"))
    assert after == -103 and [row.content for row in rows] == ["new"]
    assert asyncio.run(history_digest(-1, resolve_query_time(QUERY, today=TODAY))).total == 3


def test_monthly_digest_gives_every_day_a_slot(store):
    with closing(sqlite3.connect(store)) as db, db:
        db.executemany("INSERT INTO messages(chat_id,username,content,timestamp) VALUES(-4,'Alice',?,?)",
                       [(f"Topic{n} sample{n}", f"2025-12-{day:02} 01:00:00") for day in range(1, 32) for n in range(8)])
    digest = asyncio.run(history_digest(-4, resolve_query_time(QUERY, today=TODAY)))
    assert digest.days == 31
    assert all(f"2025-12-{day:02} #" in digest.context for day in range(1, 32))
    assert digest.context.count(" #") <= 48


@pytest.mark.parametrize("text,start,end", [
    ("上个月1号群里在聊什么", "2026-11-01", "2026-11-01"),
    ("昨天到今天聊了什么", "2026-12-14", "2026-12-15"),
    ("上个月1号到10号聊了什么", "2026-11-01", "2026-11-10"),
    ("上个月20号到12月5号聊了什么", "2026-11-20", "2026-12-05"),
    ("12月1号到昨天聊了什么", "2026-12-01", "2026-12-14"),
])
def test_relative_ranges(text, start, end):
    period = resolve_query_time(text, today=TODAY)
    assert (period.start, period.end) == (start, end)
    assert is_overview(period.topic)


@pytest.mark.parametrize("text,topic", [
    ("去年12月大家关于北辰项目聊了什么", "北辰项目"),
    ("小小宫，去年12月Alice聊了什么？", "Alice"),
    ("去年12月总结一下群里的 GitLab 话题", "GitLab"),
])
def test_named_topic_not_lost_to_recap(text, topic):
    from app.history_digest import search_topic
    period = resolve_query_time(text, today=TODAY)
    assert not is_overview(period.topic)
    assert search_topic(period.topic) == topic


@pytest.mark.parametrize("version", [None, "7", "8"])
def test_upgrade_does_not_replay_negative_archive(store, version):
    with closing(sqlite3.connect(store)) as db, db:
        db.execute("DELETE FROM group_memory_jobs")
        db.execute("DELETE FROM db_metadata WHERE key='schema_version'")
        if version:
            db.execute("INSERT INTO db_metadata(key,value) VALUES('schema_version',?)", (version,))
            db.execute("INSERT INTO group_memory_progress(chat_id,telegram_user_key,last_message_id) VALUES(-1,'tg_user:1',10)")
        else:
            db.execute("DROP TABLE group_memory_progress")
    database.init_db()
    database.init_db()
    assert not asyncio.run(memory_jobs.has_pending(-2, "tg_user:1"))
    after, rows = asyncio.run(long_memory._load_page(-1, "tg_user:1"))
    if version:
        assert after == -101 and [r.id for r in rows] == [1]
    else:
        assert not rows
