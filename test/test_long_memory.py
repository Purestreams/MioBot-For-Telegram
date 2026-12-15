import asyncio
import datetime as dt
import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

import main
from app import database, long_memory, user_memory
from app.rag_embeddings import EmbeddingMetadata
from app.reply2message import direct_reply_activation_decision


ALICE = "tg_user:1"
BOB = "tg_user:2"
TODAY = dt.date(2026, 11, 16)


@pytest.fixture
def db_path(monkeypatch, tmp_path):
    path = str(tmp_path / "memory.db")
    monkeypatch.setenv("DB_FILE", path)
    monkeypatch.setattr(database, "DB_FILE", path)
    database.init_db()
    return path


def add_source(path, chat, text, day, telegram_id, user=ALICE):
    with closing(sqlite3.connect(path)) as db, db:
        result = db.execute(
            """INSERT INTO messages (chat_id, username, content, timestamp, telegram_user_key, telegram_message_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (chat, f"user {user}", text, day + " 10:00:00", user, telegram_id),
        )
        return result.lastrowid


def record(source_id, value, quote=None, **kwargs):
    return {
        "key": "beichen.repo_host",
        "text": value,
        "quote": quote if quote is not None else value,
        "message_id": source_id,
        **kwargs,
    }


def refresh(chat, user=ALICE):
    return long_memory.refresh_group_memory(chat, user, today=TODAY, acquire_quota=lambda: True)


def test_group_uses_only_evidence_from_its_own_chat_and_author(db_path, monkeypatch):
    a = add_source(db_path, -10, "北辰 on GitLab", "2026-04-05", 91)
    b = add_source(db_path, -20, "北辰 on Bitbucket", "2026-04-05", 91)
    other_author = add_source(db_path, -10, "北辰 on Codeberg", "2026-04-05", 92, user=BOB)
    seen = []

    async def complete(*, messages, **kwargs):
        ids = [row["message_id"] for row in json.loads(messages[1]["content"])["source_messages"]]
        seen.append(ids)
        facts = (
            [record(a, "北辰 on GitLab"), record(a, "北辰 invented", "no such quote"),
             record(b, "北辰 on Bitbucket"), record(other_author, "北辰 on Codeberg")]
            if ids == [a] else [record(b, "北辰 on Bitbucket")]
        )
        return json.dumps({"facts": facts, "events": []})

    monkeypatch.setattr(long_memory, "chat_completion_text", complete)

    async def run():
        await database.upsert_user_memory(
            ALICE, latest_display_name="User", memory_text="北辰 unscoped legacy", last_refreshed_date=None,
        )
        await database.upsert_global_memory_facts(
            -10, [{"fact_type": "project", "fact_text": "北辰 shared project"}],
        )
        assert await refresh(-10)
        assert not await user_memory.get_personal_memory_context(ALICE, chat_id=-20, query_text="北辰")
        assert await refresh(-20)
        decision = direct_reply_activation_decision()
        subjects = [{"key": "sender", "telegram_user_key": ALICE, "display": "Alice"}]
        left = "\n".join(await main._load_group_reply_memory_context(
            chat_id=-10, memory_subjects=subjects, decision=decision,
            query_text="北辰", historical_query="2026-04 北辰",
        ))
        right = "\n".join(await main._load_group_reply_memory_context(
            chat_id=-20, memory_subjects=subjects, decision=decision,
            query_text="北辰", historical_query="2026-04 北辰",
        ))
        assert "GitLab" in left and "Telegram message #91" in left
        assert "Bitbucket" in right and "Telegram message #91" in right
        assert "shared project" in left and "shared project" not in right
        assert "Bitbucket" not in left and "GitLab" not in right
        assert all(term not in left + right for term in ("unscoped legacy", "invented", "Codeberg"))

    asyncio.run(run())
    assert seen == [[a], [b]]


def test_correction_keeps_dated_versions_and_forgetting_does_not_revive_old_fact(db_path, monkeypatch):
    old = add_source(db_path, -10, "2026年3月5日 北辰改用 GitLab", "2026-03-05", 101)
    same_telegram_id = add_source(db_path, -20, "北辰 other group", "2026-07-01", 102)
    seen_keys = []

    async def complete(*, messages, **kwargs):
        data = json.loads(messages[1]["content"])
        seen_keys.extend(data["current_facts"])
        row, = data["source_messages"]
        source_id, quote = row["message_id"], row["text"]
        if source_id == old:
            facts = [record(old, "北辰仓库在 GitLab", quote)]
            events = [record(old, "北辰迁到 GitLab", quote, occurred_on="2026-03-05")]
        else:
            facts = [record(source_id, "北辰仓库在 GitHub", quote, effective_on="2026-07-01")]
            events = [record(source_id, "北辰迁到 GitHub", quote, occurred_on="2026-07-01")]
        return json.dumps({"facts": facts, "events": events})

    monkeypatch.setattr(long_memory, "chat_completion_text", complete)

    async def run():
        assert await refresh(-10)
        new = add_source(db_path, -10, "2026-07-01 北辰搬到 GitHub", "2026-07-02", 102)
        assert await refresh(-10)
        assert not await refresh(-10)
        assert seen_keys == [["beichen.repo_host", "北辰仓库在 GitLab"]]
        current = " ".join(await long_memory.recall_group_memory(-10, "北辰仓库现在在哪", user_key=ALICE))
        assert "[current fact" in current and "GitHub" in current and "message #102" in current
        assert "GitLab" not in current
        march = " ".join(await long_memory.recall_group_memory(-10, "2026年3月5日 北辰"))
        assert "[event, 2026-03-05]" in march and "GitLab" in march and "message #101" in march
        april = " ".join(await long_memory.recall_group_memory(-10, "2026-04 北辰"))
        assert "[former fact" in april and "GitLab" in april and "GitHub" not in april
        july = " ".join(await long_memory.recall_group_memory(-10, "7 月 1 日 北辰"))
        assert "[event, 2026-07-01]" in july and "GitHub" in july
        effective = " ".join(await long_memory.recall_group_memory(-10, "2026-07-01 北辰"))
        assert "[fact in effect, 2026-07-01]" in effective and "GitHub" in effective and "GitLab" not in effective

        assert await long_memory.forget_source(-10, 102) == 1
        assert not await long_memory.recall_group_memory(-10, "北辰现在在哪", user_key=ALICE)
        assert not await long_memory.recall_group_memory(-10, "7 月 1 日 北辰")
        assert not await database.keyword_search_messages(-10, "GitHub")
        assert [row.id for row in await database.keyword_search_messages(-20, "other group")] == [same_telegram_id]
        with closing(sqlite3.connect(db_path)) as raw:
            assert not raw.execute("SELECT id FROM group_memory_records WHERE source_message_id = ?", (new,)).fetchall()
            assert raw.execute(
                "SELECT superseded_by_message_id FROM group_memory_records WHERE kind='fact' AND source_message_id=?",
                (old,),
            ).fetchone() == (new,)

    asyncio.run(run())


def test_late_report_inserts_historical_fact_without_replacing_newer_state(db_path, monkeypatch):
    async def complete(*, messages, **kwargs):
        row, = json.loads(messages[1]["content"])["source_messages"]
        effective_date, host, *_ = row["text"].split()
        return json.dumps({
            "facts": [record(row["message_id"], f"北辰在 {host}", row["text"], effective_on=effective_date)],
            "events": [],
        })

    monkeypatch.setattr(long_memory, "chat_completion_text", complete)

    async def run():
        for effective, host, reported, message_id in (
            ("2026-03-01", "GitLab", "2026-03-01", 101),
            ("2026-07-01", "GitHub", "2026-07-02", 102),
            ("2026-05-01", "Codeberg", "2026-08-01", 103),
        ):
            add_source(db_path, -10, f"{effective} {host} 北辰迁移", reported, message_id)
            assert await refresh(-10)

        for query, host in (("2026-04 北辰", "GitLab"), ("2026-06 北辰", "Codeberg"), ("2026-07 北辰", "GitHub")):
            row, = await long_memory.recall_group_memory(-10, query)
            assert host in row
        current, = await long_memory.recall_group_memory(-10, "北辰", user_key=ALICE)
        assert "GitHub" in current

        # Adding another historical version after removal must still respect
        # the remembered end of the earlier interval.
        assert await long_memory.forget_source(-10, 102) == 1
        add_source(db_path, -10, "2026-06-15 Bitbucket 北辰迁移", "2026-09-01", 104)
        assert await refresh(-10)
        june, = await long_memory.recall_group_memory(-10, "2026-06 北辰")
        assert "Bitbucket" in june
        assert not await long_memory.recall_group_memory(-10, "北辰", user_key=ALICE)

    asyncio.run(run())


def test_fact_date_must_be_supported_by_the_cited_quote():
    source = database.MessageRow(
        1, -10, "Alice", "2026-03-01 发了邮件；北辰 GitHub", "2026-07-02 01:02:03",
    )
    payload = json.dumps({
        "facts": [record(1, "北辰在 GitHub", "北辰 GitHub", effective_on="2026-03-01")],
        "events": [],
    })
    fact, = long_memory._parse_records(payload, [source])
    assert fact.occurred_on == "2026-07-02"


def test_fact_can_reuse_verified_date_from_identical_event_only():
    quote = "北辰在 2026-07-01 迁到 GitHub"
    source = database.MessageRow(1, -10, "Alice", quote, "2026-07-02 10:00:00")
    github = record(1, "北辰在 GitHub", quote)
    payload = json.dumps({
        "facts": [github, record(1, "另一条事实", quote)],
        "events": [dict(github, occurred_on="2026-07-01")],
    })
    github_fact, other_fact, event = long_memory._parse_records(payload, [source])
    assert github_fact.occurred_on == event.occurred_on == "2026-07-01"
    assert other_fact.occurred_on == "2026-07-02"


def test_failed_extraction_can_retry_without_advancing_checkpoint(db_path, monkeypatch):
    source_id = add_source(db_path, -10, "北辰在 GitLab", "2026-04-05", 101)
    seen_ids = []

    async def complete(*, messages, **kwargs):
        row, = json.loads(messages[1]["content"])["source_messages"]
        seen_ids.append(row["message_id"])
        if len(seen_ids) == 1:
            return '{"facts": []}'
        return json.dumps({"facts": [record(source_id, "北辰在 GitLab")], "events": []})

    monkeypatch.setattr(long_memory, "chat_completion_text", complete)

    async def run():
        with pytest.raises(ValueError):
            await refresh(-10)
        assert await refresh(-10)
        assert not await refresh(-10)
        assert len(await long_memory.recall_group_memory(-10, "北辰", user_key=ALICE)) == 1

    asyncio.run(run())
    assert seen_ids == [source_id, source_id]


def test_fts_backfills_old_rows_and_tracks_updates_and_deletion(db_path):
    # Simulate a version 6 database that predated the index.
    with closing(sqlite3.connect(db_path)) as db, db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'message_search'").fetchone():
            pytest.skip("SQLite has no FTS5 trigram tokenizer")
        for suffix in ("insert", "update", "delete"):
            db.execute(f"DROP TRIGGER message_search_{suffix}")
        db.execute("DROP TABLE message_search")
        db.execute("UPDATE db_metadata SET value = '6' WHERE key = 'schema_version'")
    old = add_source(db_path, -10, "我哋決定北辰專案用 GitLab", "2025-04-05", 10)
    add_source(db_path, -20, "我哋決定北辰專案用 GitLab", "2025-04-05", 10)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executemany(
            "INSERT INTO messages (chat_id, username, content) VALUES (-10, 'Alice', ?)",
            [(f"ordinary recent chatter {n}",) for n in range(600)],
        )
    database.init_db()

    async def run():
        assert [row.id for row in await database.keyword_search_messages(-10, "北辰專案 GitLab")] == [old]
        assert [row.id for row in await database.keyword_search_messages(-10, "北辰")] == [old]
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("UPDATE messages SET content = '計劃改用 Codeberg' WHERE id = ?", (old,))
        assert not await database.keyword_search_messages(-10, "GitLab")
        assert [row.id for row in await database.keyword_search_messages(-10, "Codeberg")] == [old]
        assert await long_memory.forget_source(-10, 10) == 1
        assert not await database.keyword_search_messages(-10, "Codeberg")

    asyncio.run(run())


def test_lexical_history_fallback_keeps_chat_scope_without_fts(db_path):
    with closing(sqlite3.connect(db_path)) as db, db:
        for suffix in ("insert", "update", "delete"):
            db.execute(f"DROP TRIGGER IF EXISTS message_search_{suffix}")
        db.execute("DROP TABLE IF EXISTS message_search")
    match = add_source(db_path, -10, "北辰專案 went to GitLab", "2026-03-05", 101)
    add_source(db_path, -20, "北辰專案 went to GitLab", "2026-03-05", 101)

    rows = asyncio.run(database.keyword_search_messages(-10, "北辰專案 GitLab"))
    assert [row.id for row in rows] == [match]


@pytest.mark.parametrize("error", ["no such module: fts5", "no such tokenizer: trigram"])
def test_existing_fts_index_recovers_writes_missed_during_fallback(db_path, monkeypatch, error):
    with closing(sqlite3.connect(db_path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'message_search'").fetchone():
            pytest.skip("SQLite has no FTS5 trigram tokenizer")
    kept = add_source(db_path, -10, "needle retained", "2025-04-05", 10)
    gone = add_source(db_path, -10, "needle removed during fallback", "2025-04-05", 11)
    add_source(db_path, -20, "needle other chat", "2025-04-05", 11)

    def unavailable(_db):
        raise sqlite3.OperationalError(error)

    async def ids_for_needle():
        return {row.id for row in await database.keyword_search_messages(-10, "needle")}

    with monkeypatch.context() as patch:
        patch.setattr(database, "_probe_message_search", unavailable)
        database.init_db()
        database.init_db()
        assert asyncio.run(long_memory.forget_source(-10, 11)) == 1
        fresh = add_source(db_path, -10, "needle added during fallback", "2026-07-01", 12)
        with closing(sqlite3.connect(db_path)) as db:
            assert db.execute("SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'message_search_%'").fetchall() == []
            # Index stayed intact but missed the intervening writes.
            indexed = {row[0] for row in db.execute("SELECT rowid FROM message_search WHERE message_search MATCH 'needle'")}
            assert gone in indexed and fresh not in indexed
        assert asyncio.run(ids_for_needle()) == {kept, fresh}

    database.init_db()
    database.init_db()
    assert asyncio.run(ids_for_needle()) == {kept, fresh}
    with closing(sqlite3.connect(db_path)) as db:
        indexed = {row[0] for row in db.execute("SELECT rowid FROM message_search WHERE message_search MATCH 'needle'")}
        assert gone not in indexed and fresh in indexed
        db.execute("INSERT INTO message_search(message_search, rank) VALUES ('integrity-check', 1)")


def test_vector_history_ranks_across_pages_and_fuses_keyword_hits(db_path, monkeypatch):
    monkeypatch.setenv("RAG_ENABLED", "1")
    monkeypatch.setenv("RAG_VECTOR_CANDIDATE_LIMIT", "0")
    metadata = EmbeddingMetadata("test", "test-model", 2, "test:2")
    close = np.array([1.0, 0.0], dtype=np.float32)
    far = np.array([0.0, 1.0], dtype=np.float32)
    middle = np.array([0.5, 0.5], dtype=np.float32)

    async def embed(*args, **kwargs):
        return close, metadata

    monkeypatch.setattr(database, "embed_text_with_metadata", embed)
    old = add_source(db_path, -10, "old semantic reply", "2025-04-05", 10)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executemany(
            "INSERT INTO messages (chat_id, username, content) VALUES (-10, 'Alice', ?)",
            [(f"ordinary recent chatter {n}",) for n in range(1050)],
        )
    newer = add_source(db_path, -10, "recent semantic reply", "2026-11-10", 11)
    add_source(db_path, -10, "exact-keyword reply", "2025-07-10", 12)
    add_source(db_path, -10, "latest filler", "2026-11-15", 14)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executemany(
            """INSERT INTO message_embeddings (message_id, chat_id, embedding, dim, signature)
               VALUES (?, -10, ?, 2, 'test:2')""",
            [(n, (close if n == old else middle if n == newer else far).tobytes()) for n in range(old, newer + 1)],
        )

    async def run():
        ranked = await database.vector_search_messages(-10, "exact keyword", top_k=2)
        assert [row.id for row in ranked] == [old, newer]
        _, retrieved = await database.get_prompt_context_parts(-10, "exact keyword", recent_n=1, retrieved_k=2)
        assert len(retrieved) == 2
        assert any("old semantic reply" in line for line in retrieved)
        assert any("exact-keyword reply" in line for line in retrieved)

    asyncio.run(run())
