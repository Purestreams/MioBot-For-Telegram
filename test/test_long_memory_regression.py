"""Synthetic long-memory baseline: evidence, versions, time and group ACLs.

No live model or private history is used. Model outputs are fixtures so a
failure identifies storage/retrieval behavior rather than model randomness.
"""

import asyncio
import datetime as dt
import json
import sqlite3
from contextlib import closing

import pytest
import numpy as np

import main
from app import database, long_memory
from app.reply2message import direct_reply_activation_decision

TODAY = dt.date(2026, 11, 16)
ALICE, BOB = "tg_user:1", "tg_user:2"


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = str(tmp_path / "baseline.db")
    monkeypatch.setenv("DB_FILE", path)
    monkeypatch.setattr(database, "DB_FILE", path)
    database.init_db()
    return path


def source(path, chat, user, text, day, telegram_id):
    with closing(sqlite3.connect(path)) as db, db:
        return db.execute(
            """INSERT INTO messages(chat_id, telegram_user_key, username, content, timestamp, telegram_message_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (chat, user, user, text, day + " 10:00:00", telegram_id),
        ).lastrowid


async def ingest(chat, user):
    return await long_memory.refresh_group_memory(chat, user, today=TODAY, acquire_quota=lambda: True, force=True)


def fixture_model(monkeypatch):
    async def complete(*, messages, **kwargs):
        facts, events = [], []
        for row in json.loads(messages[1]["content"])["source_messages"]:
            # Fixture wire format: effective date | scope | canonical value.
            day, scope, value = row["text"].split(" | ")
            fact = dict(key="beichen.repo_host", text="北辰仓库在 " + value, value=value,
                        scope=scope, effective_on=day, quote=row["text"], message_id=row["message_id"])
            facts.append(fact)
            events.append(dict(fact, occurred_on=day))
        return json.dumps(dict(facts=facts, events=events), ensure_ascii=False)

    monkeypatch.setattr(long_memory, "chat_completion_text", complete)


def test_baseline_existing_personal_versions_and_evidence(store, monkeypatch):
    fixture_model(monkeypatch)

    async def run():
        source(store, -10, ALICE, "2026-03-01 | personal | GitLab", "2026-03-01", 1)
        await ingest(-10, ALICE)
        source(store, -10, ALICE, "2026-10-01 | personal | GitHub", "2026-10-02", 2)
        await ingest(-10, ALICE)
        assert "GitHub" in " ".join(await long_memory.recall_group_memory(-10, "北辰", user_key=ALICE))
        assert "GitLab" in " ".join(await long_memory.recall_group_memory(-10, "2026-04 北辰"))
        assert not await long_memory.recall_group_memory(-20, "2026-04 北辰")
        await long_memory.forget_source(-10, 2)
        assert not await long_memory.recall_group_memory(-10, "北辰", user_key=ALICE)

    asyncio.run(run())


def test_another_member_can_recall_shared_current_facts_without_history_words(store, monkeypatch):
    fixture_model(monkeypatch)

    async def run():
        source(store, -10, ALICE, "2026-10-01 | group | GitHub", "2026-10-01", 1)
        source(store, -20, ALICE, "2026-10-01 | group | Bitbucket", "2026-10-01", 1)
        await ingest(-10, ALICE)
        await ingest(-20, ALICE)
        context = "\n".join(await main._load_group_reply_memory_context(
            chat_id=-10, memory_subjects=[dict(key="sender", telegram_user_key=BOB, display="Bob")],
            decision=direct_reply_activation_decision(), query_text="北辰仓库在哪",
        ))
        assert "GitHub" in context and "Telegram message #1" in context
        assert "Bitbucket" not in context
        assert not await long_memory.recall_group_memory(-30, "北辰", shared_only=True, historical=False)

    asyncio.run(run())


def test_shared_conflicting_authors_are_attributed_and_not_silently_overwritten(store, monkeypatch):
    fixture_model(monkeypatch)

    async def run():
        for user, host, message in ((ALICE, "GitHub", 1), (BOB, "Codeberg", 2)):
            source(store, -10, user, f"2026-10-01 | group | {host}", "2026-10-01", message)
            await ingest(-10, user)
        lines = "\n".join(await long_memory.recall_group_memory(-10, "北辰", shared_only=True, historical=False))
        assert "conflict" in lines and "GitHub" in lines and "Codeberg" in lines
        assert ALICE in lines and BOB in lines
        source(store, -10, BOB, "2026-11-01 | group | GitHub", "2026-11-01", 3)
        await ingest(-10, BOB)
        lines = "\n".join(await long_memory.recall_group_memory(-10, "北辰", shared_only=True, historical=False))
        assert "Codeberg" not in lines and "conflict" not in lines

    asyncio.run(run())


@pytest.mark.parametrize("query", ["上个月北辰用哪个仓库", "上個月北辰用邊個倉庫", "last month 北辰仓库"])
def test_relative_month_returns_effective_state_and_never_future_or_other_group(store, monkeypatch, query):
    fixture_model(monkeypatch)

    async def run():
        for chat, day, host, telegram in ((-10, "2026-08-01", "GitLab", 1),
                                         (-10, "2026-10-12", "GitHub", 2),
                                         (-10, "2026-11-03", "Codeberg", 3),
                                         (-20, "2026-10-12", "Bitbucket", 2)):
            source(store, chat, ALICE, f"{day} | group | {host}", day, telegram)
            await ingest(chat, ALICE)
        text = "\n".join(await long_memory.recall_group_memory(-10, query, today=TODAY, shared_only=True))
        assert "GitHub" in text and "Codeberg" not in text and "Bitbucket" not in text

    asyncio.run(run())


@pytest.mark.parametrize("query", ["上个月北辰发生什么变化", "what changed last month for 北辰?", "上个月北辰改了什么"])
def test_event_query_uses_period_instead_of_state_at_period_end(store, monkeypatch, query):
    fixture_model(monkeypatch)

    async def run():
        source(store, -10, ALICE, "2026-09-01 | group | GitLab", "2026-09-01", 1)
        await ingest(-10, ALICE)
        assert not await long_memory.recall_group_memory(
            -10, query, today=TODAY, shared_only=True,
        )

    asyncio.run(run())


@pytest.mark.parametrize("query", ["北辰仓库", "GitHub"])
def test_conflict_alternatives_survive_value_queries_and_many_corroborating_authors(store, monkeypatch, query):
    fixture_model(monkeypatch)

    async def run():
        for index, value in enumerate(("Codeberg", *("GitHub" for _ in range(6)))):
            user = f"tg_user:{index + 1}"
            source(store, -10, user, f"2026-10-01 | group | {value}", "2026-10-01", index + 1)
            await ingest(-10, user)
        # Matching another group's same key must not affect this conflict set.
        source(store, -20, ALICE, "2026-10-01 | group | Bitbucket", "2026-10-01", 1)
        await ingest(-20, ALICE)
        lines = await long_memory.recall_group_memory(-10, query, shared_only=True, historical=False, max_records=6)
        text = "\n".join(lines)
        assert len(lines) == 2
        assert all("conflict" in line for line in lines)
        assert "GitHub" in text and "Codeberg" in text and "Bitbucket" not in text
        assert "Telegram message #1" in text

    asyncio.run(run())


def test_resource_values_preserve_case_sensitive_url_paths(store, monkeypatch):
    fixture_model(monkeypatch)

    async def run():
        for index, value in enumerate(("https://example.org/API", "https://example.org/api")):
            user = (ALICE, BOB)[index]
            source(store, -10, user, f"2026-10-01 | group | {value}", "2026-10-01", index + 1)
            await ingest(-10, user)
        lines = await long_memory.recall_group_memory(-10, "北辰", shared_only=True, historical=False)
        assert len(lines) == 2 and all("conflict" in line for line in lines)
        assert "/API" in " ".join(lines) and "/api" in " ".join(lines)

    asyncio.run(run())


@pytest.mark.parametrize(("query", "today", "start", "end"), [
    ("上个月北辰", dt.date(2026, 1, 5), "2025-12-01", "2025-12-31"),
    ("三個月前北辰", TODAY, "2026-08-01", "2026-08-31"),
    ("12 months ago 北辰", TODAY, "2025-11-01", "2025-11-30"),
    ("上週北辰", TODAY, "2026-11-09", "2026-11-15"),
    ("去年北辰", TODAY, "2025-01-01", "2025-12-31"),
    ("昨日北辰", dt.date(2026, 1, 1), "2025-12-31", "2025-12-31"),
    ("2024年2月北辰", TODAY, "2024-02-01", "2024-02-29"),
    ("12月北辰", dt.date(2026, 1, 1), "2025-12-01", "2025-12-31"),
])
def test_calendar_time_boundaries(query, today, start, end):
    period = long_memory.resolve_query_time(query, today=today)
    assert (period.start, period.end) == (start, end)
    assert "北辰" in period.topic
    assert long_memory.wants_history(query)


def test_missing_scope_stays_personal_and_invalid_dates_do_not_broaden_recall(store, monkeypatch):
    async def complete(*, messages, **kwargs):
        row, = json.loads(messages[1]["content"])["source_messages"]
        return json.dumps(dict(facts=[dict(key="alice.preference", text="Alice likes tea", quote=row["text"],
                                         message_id=row["message_id"])], events=[]))

    monkeypatch.setattr(long_memory, "chat_completion_text", complete)

    async def run():
        source(store, -10, ALICE, "Alice likes tea", "2026-10-01", 1)
        await ingest(-10, ALICE)
        assert await long_memory.recall_group_memory(-10, "tea", user_key=ALICE)
        assert not await long_memory.recall_group_memory(-10, "tea", shared_only=True, historical=False)
        assert not await long_memory.recall_group_memory(-10, "2026-02-30 tea", today=TODAY)

    asyncio.run(run())


@pytest.mark.parametrize("fts", [True, False])
def test_raw_history_time_filter_precedes_ranking_and_limits(store, monkeypatch, fts):
    if not fts:
        with closing(sqlite3.connect(store)) as db, db:
            for suffix in ("insert", "delete", "update"):
                db.execute(f"DROP TRIGGER IF EXISTS message_search_{suffix}")
            db.execute("DROP TABLE IF EXISTS message_search")
    wanted = source(store, -10, ALICE, "北辰仓库 GitLab", "2026-10-01", 1)
    source(store, -10, ALICE, "北辰仓库 GitLab", "2026-11-01", 2)
    source(store, -20, ALICE, "北辰仓库 GitLab", "2026-10-01", 1)
    with closing(sqlite3.connect(store)) as db, db:
        db.executemany("INSERT INTO message_embeddings(message_id, chat_id, embedding, dim, signature) VALUES (?, ?, ?, 2, 'test:2')",
                       [(row[0], row[1], np.array([1., 0.], dtype=np.float32).tobytes()) for row in db.execute("SELECT id, chat_id FROM messages").fetchall()])

    async def embed(*args):
        from app.rag_embeddings import EmbeddingMetadata
        return np.array([1., 0.], dtype=np.float32), EmbeddingMetadata("test", "test", 2, "test:2")

    monkeypatch.setattr(database, "embed_text_with_metadata", embed)

    async def run():
        for search in (database.keyword_search_messages, database.vector_search_messages):
            rows = await search(-10, "北辰仓库 GitLab", top_k=1, time_range=("2026-10-01", "2026-10-31"))
            assert [row.id for row in rows] == [wanted]

    asyncio.run(run())
