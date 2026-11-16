import asyncio
import json
import sqlite3
from contextlib import closing

import pytest

import main
from app import database, long_memory, memory_jobs, user_memory
from test.test_long_memory_regression import ALICE, BOB, source, store


@pytest.fixture(autouse=True)
def isolated_quota(monkeypatch):
    monkeypatch.setattr(user_memory, "_MEMORY_REFRESH_QUOTA", user_memory._DailyMemoryRefreshQuota())

    async def no_embedding(*args):
        raise RuntimeError("synthetic test; embedding disabled")

    monkeypatch.setattr(database, "_embed_message_content", no_embedding)


def queue_rows(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT chat_id, telegram_user_key, source_id FROM group_memory_jobs ORDER BY source_id").fetchall()


def test_source_and_work_commit_atomically_and_ignore_bot_messages(store, monkeypatch):
    async def run():
        message = await database.add_message(-10, "Alice", "记住北辰迁到 GitHub", telegram_user_key=ALICE)
        assert queue_rows(store) == [(-10, ALICE, 0), (-10, ALICE, message)]
        await database.add_message(-20, database.BOT_HISTORY_USERNAME, "更正", telegram_user_key=BOB)
        assert len(queue_rows(store)) == 2

        async def broken_enqueue(*args, **kwargs):
            raise RuntimeError("simulated SQLite failure")

        monkeypatch.setattr(memory_jobs, "enqueue_message", broken_enqueue)
        with pytest.raises(RuntimeError):
            await database.add_message(-20, "Bob", "must roll back", telegram_user_key=BOB)
        with closing(sqlite3.connect(store)) as db:
            assert not db.execute("SELECT 1 FROM messages WHERE content = 'must roll back'").fetchall()

    asyncio.run(run())


def test_lease_is_exclusive_and_expired_owner_cannot_finish_new_attempt(store):
    async def run():
        await database.add_message(-10, "Alice", "ordinary", telegram_user_key=ALICE)
        left, right = await asyncio.gather(memory_jobs.claim_job(now=10), memory_jobs.claim_job(now=10))
        first = left or right
        assert bool(left) != bool(right)
        assert await memory_jobs.claim_job(now=100) is None
        recovered = await memory_jobs.claim_job(now=10 + memory_jobs.LEASE_SECONDS + 1)
        assert recovered.id == first.id and recovered.token != first.token
        await memory_jobs.finish_job(first, now=300)
        assert len(queue_rows(store)) == 1
        await memory_jobs.finish_job(recovered, now=300)
        assert queue_rows(store) == []

    asyncio.run(run())


def test_arrival_during_processing_survives_completion_and_restart(store):
    async def run():
        await database.add_message(-10, "Alice", "ordinary", telegram_user_key=ALICE)
        job = await memory_jobs.claim_job(now=10)
        await database.add_message(-10, "Alice", "new arrival", telegram_user_key=ALICE)
        await memory_jobs.finish_job(job, now=11)
        # Startup is repeatable and does not erase jobs or reset their lease.
        database.init_db()
        assert queue_rows(store) == [(-10, ALICE, 0)]
        next_job = await memory_jobs.claim_job(now=12)
        assert next_job.generation > job.generation

    asyncio.run(run())


def test_urgent_source_bypasses_backlog_without_skipping_it(store, monkeypatch):
    calls = []

    async def complete(*, messages, **kwargs):
        rows = json.loads(messages[1]["content"])["source_messages"]
        calls.append([row["message_id"] for row in rows])
        return json.dumps(dict(facts=[dict(key="beichen.repo_host", scope="group", value="GitHub",
            text="北辰仓库在 GitHub", quote=row["text"], message_id=row["message_id"])
            for row in rows if "GitHub" in row["text"]], events=[]))

    monkeypatch.setattr(long_memory, "chat_completion_text", complete)
    old_ids = [source(store, -10, ALICE, f"old chatter {n}", "2025-01-01", n) for n in range(45)]

    async def run():
        newest = await database.add_message(-10, "Alice", "记住，北辰仓库迁到 GitHub", telegram_user_key=ALICE)
        assert await memory_jobs.run_one_job(now=10)
        assert calls == [[newest]]
        with closing(sqlite3.connect(store)) as db:
            assert not db.execute("SELECT 1 FROM group_memory_progress").fetchall()
        assert "GitHub" in " ".join(await long_memory.recall_group_memory(-10, "北辰", shared_only=True, historical=False))
        assert await memory_jobs.run_one_job(now=11)
        assert calls[1] == old_ids[:40]
        assert await memory_jobs.run_one_job(now=13)
        assert calls[2] == old_ids[40:] + [newest]
        assert not await memory_jobs.has_pending(-10, ALICE)
        assert queue_rows(store) == []

    asyncio.run(run())


def test_failed_extraction_retries_without_new_activity_and_without_advancing_cursor(store, monkeypatch):
    calls = []

    async def complete(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("synthetic failure")
        return '{"facts": [], "events": []}'

    monkeypatch.setattr(long_memory, "chat_completion_text", complete)
    source(store, -10, ALICE, "old source", "2025-01-01", 1)
    database.init_db()

    async def run():
        assert await memory_jobs.run_one_job(now=10)
        assert await memory_jobs.has_pending(-10, ALICE)
        with closing(sqlite3.connect(store)) as db:
            assert db.execute("SELECT attempts, last_error, available_at FROM group_memory_jobs").fetchone() == (1, "refresh_failed", 40)
        assert not await memory_jobs.run_one_job(now=20)
        assert await memory_jobs.run_one_job(now=41)
        assert queue_rows(store) == []
        assert len(calls) == 2

    asyncio.run(run())


def test_quota_deferral_and_deleted_urgent_source_are_retry_safe(store, monkeypatch):
    monkeypatch.setenv("MEMORY_REFRESH_DAILY_LIMIT", "0")

    async def run():
        message = await database.add_message(-10, "Alice", "记住北辰在 GitHub", telegram_user_key=ALICE, telegram_message_id=1)
        assert await memory_jobs.run_one_job(now=10)
        with closing(sqlite3.connect(store)) as db:
            assert db.execute("SELECT available_at FROM group_memory_jobs WHERE source_id=?", (message,)).fetchone() == (3610,)
        assert await long_memory.forget_source(-10, 1) == 1
        assert await memory_jobs.run_one_job(now=11)  # empty backlog completes
        assert await memory_jobs.run_one_job(now=3611)  # deleted urgent source completes
        assert queue_rows(store) == []

    asyncio.run(run())


def test_urgent_extraction_cannot_take_source_from_another_group_or_author(store, monkeypatch):
    wrong_chat = source(store, -20, ALICE, "secret from another group", "2026-01-01", 1)
    wrong_author = source(store, -10, BOB, "other author", "2026-01-01", 2)

    async def unexpected(**kwargs):
        pytest.fail("unauthorized source must not reach extraction")

    monkeypatch.setattr(long_memory, "chat_completion_text", unexpected)

    async def run():
        for message in (wrong_chat, wrong_author):
            assert not await long_memory.refresh_group_memory(-10, ALICE, today=long_memory.dt.date(2026, 11, 16),
                acquire_quota=lambda: True, source_id=message, include_today=True)

    asyncio.run(run())


def test_worker_lifecycle_cancels_and_releases_inflight_lease(store, monkeypatch):
    started = asyncio.Event()

    async def blocked(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    async def noop(*args):
        pass

    monkeypatch.setattr(user_memory, "refresh_group_user_memory", blocked)
    monkeypatch.setattr(main, "prepare_embedding_index", noop)
    monkeypatch.setattr(main, "close_shared_browser", noop)

    async def run():
        await database.add_message(-10, "Alice", "source", telegram_user_key=ALICE)
        await main._prepare_application(None)
        await asyncio.wait_for(started.wait(), timeout=5)
        await main._shutdown_shared_browser(None)
        assert main._MEMORY_WORKER_TASK is None
        job = await memory_jobs.claim_job()
        assert job is not None

    asyncio.run(run())


def test_shutdown_cancellation_survives_failure_to_release_lease(store, monkeypatch):
    started = asyncio.Event()

    async def blocked(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    async def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic locked database")

    monkeypatch.setattr(user_memory, "refresh_group_user_memory", blocked)
    monkeypatch.setattr(memory_jobs, "finish_job", unavailable)

    async def run():
        await database.add_message(-10, "Alice", "source", telegram_user_key=ALICE)
        worker = asyncio.create_task(memory_jobs.run_worker())
        await asyncio.wait_for(started.wait(), timeout=5)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(worker, timeout=5)

    asyncio.run(run())
