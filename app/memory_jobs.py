"""SQLite-backed memory refresh work with expiring leases and bounded retries."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass

import aiosqlite

from app import database

logger = logging.getLogger(__name__)
LEASE_SECONDS = 180
REFRESH_TIMEOUT_SECONDS = 120
IDLE_SECONDS = 5


@dataclass(frozen=True)
class Job:
    id: int
    chat_id: int
    user_key: str
    source_id: int
    generation: int
    token: str
    attempts: int


async def enqueue_message(db: aiosqlite.Connection, chat_id: int, user_key: str, source_id: int, *, urgent: bool) -> None:
    """Called inside the message transaction: storing a message also stores work.

    source_id=0 is the ordered backlog. Urgent sources get an independent job
    and cannot advance that backlog's checkpoint over unprocessed messages.
    """
    for target, priority in ((0, 0), (source_id, 10)) if urgent else ((0, 0),):
        await db.execute(
            """INSERT INTO group_memory_jobs(chat_id, telegram_user_key, source_id, priority)
               SELECT ?, ?, ?, ? FROM messages
               WHERE id = ? AND chat_id = ? AND telegram_user_key = ? AND username != ?
               ON CONFLICT(chat_id, telegram_user_key, source_id) DO UPDATE
               SET generation = generation + 1, available_at = 0""",
            (chat_id, user_key, target, priority, source_id, chat_id, user_key, database.BOT_HISTORY_USERNAME),
        )


async def claim_job(*, now: float | None = None) -> Job | None:
    now = time.time() if now is None else now
    async with database._connect(database._db_file_path()) as db:
        await db.execute("BEGIN IMMEDIATE")
        cursor = await db.execute(
            """SELECT id, chat_id, telegram_user_key, source_id, generation, attempts FROM group_memory_jobs
               WHERE available_at <= ? AND lease_until <= ?
               ORDER BY priority DESC, available_at, id LIMIT 1""", (now, now),
        )
        row = await cursor.fetchone()
        if not row:
            await db.rollback()
            return None
        token = uuid.uuid4().hex
        await db.execute("UPDATE group_memory_jobs SET lease_token = ?, lease_until = ? WHERE id = ?",
                         (token, now + LEASE_SECONDS, row[0]))
        await db.commit()
        return Job(*row[:5], token, row[5])


async def has_pending(chat_id: int, user_key: str, source_id: int = 0) -> bool:
    async with database._connect(database._db_file_path()) as db:
        cursor = await db.execute(
            """SELECT 1 FROM messages m LEFT JOIN group_memory_progress p
               ON p.chat_id = m.chat_id AND p.telegram_user_key = m.telegram_user_key
               WHERE m.chat_id = ? AND m.telegram_user_key = ? AND m.username != ?
                 AND ((? != 0 AND m.id = ?) OR (? = 0 AND
                      (p.last_message_id IS NULL OR MIN(p.last_message_id, p.shared_last_message_id) = 0
                       OR m.id > MIN(p.last_message_id, p.shared_last_message_id)))) LIMIT 1""",
            (chat_id, user_key, database.BOT_HISTORY_USERNAME, source_id, source_id, source_id),
        )
        return await cursor.fetchone() is not None


async def finish_job(job: Job, *, delay: float | None = None, failed: bool = False, now: float | None = None) -> None:
    now = time.time() if now is None else now
    async with database._connect(database._db_file_path()) as db:
        # Only this lease may finish the attempt. A new arrival increments the
        # generation, so it cannot be erased by an earlier worker's completion.
        await db.execute("BEGIN IMMEDIATE")
        if delay is None:
            await db.execute("DELETE FROM group_memory_jobs WHERE id = ? AND lease_token = ? AND generation = ?",
                             (job.id, job.token, job.generation))
        await db.execute(
            """UPDATE group_memory_jobs SET lease_token = NULL, lease_until = 0,
               available_at = CASE WHEN generation != ? THEN 0 ELSE ? END,
               attempts = CASE WHEN ? THEN attempts + 1 ELSE 0 END, last_error = ?
               WHERE id = ? AND lease_token = ?""",
            (job.generation, now + (delay or 0), failed, "refresh_failed" if failed else None, job.id, job.token),
        )
        await db.commit()


async def run_one_job(*, now: float | None = None) -> bool:
    from app.user_memory import refresh_group_user_memory

    job = await claim_job(now=now)
    if job is None:
        return False
    try:
        if not await has_pending(job.chat_id, job.user_key, job.source_id):
            await finish_job(job, now=now)
            return True
        processed = await asyncio.wait_for(
            refresh_group_user_memory(job.chat_id, job.user_key, include_today=bool(job.source_id),
                                      source_id=job.source_id or None),
            timeout=REFRESH_TIMEOUT_SECONDS,
        )
        more = job.source_id == 0 and await has_pending(job.chat_id, job.user_key)
        # Quota/throttle deferral is retryable even without new chat activity.
        delay = 3600 if not processed else 1 if more else None
        await finish_job(job, delay=delay, now=now)
    except asyncio.CancelledError:
        try:
            await finish_job(job, delay=0, now=now)
        except Exception:
            # A locked/unavailable database cannot turn shutdown cancellation
            # into another endless worker iteration. The lease will expire.
            logger.exception("Could not release canceled memory job %s", job.id)
        raise
    except Exception:
        logger.exception("Memory job failed: chat=%s user=%s source=%s", job.chat_id, job.user_key, job.source_id)
        await finish_job(job, delay=min(3600, 30 * 2 ** min(job.attempts, 7)), failed=True, now=now)
    return True


async def run_worker(wake_event: asyncio.Event | None = None) -> None:
    while True:
        try:
            worked = await run_one_job()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Memory worker could not access the queue")
            worked = False
        if worked or wake_event is None:
            await asyncio.sleep(0.1 if worked else IDLE_SECONDS)
        else:
            try:
                await asyncio.wait_for(wake_event.wait(), timeout=IDLE_SECONDS)
            except TimeoutError:
                pass
            wake_event.clear()
