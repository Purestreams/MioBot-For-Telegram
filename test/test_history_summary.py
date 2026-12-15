import asyncio
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import agent, agent_tools as tools, database as db, history_summary as hs
from app.long_memory import forget_source

MON = "2025-12-01"
SUN = "2025-12-07"
SCOPE = tools.Scope(-1, None, summary_bytes=1400)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    path = tmp_path / "recaps.db"
    monkeypatch.setenv("DB_FILE", str(path))
    db.init_db()
    with closing(sqlite3.connect(path)) as cx, cx:
        for group in (-1, -2):
            for n, day in enumerate(("2025-11-30 16:00:00", "2025-12-07 15:59:59", "2025-12-07 16:00:00")):
                cx.execute("""INSERT INTO messages(chat_id,username,content,timestamp,telegram_message_id,
                    reply_to_telegram_message_id) VALUES(?,?,?,?,?,?)""",
                           (group, "Ann @ann", f"g{group}item{n}" + "字"*600, day, n+1, n or None))
    return path


def cached(path):
    with closing(sqlite3.connect(path)) as cx:
        return cx.execute("SELECT chat_id, week_start FROM history_summary_cache ORDER BY 1,2").fetchall()


@pytest.fixture
def llm(monkeypatch):
    async def summarize(text, limit):
        await asyncio.sleep(.01)
        return "summary " + ("B" if "g-2" in text else "A")
    mock = AsyncMock(side_effect=summarize)
    monkeypatch.setattr(hs, "_summarize", mock)
    return mock


def read(scope=SCOPE, start=MON, end=SUN):
    return asyncio.run(hs.recap(scope, start, end))


def test_raw_scope_and_exclusions(archive, llm):
    with closing(sqlite3.connect(archive)) as cx, cx:
        cx.execute("INSERT INTO messages(chat_id,username,content,timestamp) VALUES(-1,?,'bot','2025-12-03')",
                   (db.BOT_HISTORY_USERNAME,))
    result = read(tools.Scope(-1, None))
    assert result["kind"] == "transcript" and result["source_count"] == 2
    assert "#2>#1 Ann" in result["context"] and "g-2" not in result["context"]
    assert "bot" not in result["context"] and "item2" not in result["context"]
    assert "item1" not in read(tools.Scope(-1, None, 2))["context"]
    assert not cached(archive)
    llm.assert_not_awaited()


def test_full_week_single_flight_and_overlap(archive, llm):
    async def parallel():
        return await asyncio.gather(hs.recap(SCOPE, MON, SUN), hs.recap(SCOPE, MON, SUN),
                                    hs.recap(SCOPE, MON, "2025-12-14"))
    a, b, c = asyncio.run(parallel())
    assert a == b and a["kind"] == "summary" and c["total"] == 3
    assert llm.await_count == 2
    assert cached(archive) == [(-1, MON), (-1, "2025-12-08")]
    assert read() == a and llm.await_count == 2
    assert read(tools.Scope(-2, None, summary_bytes=1400))["context"] == "summary B"
    assert llm.await_count == 3
    assert read(tools.Scope(-1, None))["kind"] == "transcript"


def test_partial_and_evening_do_not_seed_cache(archive, llm):
    read(end="2025-12-03")
    assert not cached(archive)
    read(tools.Scope(-1, None, evening=True, summary_bytes=1400), start=SUN)
    assert not cached(archive)


def test_trigger_invalidation_and_forget(archive, llm):
    read(end="2025-12-14")
    read(tools.Scope(-2, None, summary_bytes=1400))
    with closing(sqlite3.connect(archive)) as cx, cx:
        cx.execute("UPDATE messages SET chat_id=-2,telegram_message_id=9 WHERE chat_id=-1 AND telegram_message_id=1")
    assert cached(archive) == [(-1, "2025-12-08")]
    read()
    asyncio.run(forget_source(-1, 2))
    assert cached(archive) == [(-1, "2025-12-08")]
    with closing(sqlite3.connect(archive)) as cx, cx:
        cx.execute("INSERT INTO messages(chat_id,username,content,timestamp) VALUES(-1,'a','import','2025-12-14 15:59:59')")
    assert not cached(archive)


def test_version_hash_and_model_invalidation(archive, llm, monkeypatch):
    read()
    with closing(sqlite3.connect(archive)) as cx, cx:
        cx.execute("UPDATE history_summary_cache SET content_hash='stale'")
    read()
    monkeypatch.setattr(hs, "PROMPT_VERSION", 23)
    read()
    with closing(sqlite3.connect(archive)) as cx, cx:
        cx.execute("UPDATE history_summary_cache SET model='changed'")
    read()
    assert llm.await_count == 4


@pytest.mark.parametrize("end", [SUN, "2025-12-03"])
def test_mutation_during_generation_never_recreates_cache(archive, monkeypatch, end):
    async def mutate(text, limit):
        with closing(sqlite3.connect(archive)) as cx, cx:
            cx.execute("DELETE FROM messages WHERE chat_id=-1")
        return "stale"
    monkeypatch.setattr(hs, "_summarize", mutate)
    with pytest.raises(RuntimeError, match="changed"):
        read(end=end)
    assert not cached(archive)


def test_split_reduce_and_retry(archive, monkeypatch):
    data = ("a\n" + "电影🙂"*1200 + "\n")*5
    assert "".join(hs._chunks(data, 2048)) == data
    assert all(hs._size(p) <= 2048 for p in hs._chunks(data, 2048))
    monkeypatch.setattr(hs, "context_capacity", lambda: 4096)
    mock = AsyncMock(return_value="short"*40)
    monkeypatch.setattr(hs, "_summarize", mock)
    assert hs._size(asyncio.run(hs._reduce(data, 1500))) <= 1500
    assert mock.await_count > len(list(hs._chunks(data, 4096 - hs._size(hs.PROMPT))))


def test_failed_week_never_published(archive, monkeypatch):
    fake = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr(hs.ai_model, "chat_completion", fake)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    with pytest.raises(TimeoutError):
        read()
    assert fake.await_count == 3 and not cached(archive)


def test_migrate_v9_preserve_history(archive):
    with closing(sqlite3.connect(archive)) as cx, cx:
        cx.execute("UPDATE db_metadata SET value='9' WHERE key='schema_version'")
        for event in ("insert", "update", "delete"):
            cx.execute("DROP TRIGGER history_week_" + event)
        cx.execute("DROP TABLE history_summary_cache")
        cx.execute("INSERT INTO history_daily VALUES(-1, ?, '[]')", (MON,))
    db.init_db()
    db.init_db()
    with closing(sqlite3.connect(archive)) as cx:
        assert cx.execute("SELECT value FROM db_metadata WHERE key='schema_version'").fetchone() == ("10",)
        assert cx.execute("SELECT count(*) FROM messages").fetchone()[0] == 6
        assert cx.execute("SELECT count(*) FROM history_daily").fetchone()[0] == 1
    assert not cached(archive)


def test_budget_no_silent_truncation(archive, monkeypatch, llm):
    with closing(sqlite3.connect(archive)) as cx, cx:
        cx.execute("UPDATE messages SET content=? WHERE chat_id=-1", ("猫"*3500,))
    q = "2025年12月第一周聊了什么"
    request = {"id": "day", "function": {"name": "get_summary", "arguments": json.dumps(dict(start=MON, end=SUN))}}
    complete = AsyncMock(side_effect=[SimpleNamespace(tool_calls=[request]),
                                      SimpleNamespace(tool_calls=[], content="answer")])
    ctx = agent.AgentContext(tools.Scope(-1, None), q, historical=True)
    assert asyncio.run(agent.run(ctx, [{"role": "user", "content": q}], complete)) == "answer"
    result = json.loads(complete.await_args.kwargs["messages"][-1]["content"])
    assert result["context"].count("猫") == 7000 and not result.get("truncated")
    llm.assert_not_awaited()


def test_summary_gate_and_rejection(monkeypatch):
    active = peak = 0

    async def respond(**kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(.01)
        active -= 1
        return SimpleNamespace(content="ok", raw={})

    async def run():
        return await asyncio.gather(*(hs._summarize("text", 2000) for _ in range(12)))

    monkeypatch.setattr(hs.ai_model, "chat_completion", respond)
    assert asyncio.run(run()) == ["ok"] * 12
    assert peak == 3
    blocked = AsyncMock(return_value=SimpleNamespace(content="", raw={"choices": [{"finish_reason": "content_filter"}]}))
    monkeypatch.setattr(hs.ai_model, "chat_completion", blocked)
    with pytest.raises(PermissionError):
        asyncio.run(hs._summarize("text", 2000))
    blocked.assert_awaited_once()


def test_summary_bypasses_short_timer_and_count_only(archive, monkeypatch):
    from app.history_time import QueryTime
    scope = tools.Scope(-1, None)
    request = {"id": "week", "function": {"name": "get_summary", "arguments": json.dumps(dict(start=MON, end=SUN))}}
    real = tools.execute

    async def slow(*args):
        await asyncio.sleep(.08)
        return await real(*args)

    monkeypatch.setattr(tools, "execute", slow)

    async def check(q):
        ctx = agent.AgentContext(scope, q, True, period=QueryTime(MON, SUN, q), overview=True)
        complete = AsyncMock(side_effect=[SimpleNamespace(tool_calls=[request]),
                                          SimpleNamespace(tool_calls=[], content="done")])
        async with asyncio.timeout(.05) as timer:
            ctx.timeout = timer
            return await agent.run(ctx, [{"role": "user", "content": q}], complete)
    assert asyncio.run(check("群里聊了什么")) == "done"
    assert "2 条消息" in asyncio.run(check("群里有多少条消息"))


def test_group_recap_scheduled_once_without_progress(monkeypatch):
    import main
    tasks = []
    def schedule(coro):
        tasks.append(asyncio.create_task(coro))
    context = SimpleNamespace(application=SimpleNamespace(create_task=schedule))

    async def run():
        wait = asyncio.Event()

        async def pipeline(update, message_text, *, release, **kwargs):
            if message_text != "你好":
                release.set()
                await wait.wait()

        monkeypatch.setattr(main, "_run_group_ai_reply_pipeline", pipeline)
        await main._handle_group_ai_reply_pipeline(None, "这阵子群友们都说了啥", context=context)
        assert len(tasks) == 1 and not tasks[0].done()
        await main._handle_group_ai_reply_pipeline(None, "你好", context=context)
        assert tasks[1].done()
        wait.set()
        await asyncio.gather(*tasks)

    asyncio.run(run())


def test_current_week_no_cache(archive, llm, monkeypatch):
    from datetime import datetime
    class DuringWeek(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2025, 12, 6, tzinfo=tz)
    monkeypatch.setattr(hs, "datetime", DuringWeek)
    read()
    llm.assert_awaited_once()
    assert not cached(archive)


def test_no_partial_reply_when_summary_fails(archive, monkeypatch):
    request = {"id": "week", "function": {"name": "get_summary", "arguments": json.dumps(dict(start=MON, end=SUN))}}
    complete = AsyncMock(return_value=SimpleNamespace(tool_calls=[request]))
    monkeypatch.setattr(tools, "execute", AsyncMock(side_effect=RuntimeError))
    ctx = agent.AgentContext(SCOPE, "回顾", True)
    assert asyncio.run(agent.run(ctx, [{"role": "user", "content": "回顾"}], complete)) == agent.UNAVAILABLE
    complete.assert_awaited_once()


@pytest.mark.parametrize("question,count_only", [
    ("昨天群里多少条消息，聊了啥？", False),
    ("昨天群里有多少条消息", True),
    ("小小宫昨天聊了多少条", True),
])
def test_count_intent(question, count_only):
    from app.history_digest import is_count_only, is_overview
    from app.history_time import resolve_query_time
    p = resolve_query_time(question)
    assert is_overview(p.topic)
    assert is_count_only(p.topic) is count_only


@pytest.mark.parametrize("finish", ["length", "content_filter"])
def test_truncated_final_answer_rejected(finish):
    ctx = agent.AgentContext(SCOPE, "昨天聊了什么", True)
    complete = AsyncMock(return_value=SimpleNamespace(tool_calls=[], content='{"reply_content": "cut',
                                                      raw={"choices": [{"finish_reason": finish}]}))
    assert asyncio.run(agent.run(ctx, [{"role": "user", "content": "回顾"}], complete)) == agent.UNAVAILABLE


def test_mutation_after_tool_before_final_reply(archive):
    request = {"id": "week", "function": {"name": "get_summary", "arguments": json.dumps(dict(start=MON, end=SUN))}}

    async def complete(messages, **kwargs):
        if messages[-1]["role"] != "tool":
            return SimpleNamespace(tool_calls=[request])
        await forget_source(-1, 2)
        return SimpleNamespace(tool_calls=[], content="stale")

    ctx = agent.AgentContext(SCOPE, "回顾", True)
    assert asyncio.run(agent.run(ctx, [{"role": "user", "content": "回顾"}], complete)) == agent.UNAVAILABLE
