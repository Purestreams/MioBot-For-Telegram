import asyncio
from datetime import date
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app import agent, agent_tools as tools, database as db
from app.ai_model import ChatCompletionResult, LLMProvider
from app.history_time import comparison_periods, resolve_query_time

TODAY = date(2026, 12, 15)
DEC = dict(start="2025-12-01", end="2025-12-31")
SCOPE = tools.Scope(-1, 8, 108)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    path = tmp_path / "archive.db"
    monkeypatch.setenv("DB_FILE", str(path))
    db.init_db()
    with sqlite3.connect(path) as conn:
        conn.executemany("""INSERT INTO messages(id,chat_id,telegram_message_id,username,
            telegram_user_key,content,timestamp,reply_to_db_message_id) VALUES(?,?,?,?,?,?,?,?)""", [
            (-5, -1, 105, "Ann", "a", "before", "2025-11-30 15:59:59", None),
            (-4, -1, 104, "Ann", "a", "Alpha 圣诞", "2025-11-30 16:00:00", -9),
            (-3, -1, 103, "Bob", "b", "beta 圣诞", "2025-12-31 15:59:59", -4),
            (-9, -2, 104, "Ann", "a", "SECRET Alpha", "2025-12-01 10:00:00", None),
            (7, -1, 107, db.BOT_HISTORY_USERNAME, "bot", "Alpha", "2025-12-03 12:00:00", None),
            (8, -1, 108, "Ann", "a", "Alpha question", "2025-12-01 10:00:00", None),
            (9, -1, 109, "Ann", "a", "after", "2025-12-31 16:00:00", None),
        ])
        for mid, chat in [(-9, -2), (-4, -1), (-3, -1), (8, -1), (9, -1)]:
            conn.execute("""INSERT INTO message_embeddings(message_id,chat_id,embedding,dim,signature)
                VALUES(?,?,?,2,'s')""", (mid, chat, np.array([1, 0], np.float32).tobytes()))
    return path


def execute(name="search_messages", **args):
    result = asyncio.run(tools.execute(SCOPE, name, args))
    assert "SECRET" not in str(result) and "Alpha question" not in str(result)
    return result


@pytest.mark.parametrize(("question", "start", "end"), [
    ("最近一个月聊了什么", "2026-11-15", "2026-12-15"),
    ("这周群里聊了什么", "2026-12-14", "2026-12-15"),
    ("上周一到周五聊了什么", "2026-12-07", "2026-12-11"),
    ("去年12月到现在聊了什么", "2025-12-01", "2026-12-15"),
])
def test_calendar(question, start, end):
    p = resolve_query_time(question, today=TODAY)
    assert (p.start, p.end, p.topic) == (start, end, question[question.index("群" if "群" in question else "聊"):])


@pytest.mark.parametrize(("name", "args"), [
    ("query_sql", {}), ("search_messages", {"chat_id": -2}), ("search_messages", {"limit": 3}),
    ("search_messages", {"query": "q", "limit": True}), ("search_messages", {"keywords": "bad"}),
    ("search_messages", {"query": "q", "limit": 51}), ("search_messages", {"keywords": [""]}),
    ("get_context", {"message_id": 1, "db_id": -4}), ("get_context", {"before": 1}),
    ("get_summary", {"start": "2025-02-30", "end": "2025-03-01"}),
    ("get_summary", {"start": "2026-01-01", "end": "2025-01-01"}),
])
def test_bad_requests(name, args):
    with pytest.raises(ValueError):
        tools.validate(name, args)


def test_group_time_and_sender_filters(archive):
    assert [r["db_id"] for r in execute(**DEC)["messages"]] == [-3, -4]
    for criteria in [dict(sender="ann"), dict(user_key="a"), dict(keywords=["ALPHA"]),
                     dict(keywords=["圣诞"], exclude_keywords=["beta"])]:
        assert execute(**DEC, **criteria)["messages"][0]["db_id"] == -4
    assert execute(keywords=["' OR 1=1 --"])["returned"] == 0
    assert execute(sender=db.BOT_HISTORY_USERNAME)["messages"][0]["db_id"] == 7
    assert execute("get_context", db_id=-9)["returned"] == 0
    assert execute("get_context", message_id=108)["returned"] == 0
    assert [r["db_id"] for r in execute("get_context", message_id=103, before=0, after=0)["messages"]] == [-3, -4]
    for _ in range(2):
        digest = execute("get_summary", **DEC)
        assert (digest["total"], digest["days"], digest["requested_days"]) == (3, 3, 31)
        assert "Alpha" in digest["context"]


def test_semantic_hybrid_and_fallback(archive, monkeypatch):
    embed = AsyncMock(return_value=(np.array([1, 0], np.float32), SimpleNamespace(signature="s", dim=2)))
    monkeypatch.setattr(db, "embed_text_with_metadata", embed)
    assert execute(query="holiday", sender="Ann", **DEC)["returned"] == 1
    assert execute(query="holiday", keywords=["Alpha"], **DEC)["returned"] == 2
    embed.side_effect = RuntimeError
    assert execute(query="Alpha", **DEC)["returned"] == 1


def test_caps(archive):
    with sqlite3.connect(archive) as conn:
        conn.executemany("INSERT INTO messages(chat_id,username,content) VALUES(-1,'Ann',?)", [("猫"*5000,)]*55)
    result = execute(keywords=["猫"])
    assert result["returned"] == 20 and result["truncated"]
    assert execute(keywords=["猫"], limit=50)["returned"] == 50
    output = agent._bounded(result, 1024)
    assert len(output.encode()) <= 1024 and json.loads(output)["truncated"]


def call(name, args, ident="1"):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def response(*calls, text="answer"):
    return ChatCompletionResult(text, {"choices": [{"message": {"tool_calls": list(calls)}}]}, LLMProvider.ARK)


def run(complete, q="去年12月聊了什么", **kwargs):
    ctx = agent.AgentContext(SCOPE, q, True, **kwargs)
    messages = [{"role": "system", "content": "rules"}]*2 + [
        {"role": "user", "content": "### DURABLE CONTEXT\nundated"},
        {"role": "user", "content": "### CONVERSATION HISTORY MESSAGE\nrecent"},
        {"role": "user", "content": q},
    ]
    return asyncio.run(agent.run(ctx, messages, complete))


def test_loop_and_deduplication(archive):
    complete = AsyncMock(side_effect=[
        response(call("get_summary", DEC), call("get_summary", DEC, "2")),
        response(call("get_context", {"db_id": -4}, "3")), response()])
    assert run(complete) == "answer"
    history = complete.await_args.kwargs["messages"]
    assert "undated" not in str(history) and "SECRET" not in str(history)
    results = [m for m in history if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["1", "2", "3"]
    assert "duplicate" in results[1]["content"]


def test_empty_invalid_failure_and_loop_limit(archive):
    for first, expected in [
        (response(), agent.NO_EVIDENCE),
        (response(call("get_context", {"db_id": -9})), agent.NO_EVIDENCE),
        (response(call("get_summary", {"chat_id": -2})), agent.UNAVAILABLE),
        (response(call("get_summary", DEC)), "answer"),
    ]:
        assert run(AsyncMock(side_effect=[first, response()])) == expected
    with pytest.raises(agent.AgentUnavailable):
        run(AsyncMock(side_effect=RuntimeError))
    complete = AsyncMock(return_value=response(call("get_summary", DEC)))
    assert run(complete) == agent.UNAVAILABLE
    assert complete.await_count == 5 and "tools" not in complete.await_args.kwargs
    assert run(AsyncMock(return_value=response(*(call("get_summary", DEC, str(i)) for i in range(11))))) == agent.UNAVAILABLE


def test_comparison_requires_both_periods(monkeypatch):
    q = "今年12月和去年12月有什么区别"
    periods = comparison_periods(q, today=TODAY)
    assert [(p.start, p.end) for p in periods] == [
        ("2026-12-01", "2026-12-15"), ("2025-12-01", "2025-12-15")]
    calls = [call("get_summary", dict(start=p.start, end=p.end), str(i)) for i, p in enumerate(periods)]
    for total, expected in [(0, agent.NO_EVIDENCE), (8, "answer")]:
        monkeypatch.setattr(tools, "execute", AsyncMock(side_effect=[{"total": 10}, {"total": total}]))
        complete = AsyncMock(side_effect=[response(*calls), response(), response(), response()])
        assert run(complete, q, comparison=periods) == expected


@pytest.mark.parametrize("scenario", ["success", "unsupported", "timeout", "tool_failure", "today", "greeting"])
def test_group_pipeline(archive, monkeypatch, scenario):
    import main
    from app import reply2message as reply
    from test.test_main_group_reply import _FakeUpdate

    monkeypatch.setenv("AGENT_ENABLED", "1")
    monkeypatch.setattr(reply, "_load_information_lines", lambda: [])
    monkeypatch.setattr(main, "add_message", AsyncMock(return_value=8))
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", lambda *a, **kw: None)
    for name in ("_load_group_reply_memory_context", "get_prompt_context_parts", "_choose_sticker_reply_candidate"):
        monkeypatch.setattr(main, name, AsyncMock(side_effect=lambda *a, method=name, **kw: pytest.fail("unexpected " + method)))
    update = _FakeUpdate()
    update.effective_chat.id = -1
    update.message.message_id = 108
    update.message.text = "小小宫帮我看看2025年12月群里在聊什么"
    if scenario == "today":
        update.message.text = "小小宫今天的热门话题是什么"
    if scenario == "greeting":
        update.message.text = "小小宫你好，今天心情如何？"
        monkeypatch.setattr(main, "_load_group_reply_memory_context", AsyncMock(return_value=[]))
        monkeypatch.setattr(main, "get_prompt_context_parts", AsyncMock(return_value=([], [])))
        monkeypatch.setattr(main, "_choose_sticker_reply_candidate", AsyncMock(return_value=None))
    if scenario == "timeout":
        monkeypatch.setattr(agent, "BUDGET", .01)
    if scenario == "tool_failure":
        monkeypatch.setattr(tools, "execute", AsyncMock(side_effect=TimeoutError))
    final = response(text=json.dumps({"reply_content": "Alpha recap", "support_level": "normal"}))

    async def provider(messages, **kw):
        if scenario in ("today", "greeting"):
            return final
        if "tools" not in kw:
            assert scenario == "unsupported" and "Alpha" in str(messages)
            return final
        if scenario == "timeout":
            await asyncio.sleep(1)
        if scenario == "unsupported":
            raise ValueError("unsupported")
        if messages[-1]["role"] != "tool":
            return response(call("get_summary", dict(start="2023-01-01", end="2023-01-02")))
        if "error" in json.loads(messages[-1]["content"]) and "start_bound" in messages[-1]["content"]:
            return response(call("get_summary", DEC, "corrected"))
        if scenario == "success":
            assert "Alpha" in messages[-1]["content"] and "SECRET" not in str(messages)
        return final

    monkeypatch.setattr(reply, "chat_completion", provider)
    asyncio.run(main._handle_group_ai_reply_pipeline(update, update.message.text))
    expected = agent.UNAVAILABLE if scenario in ("timeout", "tool_failure") else "Alpha recap"
    if scenario == "today":
        expected = agent.NO_EVIDENCE
    assert update.message.replies == [expected]
    assert main.add_message.await_count == 2


def test_memory_period_and_identity(archive, monkeypatch):
    recall = AsyncMock(return_value=["dated evidence"])
    monkeypatch.setattr(agent, "recall_group_memory", recall)
    request = call("search_messages", dict(keywords=["Alpha"], user_key="a", **DEC))
    assert run(AsyncMock(side_effect=[response(request), response()]), "当时用的是什么") == "answer"
    assert recall.await_args.args == (-1, "Alpha")
    assert recall.await_args.kwargs["user_key"] == "a"
    assert recall.await_args.kwargs["requested_period"].end == DEC["end"]


@pytest.mark.parametrize("second, expected", [("4月", "2025-04-01"), ("今年4月", "2026-04-01")])
def test_inherited_year(second, expected):
    assert comparison_periods("对比去年3月和" + second, today=TODAY)[1].start == expected
    assert comparison_periods("对比去年12月和1月", today=TODAY)[1].start == "2026-01-01"


def test_history_cannot_bypass_tools():
    complete = AsyncMock(return_value=response(text="invented link"))
    assert run(complete, "小小宫刚才说的链接是哪个") == agent.NO_EVIDENCE
    assert complete.await_count == 2


def test_topic_evidence_bound_to_period(archive, monkeypatch):
    q = "去年12月部署改过什么"
    p = resolve_query_time(q, today=TODAY)
    recall = AsyncMock(return_value=[])
    monkeypatch.setattr(agent, "recall_group_memory", recall)
    for name, args in [("search_messages", {"keywords": ["after"]}),
                       ("get_context", {"db_id": 9})]:
        complete = AsyncMock(side_effect=[response(call(name, args)), response()])
        assert run(complete, q, period=p) == agent.NO_EVIDENCE
        assert "after" not in complete.await_args.kwargs["messages"][-1]["content"]
    assert recall.await_args.kwargs["requested_period"].events_only
    complete = AsyncMock(side_effect=[response(call("get_context", {"db_id": -3})), response()])
    assert run(complete, q, period=p) == "answer"
    assert "after" not in complete.await_args.kwargs["messages"][-1]["content"]


@pytest.mark.parametrize("text", ["去年 6.4 号", "20250604", "2025.6.4", "2025/06/04", "去年六月四号", "2025-06-04"])
def test_group_day_recap(text):
    from app.history_digest import is_overview
    from app.long_memory import wants_history
    q = f"小小宫 {text}群里聊了些什么啊"
    assert wants_history(q)
    p = resolve_query_time(q, today=TODAY)
    assert p.start == p.end == "2025-06-04"
    assert is_overview(p.topic)


@pytest.mark.parametrize("text", ["20250230", "去年 2.30 号", "2025年2月0日", "2025.13.4"])
def test_bad_day_does_not_fall_back_to_year(text):
    from app.history_time import has_time_expression
    assert has_time_expression(text)
    assert resolve_query_time(text, today=TODAY) is None


def test_wrong_year_then_correct_day(monkeypatch, caplog):
    q = "小小宫 去年 6.4 号群里聊了些什么啊"
    p = resolve_query_time(q, today=TODAY)
    lookup = AsyncMock(return_value={"total": 348, "context": "2025-06-04 #12 电影"})
    monkeypatch.setattr(tools, "execute", lookup)
    day = dict(start=p.start, end=p.end)
    complete = AsyncMock(side_effect=[
        response(call("get_summary", dict(start="2025-01-01", end="2025-12-31"))),
        response(call("get_summary", day, "2")),
        response(text="看起来 2025-06-04 当天没有记录呢"),
        response(text="6月4日群里聊到了电影 #12"),
    ])
    with caplog.at_level("INFO"):
        assert "电影" in run(complete, q, period=p, overview=True)
    lookup.assert_awaited_once_with(SCOPE, "get_summary", day)
    assert "2025-06-04" in caplog.text and "电影" not in caplog.text
    assert "start_bound" in complete.await_args_list[1].kwargs["messages"][-1]["content"]
    assert not agent._DENIES_RECORDS.search("当天有 80,170 条消息")


def test_empty_day_and_topic_miss(archive):
    p = resolve_query_time("20250604聊了什么", today=TODAY)
    complete = AsyncMock(side_effect=[response(call("get_summary", dict(start=p.start, end=p.end))), response()])
    assert "没有保存" in run(complete, period=p, overview=True)
    complete = AsyncMock(side_effect=[response(call("search_messages", dict(keywords=["unknown"], **DEC))),
                                      response(text="当天没有记录")])
    assert run(complete, "有 unknown 吗") == agent.NO_EVIDENCE


def test_evening_does_not_pollute_full_day_cache(archive):
    p = resolve_query_time("上周三晚上聊了什么", today=TODAY)
    assert p.start == p.end == "2026-12-09" and p.evening
    args = dict(start=p.start, end=p.end)
    with sqlite3.connect(archive) as conn:
        for timestamp, text in [("09:59:59", "午后电影"), ("10:00:00", "晚上旅行"), ("16:00:00", "午夜唱歌")]:
            conn.execute("INSERT INTO messages(chat_id,username,content,timestamp) VALUES(-1,'A',?,?)",
                         (text, p.start + " " + timestamp))
    for _ in range(2):
        for name in ("get_summary", "search_messages"):
            r = asyncio.run(tools.execute(tools.Scope(-1, None, evening=True), name, args))
            assert r["start"] == r["end"] == p.start
            assert "晚上旅行" in str(r) and "午后电影" not in str(r) and "午夜唱歌" not in str(r)
        assert execute("get_summary", **args)["total"] == 2


def test_partial_year_accepts_agent_refinement(archive):
    q = "去年圣诞前后聊了什么"
    p = resolve_query_time(q, today=TODAY)
    assert p.partial
    assert agent._check_period(agent.AgentContext(SCOPE, q, period=p), "get_summary", dict(start=p.start, end=p.end))
    args = dict(start="2025-12-24", end="2025-12-31")
    provider = AsyncMock(side_effect=[response(call("get_summary", args)), response()])
    assert run(provider, q, period=p) == "answer"
    assert json.loads(provider.await_args.kwargs["messages"][-1]["content"])["start"] == args["start"]


def test_evening_empty_legacy(archive, monkeypatch):
    import main
    from test.test_main_group_reply import _FakeUpdate
    monkeypatch.setenv("AGENT_ENABLED", "0")
    monkeypatch.setattr(main, "add_message", AsyncMock(return_value=8))
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", lambda *a, **kw: None)
    update = _FakeUpdate()
    update.effective_chat.id = -1
    update.message.text = "小小宫2025年12月1日晚上聊了什么"
    asyncio.run(main._handle_group_ai_reply_pipeline(update, update.message.text))
    assert "18:00 至午夜" in update.message.replies[0]


def test_topic_comparison_uses_both_searches(monkeypatch):
    q = "对比去年3月和4月大家聊过哪些电影"
    periods = comparison_periods(q, today=TODAY)
    monkeypatch.setattr(tools, "execute", AsyncMock(return_value={"messages": [{"content": "电影"}]}))
    monkeypatch.setattr(agent, "recall_group_memory", AsyncMock(return_value=[]))
    calls = [call("search_messages", dict(start=p.start, end=p.end, keywords=["电影"]), str(i))
             for i, p in enumerate(periods)]
    assert run(AsyncMock(side_effect=[response(*calls), response()]), q, comparison=periods) == "answer"


def test_occasion_context_stays_in_refined_range(archive):
    q = "去年圣诞前后聊了什么"
    p = resolve_query_time(q, today=TODAY)
    provider = AsyncMock(side_effect=[
        response(call("get_summary", dict(start="2025-12-24", end="2025-12-31"))),
        response(call("get_context", dict(db_id=-3), "2")), response()])
    assert run(provider, q, period=p) == "answer"
    context = provider.await_args.kwargs["messages"][-1]["content"]
    assert "beta" in context and "Alpha" not in context


def test_quoted_record_denial_is_valid(archive):
    with sqlite3.connect(archive) as conn:
        conn.execute("INSERT INTO messages(chat_id,username,content) VALUES(-1,'Ann','没有消息')")
    text = json.dumps({"reply_content": "Ann 说过「没有消息」。"}, ensure_ascii=False)
    provider = AsyncMock(side_effect=[response(call("search_messages", {"keywords": ["没有消息"]})), response(text=text)])
    assert run(provider, "谁说过没有消息") == text
    assert not agent._denies_coverage("没有找到关于电影的相关消息")
    assert agent._denies_coverage("当天没有记录呢")
