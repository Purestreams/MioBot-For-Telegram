import asyncio
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import main
from app import agent, agent_tools, database, history_summary, reply2message
from app.long_memory import asks_self_profile, wants_history
from test.test_main_group_reply import _FakeMessage, _FakeUpdate, _FakeUser

FIRST = "what do you know about me?"
SECOND = "like give me a full dive into my profile based on all my messages"


def answer(text):
    return SimpleNamespace(tool_calls=[], content=json.dumps({"reply_content": text, "support_level": "normal"}))


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "group.db"
    monkeypatch.setenv("DB_FILE", str(path))
    monkeypatch.setenv("AGENT_ENABLED", "1")
    database.init_db()
    with closing(sqlite3.connect(path)) as cx, cx:
        cx.executemany("""INSERT INTO messages(id,chat_id,username,telegram_user_key,telegram_message_id,
            content,timestamp) VALUES(?,?,?,?,?,?,'2025-12-01 12:00:00')""", [
            (-4, 1, "old nick", "tg_user:999", 5, "I play chess"),
            (1, 1, "tester", "tg_user:999", 6, "我喜欢烘焙"),
            (2, 1, "tester", "tg_user:12", 7, "OTHER MEMBER"),
            (3, 2, "tester", "tg_user:999", 8, "OTHER GROUP"),
            (4, 1, "tester", "tg_user:999", 9, "CURRENT QUESTION"),
        ])
        cx.execute("INSERT INTO history_summary_cache VALUES(1,'2025-12-01','key','model',1,'GROUP CACHE','')")
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", lambda *a, **kw: None)
    monkeypatch.setattr(main, "add_message", AsyncMock(return_value=4))
    return path


@pytest.mark.parametrize("q", [FIRST, SECOND, "小小宫，分析一下我的群聊消息", "用英文回答，你对我了解多少？"])
def test_intent(q):
    assert asks_self_profile(q) and wants_history(q)


@pytest.mark.parametrize("q", ['Translate "what do you know about me?"', "Give me a profile of Mike",
                                "what do you know about music?", "分析一下我的电脑配置"])
def test_not_a_profile(q):
    assert not asks_self_profile(q)


@pytest.mark.parametrize("q", [FIRST, SECOND])
def test_actual_english_questions(store, monkeypatch, q):
    update = _FakeUpdate()
    update.message = _FakeMessage(q, 9)
    update.message.from_user = update.effective_user
    parent = _FakeMessage("中文回复 OTHER MEMBER", 7)
    parent.from_user = _FakeUser("旧消息", is_bot=True, username=main.TELEGRAM_BOT_USERNAME)
    update.message.reply_to_message = parent
    monkeypatch.setattr(main, "_is_reply_to_this_bot", lambda *a, **kw: True)
    monkeypatch.setattr(main, "get_prompt_context_parts", AsyncMock(side_effect=AssertionError))
    monkeypatch.setattr(main, "_load_group_reply_memory_context", AsyncMock(side_effect=AssertionError))
    complete = AsyncMock(side_effect=[answer("我没有长期记忆"), answer("You enjoy chess and baking.")])
    monkeypatch.setattr(reply2message, "chat_completion", complete)
    asyncio.run(main._handle_group_ai_reply_pipeline(update, q))
    assert update.message.replies == ["You enjoy chess and baking."]
    assert complete.await_count == 2
    for call in complete.await_args_list:
        assert "tools" not in call.kwargs
        text = str(call.kwargs["messages"])
        assert "I play chess" in text and "烘焙" in text and "in English" in text
        assert not any(s in text for s in ("OTHER MEMBER", "OTHER GROUP", "CURRENT QUESTION", "GROUP CACHE"))


def test_long_personal_summary_is_not_shared(store, monkeypatch):
    observed = []
    async def summarize(text, limit, prompt):
        assert prompt == history_summary.PROFILE_PROMPT
        observed.append(text)
        return "The author plays chess."
    monkeypatch.setattr(history_summary, "_summarize", summarize)
    with closing(sqlite3.connect(store)) as cx, cx:
        cx.execute("UPDATE messages SET content=content||? WHERE id=-4", ("X"*90000,))
    scope = agent_tools.Scope(1, 4, 9, author_key="tg_user:999")
    data = asyncio.run(history_summary.recap(scope, "2025-12-01", "2025-12-07"))
    assert data["kind"] == "summary" and data["source_count"] == 2
    assert len(observed) > 1 and "".join(observed).count("X") == 90000
    assert "OTHER" not in str(observed)
    with closing(sqlite3.connect(store)) as cx:
        assert not cx.execute("SELECT * FROM history_summary_cache").fetchall()
    with pytest.raises(ValueError):
        asyncio.run(agent_tools.execute(scope, "get_context", {"db_id": 2}))


def test_no_evidence_does_not_fall_back_to_group(store):
    complete = AsyncMock()
    ctx = agent.AgentContext(agent_tools.Scope(1, None, author_key="tg_user:777"), FIRST, True)
    assert asyncio.run(agent.run(ctx, [{"role":"user", "content":FIRST}], complete)) == agent.NO_EVIDENCE_EN
    complete.assert_not_awaited()


@pytest.mark.parametrize("q,language", [(FIRST, "en"), ("小小宫 what is new?", "en"),
        ("Please answer in Chinese. What do you know about me?", "zh"), ("请用英语回答，我是谁", "en"),
        ("Can you explain “群聊”?", "en"), ("用日语回答我", None)])
def test_language(q, language):
    assert agent.reply_language(q) == language


@pytest.mark.parametrize("bad", ["我当然可以帮你查记录", "I can't access earlier messages.",
                                  "I have no long-term memory.", "我沒有長期的個人檔案記憶"])
def test_normal_chat_correction(bad):
    complete = AsyncMock(side_effect=[answer(bad), answer("I can check that for you.")])
    ctx = agent.AgentContext(agent_tools.Scope(1, None), "Can you check?")
    result = asyncio.run(agent.run(ctx, [{"role":"user", "content":"Can you check?"}], complete))
    assert json.loads(result)["reply_content"] == "I can check that for you."
