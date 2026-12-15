import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import main
import pytest
from app.reply2message import GeneratedGroupReply


@pytest.fixture(autouse=True)
def _isolate_group_reply_runtime(monkeypatch):
    async def no_global_memory(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "get_global_memory_context", no_global_memory)
    main._AMBIENT_LAST_REPLY_AT.clear()
    main._STICKER_REPLY_EVENTS.clear()
    main._SUPPORT_STATES.clear()


def test_support_state_is_user_scoped_and_expires(monkeypatch):
    main._SUPPORT_STATES.clear()
    monkeypatch.setattr(main.time, "monotonic", lambda: 100.0)
    main._SUPPORT_STATES[(7, "tg_user:1")] = main._SupportState(expires_at=110.0)

    assert main._support_state_for(7, "tg_user:1") is not None
    assert main._support_state_for(7, "tg_user:2") is None

    monkeypatch.setattr(main.time, "monotonic", lambda: 111.0)
    assert main._support_state_for(7, "tg_user:1") is None


def test_sticker_ratio_gate_limits_recent_reply_share():
    main._STICKER_REPLY_EVENTS.clear()
    main._record_reply_event(7, used_sticker=True)
    assert main._sticker_ratio_allows(7) is False
    for _ in range(3):
        main._record_reply_event(7, used_sticker=False)
    assert main._sticker_ratio_allows(7) is False
    main._record_reply_event(7, used_sticker=False)
    assert main._sticker_ratio_allows(7) is True


class _FakeMessage:
    def __init__(self, text="", message_id=1):
        self.replies = []
        self.sticker_replies = []
        self.reply_to_message: Optional[Any] = None
        self.text = text
        self.caption = None
        self.photo = None
        self.sticker = None
        self.from_user: Optional[Any] = None
        self.message_id = message_id

    async def reply_text(self, text):
        self.replies.append(text)
        return SimpleNamespace(message_id=self.message_id + 1000)

    async def reply_sticker(self, sticker, **kwargs):
        self.sticker_replies.append(sticker)
        return SimpleNamespace(message_id=self.message_id + 2000)


class _FakeChat:
    def __init__(self, chat_id=1):
        self.id = chat_id
        self.type = "group"


class _FakeUser:
    def __init__(self, name="tester", is_bot=False, username=None, user_id=999):
        self.full_name = name
        self.is_bot = is_bot
        self.username = username
        self.id = user_id


class _FakeUpdate:
    def __init__(self):
        self.message = _FakeMessage()
        self.effective_chat = _FakeChat()
        self.effective_user = _FakeUser()


def test_group_reply_pipeline_calls_rag_and_replies(monkeypatch):
    monkeypatch.setenv("AGENT_ENABLED", "0")  # legacy fallback contract
    update = _FakeUpdate()

    calls = {"add": 0, "context": [], "probe": 0, "generate": 0}
    captured = {"add_kwargs": []}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        calls["add"] += 1
        captured["add_kwargs"].append(kwargs)

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        calls["context"].append(query)
        return ["[t] user: hello"], ["[t] user: cats and fish"]

    async def fake_should_activate_reply(**kwargs):
        calls["probe"] += 1
        return True

    async def fake_generate_group_reply(**kwargs):
        calls["generate"] += 1
        assert any("user_personal_memory:" in line for line in (kwargs.get("additional_context") or []))
        return "nya~"

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        assert telegram_user_key == "tg_user:999"
        return "likes short answers"

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "should_activate_reply", fake_should_activate_reply)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)

    update_any: Any = update
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "hello cats"))

    assert calls["add"] == 2
    assert calls["context"] == ["", "hello cats | tester @[999]"]
    assert calls["probe"] == 1
    assert calls["generate"] == 1
    assert update.message.replies == ["nya~"]
    assert captured["add_kwargs"][0]["telegram_user_key"] == "tg_user:999"


def test_group_reply_pipeline_includes_reply_relation_context(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="A replying to B", message_id=101)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)

    parent = _FakeMessage(text="Message B content", message_id=55)
    parent.from_user = _FakeUser(name="UserB", is_bot=False, username="user_b", user_id=20202)
    update.message.reply_to_message = parent

    captured = {"added": [], "additional_context": None}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        captured["added"].append(content)

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        return ["[t] user: hello"], []

    async def fake_should_activate_reply(**kwargs):
        return True

    async def fake_generate_group_reply(**kwargs):
        captured["additional_context"] = kwargs.get("additional_context")
        return None

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        return "prefers direct answers"

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "should_activate_reply", fake_should_activate_reply)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)

    update_any: Any = update
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "A replying to B"))

    assert captured["added"]
    assert captured["added"][0] == "A replying to B"
    assert captured["additional_context"] is not None
    assert any("message_relation" in line for line in captured["additional_context"])
    assert any(
        "user_reply_relation: UserA @user_a replies to UserB @user_b" in line
        for line in captured["additional_context"]
    )
    assert any("message_reply_relation: message 101 replies to message 55" in line for line in captured["additional_context"])
    assert any("replied_to_author: UserB @user_b" in line for line in captured["additional_context"])
    assert any("replied_to_content: Message B content" in line for line in captured["additional_context"])
    assert any("user_personal_memory:" in line for line in captured["additional_context"])


def test_group_reply_pipeline_uses_probe_memory_focus(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="A asks about B", message_id=102)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user

    parent = _FakeMessage(text="B project context", message_id=55)
    parent.from_user = _FakeUser(name="UserB", is_bot=False, username="user_b", user_id=20202)
    update.message.reply_to_message = parent

    captured = {"memory_keys": [], "additional_context": []}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        return None

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        return ["[t] UserA @user_a: A asks about B"], []

    async def fake_should_activate_reply(**kwargs):
        assert any(subject["key"] == "replied_to_author" for subject in kwargs["available_memory_subjects"])
        return main.ReplyActivationDecision(
            should_reply=True,
            reason="asks about replied author",
            reply_target="sender",
            memory_focus=["replied_to_author"],
            conversation_intent="answer_question",
            rag_query_hint="B project context",
        )

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        captured["memory_keys"].append(telegram_user_key)
        assert kwargs["query_text"]
        return f"memory for {telegram_user_key}"

    async def fake_get_global_memory_context(chat_id, **kwargs):
        assert chat_id == update.effective_chat.id
        return "global_memory:\n- [style] keep it short"

    async def fake_generate_group_reply(**kwargs):
        captured["additional_context"] = kwargs.get("additional_context") or []
        return "看 B 的记忆来回"

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "should_activate_reply", fake_should_activate_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "get_global_memory_context", fake_get_global_memory_context)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)

    update_any: Any = update
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "A asks about B"))

    assert captured["memory_keys"] == ["tg_user:20202"]
    assert any(line.startswith("global_memory:") for line in captured["additional_context"])
    assert any(line.startswith("user_personal_memory: subject=replied_to_author") for line in captured["additional_context"])
    assert any(line == "reply_target: sender" for line in captured["additional_context"])
    assert update.message.replies == ["看 B 的记忆来回"]


def test_group_reply_pipeline_stops_after_negative_probe(monkeypatch):
    update = _FakeUpdate()

    calls = {"add": 0, "context": [], "probe": 0, "generate": 0}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        calls["add"] += 1

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        calls["context"].append(query)
        return ["[t] user: hello"], []

    async def fake_should_activate_reply(**kwargs):
        calls["probe"] += 1
        return False

    async def fake_generate_group_reply(**kwargs):
        calls["generate"] += 1
        return "should not happen"

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        return None

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "should_activate_reply", fake_should_activate_reply)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)

    update_any: Any = update
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "hello cats"))

    assert calls["add"] == 1
    assert calls["context"] == [""]
    assert calls["probe"] == 1
    assert calls["generate"] == 0
    assert update.message.replies == []


def test_group_reply_pipeline_direct_mention_bypasses_probe(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="mioo look here", message_id=77)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user

    calls = {"probe": 0, "generate": 0, "context": []}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        return None

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        calls["context"].append(query)
        return ["[t] user: hello"], ["[t] user: mioo look here"]

    async def fake_should_activate_reply(**kwargs):
        calls["probe"] += 1
        return True

    async def fake_generate_group_reply(**kwargs):
        calls["generate"] += 1
        assert kwargs["is_mentioned"] is True
        assert kwargs["runtime_state"] is not None
        assert any("trigger_type: alias_mention" in line for line in kwargs["runtime_state"])
        assert any("user_personal_memory:" in line for line in (kwargs.get("additional_context") or []))
        return "在呢"

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        return "often pings Mioo directly"

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "should_activate_reply", fake_should_activate_reply)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)

    update_any: Any = update
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "mioo look here"))

    assert calls["probe"] == 0
    assert calls["generate"] == 1
    assert calls["context"] == [""]
    assert update.message.replies == ["在呢"]


def test_group_reply_pipeline_uses_cached_memory_and_schedules_refresh(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="mioo help", message_id=88)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user

    captured = {"additional_context": [], "probe": 0, "generate": 0, "scheduled": None}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        return 1

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        return ["[t] UserA @user_a: mioo help"], []

    async def fake_should_activate_reply(**kwargs):
        captured["probe"] += 1
        return True

    async def fake_generate_group_reply(**kwargs):
        captured["generate"] += 1
        captured["additional_context"] = kwargs.get("additional_context") or []
        return "来了"

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        assert telegram_user_key == "tg_user:10101"
        assert kwargs["chat_id"] == update.effective_chat.id
        return "structured_facts:\n- [preference] likes direct fixes"

    def fake_schedule_personal_memory_refresh(context, chat_id, telegram_user_key, *, include_today):
        captured["scheduled"] = (context, chat_id, telegram_user_key, include_today)

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "should_activate_reply", fake_should_activate_reply)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)

    update_any: Any = update
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "mioo help"))

    assert captured["probe"] == 0
    assert captured["generate"] == 1
    assert any("user_personal_memory:" in line for line in captured["additional_context"])
    assert captured["scheduled"] == (None, update.effective_chat.id, "tg_user:10101", False)
    assert update.message.replies == ["来了"]


def test_group_reply_pipeline_skips_bot_senders(monkeypatch):
    update = _FakeUpdate()
    bot_user = _FakeUser(name="RelayBot", is_bot=True, username="relay_bot", user_id=4242)
    update.message.from_user = bot_user
    update.effective_user = bot_user

    async def fail_add_message(*args, **kwargs):
        raise AssertionError("bot sender should be ignored before writing history")

    async def fail_get_personal_memory_context(*args, **kwargs):
        raise AssertionError("bot sender should not load personal memory")

    async def fail_should_activate_reply(*args, **kwargs):
        raise AssertionError("bot sender should not trigger the reply probe")

    async def fail_generate_group_reply(*args, **kwargs):
        raise AssertionError("bot sender should never generate a reply")

    monkeypatch.setattr(main, "add_message", fail_add_message)
    monkeypatch.setattr(main, "get_personal_memory_context", fail_get_personal_memory_context)
    monkeypatch.setattr(main, "should_activate_reply", fail_should_activate_reply)
    monkeypatch.setattr(main, "generate_group_reply", fail_generate_group_reply)

    update_any: Any = update
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "status update"))

    assert update.message.replies == []


def test_group_reply_pipeline_reply_to_bot_is_case_insensitive(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="what do you think", message_id=91)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user
    update.message.reply_to_message = _FakeMessage(text="prior bot reply", message_id=90)
    update.message.reply_to_message.from_user = _FakeUser(name="Mioo", is_bot=True, username="MioBot", user_id=777)

    calls = {"probe": 0, "generate": 0}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        return None

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        return ["[t] user: hello"], ["[t] mio: prior bot reply"]

    async def fail_should_activate_reply(**kwargs):
        calls["probe"] += 1
        raise AssertionError("reply-to-bot should bypass the reply probe")

    async def fake_generate_group_reply(**kwargs):
        calls["generate"] += 1
        assert kwargs["is_reply_to_bot"] is True
        assert any("trigger_type: reply_to_bot" in line for line in (kwargs.get("runtime_state") or []))
        return "在"

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        return None

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "TELEGRAM_BOT_USERNAME", "miobot")
    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "should_activate_reply", fail_should_activate_reply)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)

    update_any: Any = update
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "what do you think"))

    assert calls == {"probe": 0, "generate": 1}
    assert update.message.replies == ["在"]


def test_handle_sticker_for_group_ai_reply_uses_cached_description(monkeypatch):
    update = _FakeUpdate()
    update.message.sticker = SimpleNamespace(
        file_unique_id="sticker-1",
        file_id="file-1",
        emoji="🙂",
        set_name="mio_pack",
        is_animated=False,
        is_video=False,
        thumbnail=None,
    )
    captured = {}

    async def fake_get_sticker_text(file_unique_id):
        assert file_unique_id == "sticker-1"
        return "smiling cat waving"

    async def fake_pipeline(update_arg, message_text, *, additional_context=None, context=None):
        captured["message_text"] = message_text
        captured["additional_context"] = additional_context

    monkeypatch.setattr(main, "get_sticker_text", fake_get_sticker_text)
    monkeypatch.setattr(main, "_handle_group_ai_reply_pipeline", fake_pipeline)

    update_any: Any = update
    context_any: Any = SimpleNamespace(bot=None)
    asyncio.run(main.handle_sticker_for_group_ai_reply(update_any, context_any))

    assert captured["message_text"] == "sticker: smiling cat waving"
    assert any("input_type: sticker" in line for line in captured["additional_context"])
    assert any("sticker_cached: true" in line for line in captured["additional_context"])


def test_handle_sticker_for_group_ai_reply_reads_and_caches_new_sticker(monkeypatch, tmp_path):
    update = _FakeUpdate()
    update.message.sticker = SimpleNamespace(
        file_unique_id="sticker-2",
        file_id="file-2",
        emoji="😾",
        set_name="mio_pack",
        is_animated=False,
        is_video=False,
        thumbnail=None,
    )

    cached = {"upsert": None, "message_text": None, "context": None, "downloaded": None}
    sticker_path = tmp_path / "sticker.webp"

    class _FakeTelegramFile:
        async def download_to_drive(self, custom_path):
            Path(custom_path).write_bytes(b"img")
            cached["downloaded"] = custom_path
            return custom_path

    class _FakeBot:
        async def get_file(self, file_id):
            assert file_id == "file-2"
            return _FakeTelegramFile()

    async def fake_get_sticker_text(file_unique_id):
        assert file_unique_id == "sticker-2"
        return None

    async def fake_upsert_sticker_text(file_unique_id, **kwargs):
        cached["upsert"] = {"file_unique_id": file_unique_id, **kwargs}

    async def fake_sticker_to_understanding(image_path, *, emoji=None, set_name=None, model=None):
        assert Path(image_path).exists()
        assert emoji == "😾"
        assert set_name == "mio_pack"
        return SimpleNamespace(
            description="angry cat glaring",
            tags=["angry", "cat"],
            mood="angry",
            safe_for_reply=True,
        )

    async def fake_pipeline(update_arg, message_text, *, additional_context=None, context=None):
        cached["message_text"] = message_text
        cached["context"] = additional_context

    monkeypatch.setattr(main, "get_sticker_text", fake_get_sticker_text)
    monkeypatch.setattr(main, "upsert_sticker_text", fake_upsert_sticker_text)
    monkeypatch.setattr(main, "sticker_to_understanding", fake_sticker_to_understanding)
    monkeypatch.setattr(main, "_handle_group_ai_reply_pipeline", fake_pipeline)
    monkeypatch.setattr(main, "_build_output_path", lambda prefix, message_id, extension="jpg": str(sticker_path))

    update_any: Any = update
    context_any: Any = SimpleNamespace(bot=_FakeBot())
    asyncio.run(main.handle_sticker_for_group_ai_reply(update_any, context_any))

    assert cached["message_text"] == "sticker: angry cat glaring"
    assert cached["upsert"] is not None
    assert cached["upsert"]["description"] == "angry cat glaring"
    assert cached["upsert"]["description_source"] == "sticker_file"
    assert cached["upsert"]["tags"] == ["angry", "cat"]
    assert cached["upsert"]["mood"] == "angry"
    assert cached["upsert"]["safe_for_reply"] is True
    assert any("sticker_cached: false" in line for line in cached["context"])
    assert any("sticker_tags: angry, cat" in line for line in cached["context"])
    assert any("sticker_mood: angry" in line for line in cached["context"])
    assert not sticker_path.exists()


def test_group_reply_pipeline_can_attach_selected_sticker(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="mioo 哈哈", message_id=500)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user

    captured = {"added": [], "sticker_query": None, "sticker_candidates": None}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        captured["added"].append({"username": username, "content": content, **kwargs})

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        return ["[t] UserA @user_a: mioo 哈哈"], []

    async def fake_generate_group_reply(**kwargs):
        return "笑死"

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        return None

    async def fake_find_sticker_reply_candidates(query_text, *, limit=12):
        captured["sticker_query"] = query_text
        return [
            SimpleNamespace(
                file_unique_id="sticker-laugh",
                file_id="file-laugh",
                emoji="😂",
                set_name="mio_pack",
                description="laughing reaction with big smile",
                description_source="sticker_file",
                is_animated=False,
                is_video=False,
            )
        ]

    async def fake_choose_reply_sticker(**kwargs):
        captured["sticker_candidates"] = kwargs["sticker_candidates"]
        return SimpleNamespace(file_unique_id="sticker-laugh", send_text=True)

    async def fake_record_sticker_reply_usage(file_unique_id):
        assert file_unique_id == "sticker-laugh"

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "find_sticker_reply_candidates", fake_find_sticker_reply_candidates)
    monkeypatch.setattr(main, "choose_reply_sticker", fake_choose_reply_sticker)
    monkeypatch.setattr(main, "record_sticker_reply_usage", fake_record_sticker_reply_usage)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)
    monkeypatch.setattr(main, "_sticker_reply_enabled", lambda: True)
    monkeypatch.setattr(main, "_sticker_reply_candidate_limit", lambda: 5)

    update_any: Any = update
    context_any: Any = SimpleNamespace(bot=SimpleNamespace(id=777))
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "mioo 哈哈", context=context_any))

    assert update.message.replies == ["笑死"]
    assert update.message.sticker_replies == ["file-laugh"]
    assert "mioo 哈哈" in captured["sticker_query"]
    assert captured["sticker_candidates"][0]["file_unique_id"] == "sticker-laugh"
    assert [item["content"] for item in captured["added"]] == [
        "mioo 哈哈",
        "笑死",
        "sticker reply: laughing reaction with big smile",
    ]


def test_group_reply_pipeline_can_send_sticker_without_text(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="mioo 发个表情", message_id=600)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user

    captured = {"added": []}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        captured["added"].append({"username": username, "content": content, **kwargs})

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        return ["[t] UserA @user_a: mioo 发个表情"], []

    async def fake_generate_group_reply(**kwargs):
        return "给你一个"

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        return None

    async def fake_find_sticker_reply_candidates(query_text, *, limit=12):
        return [
            SimpleNamespace(
                file_unique_id="sticker-wave",
                file_id="file-wave",
                emoji="👋",
                set_name="mio_pack",
                description="playful waving sticker",
                description_source="sticker_file",
                is_animated=False,
                is_video=False,
            )
        ]

    async def fake_choose_reply_sticker(**kwargs):
        return SimpleNamespace(file_unique_id="sticker-wave", send_text=False)

    async def fake_record_sticker_reply_usage(file_unique_id):
        assert file_unique_id == "sticker-wave"

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "find_sticker_reply_candidates", fake_find_sticker_reply_candidates)
    monkeypatch.setattr(main, "choose_reply_sticker", fake_choose_reply_sticker)
    monkeypatch.setattr(main, "record_sticker_reply_usage", fake_record_sticker_reply_usage)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)
    monkeypatch.setattr(main, "_sticker_reply_enabled", lambda: True)
    monkeypatch.setattr(main, "_sticker_reply_candidate_limit", lambda: 5)

    update_any: Any = update
    context_any: Any = SimpleNamespace(bot=SimpleNamespace(id=777))
    asyncio.run(main._handle_group_ai_reply_pipeline(update_any, "mioo 发个表情", context=context_any))

    assert update.message.replies == []
    assert update.message.sticker_replies == ["file-wave"]
    assert [item["content"] for item in captured["added"]] == [
        "mioo 发个表情",
        "sticker reply: playful waving sticker",
    ]


def test_send_sticker_reply_still_succeeds_when_history_logging_fails(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="mioo 发个表情", message_id=700)

    async def fail_add_message(*args, **kwargs):
        raise RuntimeError("database unavailable")

    async def fake_record_sticker_reply_usage(file_unique_id):
        assert file_unique_id == "sticker-wave"

    monkeypatch.setattr(main, "add_message", fail_add_message)
    monkeypatch.setattr(main, "record_sticker_reply_usage", fake_record_sticker_reply_usage)

    selected = SimpleNamespace(
        file_unique_id="sticker-wave",
        file_id="file-wave",
        set_name="mio_pack",
        description="playful waving sticker",
    )

    update_any: Any = update
    result = asyncio.run(
        main._send_sticker_reply(
            update=update_any,
            chat_id=1,
            sender_display="UserA",
            selected=selected,
        )
    )

    assert result is True
    assert update.message.sticker_replies == ["file-wave"]


def _stub_group_reply_pipeline(monkeypatch, *, generate_return="在呢"):
    calls = {"probe": 0, "generate": 0, "context": []}

    async def fake_add_message(*, chat_id, username, content, **kwargs):
        return None

    async def fake_get_prompt_context_parts(chat_id, query, recent_n=None, retrieved_k=None, cache_anchor_n=0):
        calls["context"].append(query)
        return ["[t] user: hello"], []

    async def fake_should_activate_reply(**kwargs):
        calls["probe"] += 1
        return True

    async def fake_generate_group_reply(**kwargs):
        calls["generate"] += 1
        return generate_return

    async def fake_get_personal_memory_context(telegram_user_key, **kwargs):
        return None

    def fake_schedule_personal_memory_refresh(*args, **kwargs):
        return None

    monkeypatch.setattr(main, "add_message", fake_add_message)
    monkeypatch.setattr(main, "get_prompt_context_parts", fake_get_prompt_context_parts)
    monkeypatch.setattr(main, "should_activate_reply", fake_should_activate_reply)
    monkeypatch.setattr(main, "generate_group_reply", fake_generate_group_reply)
    monkeypatch.setattr(main, "get_personal_memory_context", fake_get_personal_memory_context)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", fake_schedule_personal_memory_refresh)
    monkeypatch.setattr(main, "_sticker_reply_enabled", lambda: False)
    return calls


def test_group_reply_pipeline_skips_other_bot_mentions(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="@other_helper_bot 出来", message_id=801)
    monkeypatch.setattr(main, "TELEGRAM_BOT_USERNAME", "MioooooooooBot")
    calls = _stub_group_reply_pipeline(monkeypatch)

    asyncio.run(main._handle_group_ai_reply_pipeline(update, "@other_helper_bot 出来"))

    assert calls["probe"] == 0
    assert calls["generate"] == 0
    assert update.message.replies == []


def test_group_reply_pipeline_stop_phrase_replies_and_ignores_keep_secret(monkeypatch):
    stop_update = _FakeUpdate()
    stop_update.message = _FakeMessage(text="小小宫闭嘴", message_id=802)
    stop_update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    stop_update.effective_user = stop_update.message.from_user
    stop_calls = _stub_group_reply_pipeline(monkeypatch)

    asyncio.run(main._handle_group_ai_reply_pipeline(stop_update, "小小宫闭嘴"))

    assert stop_calls["generate"] == 0
    assert stop_update.message.replies == [main.STOP_REPLY_TEXT]

    secret_update = _FakeUpdate()
    secret_update.message = _FakeMessage(text="小小宫不要说出去", message_id=803)
    secret_update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    secret_update.effective_user = secret_update.message.from_user
    secret_calls = _stub_group_reply_pipeline(monkeypatch)

    asyncio.run(main._handle_group_ai_reply_pipeline(secret_update, "小小宫不要说出去"))

    assert secret_calls["generate"] == 1
    assert secret_update.message.replies == ["在呢"]


def test_group_reply_pipeline_direct_history_query_enables_rag(monkeypatch):
    monkeypatch.setenv("AGENT_ENABLED", "0")  # legacy fallback contract
    update = _FakeUpdate()
    update.message = _FakeMessage(text="小小宫刚才说的链接是哪个", message_id=804)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user
    calls = _stub_group_reply_pipeline(monkeypatch)

    asyncio.run(main._handle_group_ai_reply_pipeline(update, "小小宫刚才说的链接是哪个"))

    assert calls["probe"] == 0
    assert calls["generate"] == 1
    assert calls["context"]
    assert calls["context"][-1] != ""


def test_group_reply_pipeline_ambient_cooldown_skips_followup(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="这段也太好笑了", message_id=805)
    context = SimpleNamespace(bot=SimpleNamespace(id=1), application=None)
    calls = _stub_group_reply_pipeline(monkeypatch)
    monkeypatch.setattr(main, "AMBIENT_REPLY_COOLDOWN_SECONDS", 180)
    main._AMBIENT_LAST_REPLY_AT[1] = main.time.monotonic()

    asyncio.run(main._handle_group_ai_reply_pipeline(update, "这段也太好笑了", context=context))

    assert calls["probe"] == 0
    assert calls["generate"] == 0
    assert update.message.replies == []


def test_group_reply_pipeline_clears_support_state_on_normal_reply(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="哈哈好好笑", message_id=806)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user
    main._SUPPORT_STATES[(1, "tg_user:10101")] = main._SupportState(
        expires_at=main.time.monotonic() + 600,
        followups_remaining=1,
    )
    _stub_group_reply_pipeline(
        monkeypatch,
        generate_return=GeneratedGroupReply(reply_content="哈哈", support_level="normal"),
    )

    asyncio.run(main._handle_group_ai_reply_pipeline(update, "哈哈好好笑"))

    assert main._support_state_for(1, "tg_user:10101") is None
    assert update.message.replies == ["哈哈"]


def test_group_reply_pipeline_caps_danger_followups(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="我现在还是很难受", message_id=807)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user
    main._SUPPORT_STATES[(1, "tg_user:10101")] = main._SupportState(
        expires_at=main.time.monotonic() + 600,
        followups_remaining=0,
    )
    _stub_group_reply_pipeline(
        monkeypatch,
        generate_return=GeneratedGroupReply(
            reply_content="听起来你现在很难受，先找身边信任的人陪着你。",
            support_level="explicit_current_danger",
        ),
    )

    asyncio.run(main._handle_group_ai_reply_pipeline(update, "我现在还是很难受"))

    assert update.message.replies == ["小小宫还在听着，你想说什么就说吧。"]


def test_group_reply_consumes_support_followup_only_after_successful_send(monkeypatch):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="谢谢你听我讲完这些", message_id=808)
    update.message.from_user = _FakeUser(name="UserA", is_bot=False, username="user_a", user_id=10101)
    update.effective_user = update.message.from_user
    state = main._SupportState(
        expires_at=main.time.monotonic() + 600,
        followups_remaining=1,
    )
    main._SUPPORT_STATES[(1, "tg_user:10101")] = state
    _stub_group_reply_pipeline(
        monkeypatch,
        generate_return=GeneratedGroupReply(
            reply_content="我在呢，继续说，我听着。",
            support_level="emotional",
        ),
    )

    async def failing_reply_text(text):
        raise RuntimeError("telegram unreachable")

    update.message.reply_text = failing_reply_text

    asyncio.run(main._handle_group_ai_reply_pipeline(update, "谢谢你听我讲完这些"))

    # The send failed, so the user's remaining follow-up budget must be intact.
    assert state.followups_remaining == 1
    assert main._support_state_for(1, "tg_user:10101") is state

    # Once the reply actually goes out, the follow-up count is consumed.
    async def working_reply_text(text):
        update.message.replies.append(text)
        return SimpleNamespace(message_id=9001)

    update.message.reply_text = working_reply_text

    asyncio.run(main._handle_group_ai_reply_pipeline(update, "谢谢你听我讲完这些"))

    assert state.followups_remaining == 0
    assert update.message.replies == ["我在呢，继续说，我听着。"]


@pytest.mark.parametrize("support_level", ["emotional", "explicit_current_danger", "normal"])
def test_sent_reply_updates_support_state_even_if_history_write_fails(monkeypatch, support_level):
    update = _FakeUpdate()
    update.message = _FakeMessage(text="谢谢你听我讲完这些", message_id=809)
    update.message.from_user = _FakeUser(name="UserA", username="user_a", user_id=10101)
    update.effective_user = update.message.from_user
    if support_level != "explicit_current_danger":
        main._SUPPORT_STATES[(1, "tg_user:10101")] = main._SupportState(
            expires_at=main.time.monotonic() + 600, followups_remaining=1,
        )
    _stub_group_reply_pipeline(
        monkeypatch,
        generate_return=GeneratedGroupReply(reply_content="我在听。", support_level=support_level),
    )
    failed_writes = []

    async def fail_bot_history(*, username, **kwargs):
        if username == main.BOT_HISTORY_USERNAME:
            failed_writes.append(username)
            raise RuntimeError("history database unavailable")

    monkeypatch.setattr(main, "add_message", fail_bot_history)

    asyncio.run(main._handle_group_ai_reply_pipeline(update, update.message.text))

    assert update.message.replies == ["我在听。"]
    assert failed_writes == [main.BOT_HISTORY_USERNAME]
    state = main._support_state_for(1, "tg_user:10101")
    if support_level == "normal":
        assert state is None
    else:
        assert state is not None
        assert state.followups_remaining == (1 if support_level == "explicit_current_danger" else 0)


@pytest.mark.parametrize("present", [False, True])
def test_archive_recap_uses_only_requested_group_period(tmp_path, monkeypatch, present):
    monkeypatch.setenv("AGENT_ENABLED", "0")  # legacy fallback contract
    import sqlite3
    from contextlib import closing
    from app import database

    path = str(tmp_path / "archive.db")
    monkeypatch.setenv("DB_FILE", path)
    database.init_db()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO messages(id,chat_id,username,content,timestamp) VALUES (-1,?,'u','old project','2025-12-10 11:00:00')",
                   (1 if present else 2,))
    update = _FakeUpdate()
    update.message.text = "小小宫帮我看看2025年12月群里在聊什么"
    async def add(**kwargs):
        return 22
    async def generate(**kwargs):
        assert present
        assert len(kwargs["message_history"]) == 1
        assert "old project" in "\n".join(kwargs["additional_context"])
        assert not kwargs["rag_related_messages"]
        return "recap"
    async def forbidden(*args, **kwargs):
        pytest.fail("recap must not draw on unrelated current context")
    monkeypatch.setattr(main, "add_message", add)
    monkeypatch.setattr(main, "_schedule_personal_memory_refresh", lambda *a, **k: None)
    monkeypatch.setattr(main, "_load_group_reply_memory_context", forbidden)
    monkeypatch.setattr(main, "get_prompt_context_parts", forbidden)
    monkeypatch.setattr(main, "generate_group_reply", generate)
    asyncio.run(main._handle_group_ai_reply_pipeline(update, update.message.text))
    assert len(update.message.replies) == 1
    assert ("recap" if present else "没有保存") in update.message.replies[0]
