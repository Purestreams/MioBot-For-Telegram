import asyncio
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import main
from app import ai_model, database, image2text


@pytest.fixture
def usage_db(monkeypatch, tmp_path):
    db_file = tmp_path / "usage.db"
    monkeypatch.setenv("DB_FILE", str(db_file))
    database.init_db()
    return db_file


def test_token_usage_rolling_boundaries_and_lifetime(usage_db):
    now = 2_000_000_000

    async def seed():
        assert await database.get_llm_token_usage(as_of=now) == dict.fromkeys(("5m", "1h", "7d", "30d", "all"), 0)
        for offset, count in ((0, 1), (300, 2), (301, 4), (3600, 8), (3601, 16),
                              (604800, 32), (604801, 64), (2592000, 128), (2592001, 256), (-1, 512)):
            await database.add_llm_token_usage(count, recorded_at=now - offset)

    asyncio.run(seed())
    database.init_db()  # A later startup must keep existing usage.

    assert asyncio.run(database.get_llm_token_usage(as_of=now)) == {
        "5m": 3, "1h": 15, "7d": 63, "30d": 255, "all": 511,
    }


@pytest.mark.parametrize("provider", [ai_model.LLMProvider.ARK, ai_model.LLMProvider.ZAN])
def test_chat_and_vision_record_provider_token_counts(usage_db, monkeypatch, tmp_path, provider):
    picture = tmp_path / "photo.jpg"
    picture.write_bytes(b"example image")
    settings = ai_model.LLMSettings(
        provider=provider,
        ark_endpoint="https://ark.example.test/chat/completions",
        ark_api_key="test-key",
        ark_model="ark-text",
        zan_endpoint="https://zan.example.test/chat/completions",
        zan_api_key="test-key",
        zan_model="zan-text",
    )
    monkeypatch.setattr(ai_model, "_settings", settings)
    monkeypatch.setenv("ARK_API_KEY", "test-key")
    monkeypatch.setenv("ARK_API_ENDPOINT", settings.ark_endpoint)
    responses = iter([
        {"choices": [{"message": {"content": "text"}}],
         "usage": {"total_tokens": 1_234_567, "prompt_tokens": 300, "completion_tokens": 17}},
        {"output_text": "image", "usage": {"input_tokens": 100, "output_tokens": 2}}
        if provider == ai_model.LLMProvider.ARK else
        {"choices": [{"message": {"content": "image"}}],
         "usage": {"prompt_tokens": 100, "completion_tokens": 2}},
        {"choices": [{"message": {"content": "no usage"}}], "usage": {"total_tokens": "invalid"}},
    ])

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def post(self, url, **kwargs):
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: next(responses))

    monkeypatch.setattr(ai_model.httpx, "AsyncClient", FakeClient)

    async def run():
        messages = [{"role": "user", "content": "hi"}]
        assert await ai_model.chat_completion_text(messages=messages) == "text"
        assert await image2text.image_to_text(str(picture)) == "image"
        assert await ai_model.chat_completion_text(messages=messages) == "no usage"
        assert await database.get_llm_token_usage() == dict.fromkeys(("5m", "1h", "7d", "30d", "all"), 1_234_669)

    asyncio.run(run())


def test_token_recording_failure_does_not_raise(monkeypatch, caplog):
    monkeypatch.setattr(ai_model, "add_llm_token_usage", AsyncMock(side_effect=sqlite3.OperationalError("locked")))

    asyncio.run(ai_model.record_response_token_usage({"usage": {"total_tokens": 10}}))

    assert "Could not record LLM token usage" in caplog.text


def test_tokens_command_formats_millions_and_requires_private_admin(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ADMIN_USER_IDS", "42")
    load_usage = AsyncMock(return_value={"5m": 1, "1h": 15_200, "7d": 1_250_000, "30d": 12_002_000, "all": 15_000_000})
    monkeypatch.setattr(main, "get_llm_token_usage", load_usage)

    def update(chat_type, user_id):
        return SimpleNamespace(
            message=SimpleNamespace(reply_text=AsyncMock()),
            effective_chat=SimpleNamespace(type=chat_type),
            effective_user=SimpleNamespace(id=user_id),
        )

    group, non_admin, admin = update("group", 42), update("private", 7), update("private", 42)
    for request in (group, non_admin, admin):
        asyncio.run(main.handle_token_usage(request, SimpleNamespace()))

    load_usage.assert_awaited_once()
    reply = admin.message.reply_text.await_args.args[0]
    assert reply.splitlines()[1:6] == ["5m: 0.000001M", "1h: 0.0152M", "7d: 1.25M", "30d: 12.002M", "all: 15M"]
    assert "are only available in a private chat" in group.message.reply_text.await_args.args[0]
    assert "not allowed" in non_admin.message.reply_text.await_args.args[0]
