import asyncio
from types import SimpleNamespace

import pytest
from telegram.error import BadRequest

from app.main_helpers import _safe_edit_message_text


class _FakeEditableMessage:
    def __init__(self, *, raise_bad_request=False):
        self.edits = []
        self.deleted = False
        self._raise_bad_request = raise_bad_request

    async def edit_text(self, text):
        if self._raise_bad_request:
            raise BadRequest("Message is not modified")
        self.edits.append(text)


def test_safe_edit_applies_text_normally():
    message = _FakeEditableMessage()

    asyncio.run(_safe_edit_message_text(message, "new status"))

    assert message.edits == ["new status"]


def test_safe_edit_swallows_bad_request():
    message = _FakeEditableMessage(raise_bad_request=True)

    # Must not raise: Telegram rejects no-op edits with BadRequest.
    asyncio.run(_safe_edit_message_text(message, "same status"))

    assert message.edits == []


def test_safe_edit_propagates_unrelated_bad_request():
    class _TooLongMessage:
        async def edit_text(self, text):
            raise BadRequest("Message is too long")

    with pytest.raises(BadRequest):
        asyncio.run(_safe_edit_message_text(_TooLongMessage(), "status"))


def test_safe_edit_skips_missing_message():
    asyncio.run(_safe_edit_message_text(None, "status"))


def test_safe_edit_propagates_other_errors():
    class _ExplodingMessage:
        async def edit_text(self, text):
            raise RuntimeError("network down")

    with pytest.raises(RuntimeError):
        asyncio.run(_safe_edit_message_text(_ExplodingMessage(), "status"))
