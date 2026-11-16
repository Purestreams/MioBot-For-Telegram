"""Daily personal memory refresh for Telegram users."""

from __future__ import annotations

import ast
import asyncio
import datetime as dt
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional
from weakref import WeakValueDictionary

from app import long_memory
from app.ai_model import chat_completion_text
from app.database import (
    GlobalMemoryFactRow,
    MessageRow,
    UserMemoryCandidateRow,
    archive_user_memory_facts,
    get_global_memory_facts,
    get_user_memory,
    get_user_memory_candidate,
    get_user_memory_facts,
    get_user_messages_for_memory,
    list_user_memory_overviews,
    list_user_memory_candidates,
    mark_user_memory_candidates_status,
    update_user_memory_candidate_status,
    upsert_user_memory_candidate,
    upsert_user_memory_facts,
    upsert_user_memory,
)
from app.runtime_config import get_runtime_bool, get_runtime_int


logger = logging.getLogger(__name__)
MAX_SOURCE_MESSAGES = 200
MAX_CANDIDATES_FOR_REFRESH = 30


class _DailyMemoryRefreshQuota:
    """In-process per-day counter bounding LLM memory-refresh calls per user."""

    def __init__(self) -> None:
        self._dates: dict[str, dt.date] = {}
        self._counts: dict[str, int] = {}

    def reset(self) -> None:
        self._dates.clear()
        self._counts.clear()

    def try_acquire(self, telegram_user_key: str, *, limit: int, today: dt.date) -> bool:
        if limit <= 0:
            return False
        if self._dates.get(telegram_user_key) != today:
            self._dates[telegram_user_key] = today
            self._counts[telegram_user_key] = 0
        if self._counts[telegram_user_key] >= limit:
            return False
        self._counts[telegram_user_key] += 1
        return True


_MEMORY_REFRESH_QUOTA = _DailyMemoryRefreshQuota()
_MEMORY_REFRESH_LOCKS: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def _memory_refresh_daily_limit() -> int:
    return get_runtime_int("MEMORY_REFRESH_DAILY_LIMIT", 24)


@dataclass(frozen=True)
class MemoryRefreshPayload:
    memory_text: str
    facts: list[dict[str, Any]]
    archive_fact_ids: list[int]


@dataclass(frozen=True)
class MemoryTextAuditRow:
    telegram_user_key: str
    latest_display_name: str
    stored_length: int
    normalized_length: int
    issue_types: list[str]
    preview: str


def _personal_memory_context_max_chars() -> int:
    return get_runtime_int("PERSONAL_MEMORY_CONTEXT_MAX_CHARS", 1800)


def _personal_memory_candidate_facts() -> int:
    return get_runtime_int("PERSONAL_MEMORY_CANDIDATE_FACTS", 24)


def _global_memory_context_max_chars() -> int:
    return get_runtime_int("GLOBAL_MEMORY_CONTEXT_MAX_CHARS", 1000)


def _global_memory_candidate_facts() -> int:
    return get_runtime_int("GLOBAL_MEMORY_CANDIDATE_FACTS", 32)


def _memory_candidate_auto_refresh_count() -> int:
    return get_runtime_int("MEMORY_CANDIDATE_AUTO_REFRESH_COUNT", 3)


def _memory_candidate_extraction_enabled() -> bool:
    return get_runtime_bool("MEMORY_CANDIDATE_EXTRACTION_ENABLED", True)


def _yesterday_utc(today: Optional[dt.date] = None) -> dt.date:
    base = today or dt.datetime.now(dt.timezone.utc).date()
    return base - dt.timedelta(days=1)


def _format_messages_for_memory(rows: list[MessageRow]) -> str:
    grouped: dict[str, list[MessageRow]] = defaultdict(list)
    for row in rows:
        grouped[str(row.timestamp).split(" ", 1)[0]].append(row)

    blocks: list[str] = []
    for day in sorted(grouped):
        blocks.append(f"## {day}")
        for row in grouped[day]:
            blocks.append(f"[message_id:{row.id}] [{row.timestamp}] chat {row.chat_id} {row.username}: {row.content}")
    return "\n".join(blocks)


def _normalize_memory_text(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return "\n".join(lines).strip()


def _trim_text(text: str, *, max_chars: int) -> str:
    value = (text or "").strip()
    if max_chars <= 0 or len(value) <= max_chars:
        return value
    return value[: max_chars - 1].rstrip() + "…"


def _memory_selection_terms(*parts: Optional[str]) -> set[str]:
    text = " ".join(part or "" for part in parts).lower()
    terms: set[str] = set()
    for token in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text):
        if len(token) >= 2 or re.match(r"[\u4e00-\u9fff]", token):
            terms.add(token)
    return terms


def _fact_text_terms(fact) -> set[str]:
    return _memory_selection_terms(getattr(fact, "fact_type", ""), getattr(fact, "fact_text", ""))


def _intent_fact_type_priority(intent: Optional[str], preferred_fact_types: Optional[list[str]] = None) -> list[str]:
    preferred = [fact_type.strip().lower() for fact_type in (preferred_fact_types or []) if fact_type and fact_type.strip()]
    intent_key = (intent or "").strip().lower()
    intent_defaults = {
        "answer_question": ["project", "goal", "preference", "identity", "style", "relationship", "note"],
        "help_task": ["project", "goal", "style", "preference", "identity", "note"],
        "banter": ["relationship", "style", "preference", "identity", "note"],
        "acknowledge": ["relationship", "style", "preference", "note"],
        "clarify": ["project", "goal", "identity", "preference", "note"],
        "correct_misunderstanding": ["identity", "relationship", "project", "note"],
    }
    for fact_type in intent_defaults.get(intent_key, ["identity", "style", "preference", "project", "goal", "relationship", "note"]):
        if fact_type not in preferred:
            preferred.append(fact_type)
    return preferred


def _memory_fact_score(fact, *, query_terms: set[str], type_priority: list[str]) -> float:
    fact_type = str(getattr(fact, "fact_type", "note") or "note").lower()
    confidence = float(getattr(fact, "confidence", 0.0) or 0.0)
    fact_terms = _fact_text_terms(fact)
    overlap = len(query_terms & fact_terms) / max(len(query_terms), 1) if query_terms else 0.0
    type_rank = type_priority.index(fact_type) if fact_type in type_priority else len(type_priority)
    type_score = max(0.0, 1.0 - (type_rank / max(len(type_priority), 1)))
    evidence_count = len(getattr(fact, "evidence_message_ids", []) or [])
    evidence_score = min(evidence_count, 5) / 5
    recency_score = 1.0 if getattr(fact, "last_confirmed_at", None) else 0.0
    return (confidence * 0.35) + (overlap * 0.35) + (type_score * 0.15) + (recency_score * 0.10) + (evidence_score * 0.05)


def _select_memory_facts(
    facts,
    *,
    max_facts: int,
    query_text: Optional[str] = None,
    intent: Optional[str] = None,
    preferred_fact_types: Optional[list[str]] = None,
) -> list:
    if max_facts <= 0:
        return []

    type_priority = _intent_fact_type_priority(intent, preferred_fact_types)
    query_terms = _memory_selection_terms(query_text, intent)

    ranked = sorted(
        facts,
        key=lambda fact: (
            _memory_fact_score(fact, query_terms=query_terms, type_priority=type_priority),
            float(getattr(fact, "confidence", 0.0) or 0.0),
            int(getattr(fact, "id", 0) or 0),
        ),
        reverse=True,
    )

    selected: list = []
    selected_ids: set[int] = set()
    type_counts: dict[str, int] = {}

    for fact_type in type_priority[:4]:
        match = next(
            (
                fact
                for fact in ranked
                if int(getattr(fact, "id", 0) or 0) not in selected_ids
                and str(getattr(fact, "fact_type", "") or "").lower() == fact_type
            ),
            None,
        )
        if match is None:
            continue
        selected.append(match)
        selected_ids.add(int(getattr(match, "id", 0) or 0))
        type_counts[fact_type] = type_counts.get(fact_type, 0) + 1
        if len(selected) >= max_facts:
            return selected

    for fact in ranked:
        fact_id = int(getattr(fact, "id", 0) or 0)
        if fact_id in selected_ids:
            continue
        fact_type = str(getattr(fact, "fact_type", "note") or "note").lower()
        if type_counts.get(fact_type, 0) >= 2 and len(ranked) - len(selected) > max_facts - len(selected):
            continue
        selected.append(fact)
        selected_ids.add(fact_id)
        type_counts[fact_type] = type_counts.get(fact_type, 0) + 1
        if len(selected) >= max_facts:
            break

    return selected


def _format_context_facts(facts) -> list[str]:
    return [f"- [{fact.fact_type}] {fact.fact_text}" for fact in facts]


_INSTRUCTIONAL_MEMORY_RE = re.compile(
    r"(?:future similar (?:replies|interactions|distress)|future (?:replies|interactions)|"
    r"prioritize immediate safety|require immediate safety|"
    r"危机支持|危機支援|安全评估|安全評估|"
    r"(?:未来|以后|以後).{0,12}(?:必须|应当|應當).{0,16}(?:回复|回應|回应|处理|處理))",
    flags=re.IGNORECASE,
)


def _sanitize_memory_lines(lines: list[str]) -> list[str]:
    kept = [line for line in lines if not _INSTRUCTIONAL_MEMORY_RE.search(line)]
    removed = len(lines) - len(kept)
    if removed:
        logger.info("Filtered %s directive-like memory line(s) from prompt context", removed)
    return kept


def _format_facts_for_prompt(facts) -> str:
    if not facts:
        return "(empty)"
    return "\n".join(
        f"- #{fact.id} [{fact.fact_type}] {fact.fact_text} "
        f"(confidence={fact.confidence:.2f}, evidence={fact.evidence_message_ids})"
        for fact in facts
    )


def _format_candidates_for_prompt(candidates: list[UserMemoryCandidateRow]) -> str:
    if not candidates:
        return "(empty)"
    return "\n".join(
        f"- candidate #{candidate.id} [{candidate.priority}/{candidate.fact_type}] {candidate.fact_text} "
        f"(confidence={candidate.confidence:.2f}, evidence={candidate.evidence_message_ids})"
        for candidate in candidates
    )


def _has_memory_content(current, facts) -> bool:
    return bool((current and current.memory_text.strip()) or facts)


def _build_memory_messages(
    *,
    display_name: str,
    existing_memory: str,
    existing_facts: str,
    pending_candidates: str,
    source_messages: str,
    target_end_date: str,
) -> list[dict[str, str]]:
    system_prompt = (
        "You maintain a concise long-term personal memory for one Telegram user.\n"
        "Update the memory using the provided historical memory, structured facts, pending candidates, and source messages.\n"
        "Focus on stable preferences, repeated interests, ongoing projects, habits, tone, social context, and recurring facts that help future replies.\n"
        "Do not include one-off trivial chatter unless it reveals a durable preference or a continuing thread.\n"
        "Never store instructions about how the bot should respond in the future.\n"
        "Do not store one-time crisis-handling procedures, emergency escalation advice, police or ambulance guidance, hotlines, or phone numbers.\n"
        "Facts must describe the user, not prescribe actions for an assistant.\n"
        "Return valid JSON only with keys memory_text, facts, and archive_fact_ids.\n"
        "memory_text must be 4 to 8 short plain-text lines, one durable memory per line.\n"
        "facts must be a list of atomic facts with keys type, text, confidence, and evidence_message_ids.\n"
        "archive_fact_ids must list old fact ids to deactivate when a pending candidate or source message contradicts or replaces them.\n"
        "Allowed fact types: preference, project, style, identity, relationship, goal, note.\n"
        "Use message ids from [message_id:N] markers as evidence_message_ids.\n"
        "Prefer updating/archiving stale facts over keeping contradictory memories active.\n"
        "If there is not enough durable information, keep memory_text sparse and facts empty instead of inventing facts."
    )
    user_prompt = (
        "Existing memory:\n"
        f"{existing_memory or '(empty)'}\n\n"
        "Existing structured facts:\n"
        f"{existing_facts}\n\n"
        "Pending memory candidates:\n"
        f"{pending_candidates}\n\n"
        "New source messages to fold in:\n"
        f"{source_messages or '(empty)'}\n\n"
        "Update metadata:\n"
        f"User display name: {display_name}\n"
        f"Update coverage end date (UTC): {target_end_date}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _strip_markdown_code_fence(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    body = lines[1:]
    if body and body[-1].strip().startswith("```"):
        body = body[:-1]
    return "\n".join(body).strip()


def _extract_first_json_object(text: str) -> Optional[str]:
    in_string = False
    escape = False
    depth = 0
    start = -1

    for index, char in enumerate(text):
        if start == -1:
            if char == "{":
                start = index
                depth = 1
            continue

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _extract_first_json_array(text: str) -> Optional[str]:
    in_string = False
    escape = False
    depth = 0
    start = -1

    for index, char in enumerate(text):
        if start == -1:
            if char == "[":
                start = index
                depth = 1
            continue

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _coerce_memory_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, dict):
        return _coerce_memory_text(value.get("memory_text") or value.get("summary") or "")

    if isinstance(value, (list, tuple)):
        lines: list[str] = []
        for item in value:
            normalized = _coerce_memory_text(item)
            if normalized:
                lines.extend(normalized.splitlines())
        return _normalize_memory_text("\n".join(lines))

    text = _strip_markdown_code_fence(str(value or ""))
    if not text:
        return ""

    if text[0] in "[{":
        try:
            return _coerce_memory_text(json.loads(text))
        except json.JSONDecodeError:
            pass

        try:
            literal = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            literal = None
        if literal is not None:
            normalized = _coerce_memory_text(literal)
            if normalized:
                return normalized

        decoder = json.JSONDecoder()
        for key in ('"memory_text"', '"summary"'):
            start = text.find(key)
            if start == -1:
                continue

            candidate = text[start + len(key):]
            _sep, colon, candidate = candidate.partition(":")
            if not colon:
                continue
            candidate = candidate.lstrip()

            try:
                parsed, _ = decoder.raw_decode(candidate)
            except json.JSONDecodeError:
                parsed = None
            if parsed is not None:
                normalized = _coerce_memory_text(parsed)
                if normalized:
                    return normalized

            if candidate.startswith("["):
                array_text = _extract_first_json_array(candidate)
                if array_text:
                    try:
                        normalized = _coerce_memory_text(json.loads(array_text))
                    except json.JSONDecodeError:
                        normalized = ""
                    if normalized:
                        return normalized

    return _normalize_memory_text(text)


def _memory_text_issue_types(raw_text: str) -> list[str]:
    stripped = (raw_text or "").lstrip()
    issues: list[str] = []
    if not stripped:
        return issues
    if stripped.startswith("["):
        issues.append("list-literal")
    if stripped.startswith("{"):
        issues.append("json-blob")
    if stripped.startswith("```"):
        issues.append("code-fence")

    normalized = _coerce_memory_text(raw_text)
    if normalized != (raw_text or "").strip():
        issues.append("normalizes-differently")
    return issues


def _message_ids_from_rows(rows: list[MessageRow]) -> list[int]:
    return [row.id for row in rows]


def _coerce_evidence_ids(value: Any, fallback_ids: list[int]) -> list[int]:
    if value is None:
        return fallback_ids[:]
    source = value if isinstance(value, list) else [value]
    ids: list[int] = []
    for item in source:
        try:
            message_id = int(item)
        except (TypeError, ValueError):
            continue
        if message_id not in ids:
            ids.append(message_id)
    return ids or fallback_ids[:]


def _fact_candidates_from_lines(memory_text: str, source_rows: list[MessageRow]) -> list[dict[str, Any]]:
    evidence_ids = _message_ids_from_rows(source_rows)
    facts: list[dict[str, Any]] = []
    for line in _normalize_memory_text(memory_text).splitlines():
        cleaned = re.sub(r"^[-*•]\s*", "", line).strip()
        if not cleaned:
            continue
        facts.append(
            {
                "fact_type": "note",
                "fact_text": cleaned,
                "confidence": 0.55,
                "evidence_message_ids": evidence_ids,
            }
        )
    return facts


def _coerce_int_list(value: Any) -> list[int]:
    if value is None:
        return []
    source = value if isinstance(value, list) else [value]
    ids: list[int] = []
    for item in source:
        try:
            item_id = int(item)
        except (TypeError, ValueError):
            continue
        if item_id > 0 and item_id not in ids:
            ids.append(item_id)
    return ids


def _parse_memory_refresh_payload(result_text: str, source_rows: list[MessageRow]) -> MemoryRefreshPayload:
    raw = _strip_markdown_code_fence(result_text or "")
    json_candidate = _extract_first_json_object(raw) or raw
    fallback_ids = _message_ids_from_rows(source_rows)

    try:
        payload = json.loads(json_candidate)
    except json.JSONDecodeError:
        memory_text = _coerce_memory_text(raw)
        return MemoryRefreshPayload(memory_text, _fact_candidates_from_lines(memory_text, source_rows), [])

    if not isinstance(payload, dict):
        memory_text = _coerce_memory_text(raw)
        return MemoryRefreshPayload(memory_text, _fact_candidates_from_lines(memory_text, source_rows), [])

    memory_text = _coerce_memory_text(payload.get("memory_text") or payload.get("summary") or "")
    facts: list[dict[str, Any]] = []
    raw_facts = payload.get("facts")
    if isinstance(raw_facts, list):
        for item in raw_facts:
            if not isinstance(item, dict):
                continue
            fact_text = str(item.get("text") or item.get("fact_text") or "").strip()
            if not fact_text:
                continue
            facts.append(
                {
                    "fact_type": str(item.get("type") or item.get("fact_type") or "note"),
                    "fact_text": fact_text,
                    "confidence": item.get("confidence", 0.6),
                    "evidence_message_ids": _coerce_evidence_ids(item.get("evidence_message_ids"), fallback_ids),
                }
            )

    if not memory_text and facts:
        memory_text = "\n".join(fact["fact_text"] for fact in facts)
    return MemoryRefreshPayload(memory_text, facts, _coerce_int_list(payload.get("archive_fact_ids")))


def _candidate_fact_type(text: str) -> str:
    lower = text.lower()
    if re.search(r"喜欢|不喜欢|更喜欢|prefer|like|dislike", lower):
        return "preference"
    if re.search(r"回答|回复|风格|语气|style|tone|answer|reply", lower):
        return "style"
    if re.search(r"项目|正在做|在做|working on|project|building", lower):
        return "project"
    if re.search(r"我是|我在|我的|i am|i'm|my name|i work", lower):
        return "identity"
    if re.search(r"目标|想要|希望|goal|want to|trying to", lower):
        return "goal"
    return "note"


def _candidate_priority(text: str) -> str:
    lower = text.lower()
    if re.search(r"记住|记一下|以后|别忘|remember|from now on|以后你|please remember", lower):
        return "fast"
    return "slow"


def _looks_like_memory_candidate(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 8:
        return False
    lower = stripped.lower()
    patterns = (
        r"记住|记一下|别忘|以后|我喜欢|我不喜欢|更喜欢|我是|我在|我的|正在做|项目|目标|想要|希望",
        r"remember|from now on|i prefer|i like|i dislike|i am|i'm|my name|working on|my project|my goal|want to",
    )
    return any(re.search(pattern, lower) for pattern in patterns)


def _normalize_candidate_text(text: str) -> str:
    value = re.sub(r"\s+", " ", text).strip()
    return value[:500].rstrip()


def build_memory_candidate_from_message(message_text: str) -> Optional[dict[str, Any]]:
    if not _looks_like_memory_candidate(message_text):
        return None
    fact_text = _normalize_candidate_text(message_text)
    priority = _candidate_priority(fact_text)
    return {
        "fact_type": _candidate_fact_type(fact_text),
        "fact_text": fact_text,
        "confidence": 0.78 if priority == "fast" else 0.58,
        "priority": priority,
    }


async def extract_user_memory_candidate_from_message(
    *,
    telegram_user_key: str,
    message_text: str,
    message_id: Optional[int],
) -> Optional[int]:
    if not _memory_candidate_extraction_enabled() or not telegram_user_key:
        return None

    candidate = build_memory_candidate_from_message(message_text)
    if not candidate:
        return None
    return await upsert_user_memory_candidate(
        telegram_user_key,
        fact_type=candidate["fact_type"],
        fact_text=candidate["fact_text"],
        confidence=candidate["confidence"],
        evidence_message_ids=[message_id] if message_id is not None else [],
        source_message_id=message_id,
        priority=candidate["priority"],
    )


async def accept_user_memory_candidate(candidate_id: int) -> bool:
    candidate = await get_user_memory_candidate(candidate_id)
    if not candidate or candidate.status != "pending":
        return False

    await upsert_user_memory_facts(
        candidate.telegram_user_key,
        [
            {
                "fact_type": candidate.fact_type,
                "fact_text": candidate.fact_text,
                "confidence": candidate.confidence,
                "evidence_message_ids": candidate.evidence_message_ids,
            }
        ],
    )
    await update_user_memory_candidate_status(candidate.id, "accepted", review_note="accepted by admin")
    return True


async def reject_user_memory_candidate(candidate_id: int, *, note: Optional[str] = None) -> bool:
    return await update_user_memory_candidate_status(candidate_id, "rejected", review_note=note or "rejected by admin")


async def get_personal_memory_context(
    telegram_user_key: str,
    *,
    chat_id: Optional[int] = None,
    max_facts: int = 6,
    max_chars: Optional[int] = None,
    query_text: Optional[str] = None,
    intent: Optional[str] = None,
    preferred_fact_types: Optional[list[str]] = None,
    max_candidate_facts: Optional[int] = None,
) -> Optional[str]:
    if not telegram_user_key:
        return None

    if chat_id is not None:
        lines = await long_memory.recall_group_memory(
            chat_id, query_text or "", user_key=telegram_user_key, max_records=max_facts,
        )
        remaining = max_chars or _personal_memory_context_max_chars()
        selected = []
        for line in lines:
            if len(line) > remaining:
                continue
            selected.append(line)
            remaining -= len(line) + 1
        return "\n".join(selected) or None

    current = await get_user_memory(telegram_user_key)
    candidate_limit = max(max_facts, max_candidate_facts or _personal_memory_candidate_facts())
    candidate_facts = await get_user_memory_facts(telegram_user_key, limit=candidate_limit, min_confidence=0.2)
    facts = _select_memory_facts(
        candidate_facts,
        max_facts=max_facts,
        query_text=query_text,
        intent=intent,
        preferred_fact_types=preferred_fact_types,
    )
    normalized_memory_text = _coerce_memory_text(current.memory_text) if current else ""

    sections: list[str] = []
    if facts:
        fact_lines = _sanitize_memory_lines(_format_context_facts(facts))
    else:
        fact_lines = []
    if fact_lines:
        sections.append("structured_facts:")
        sections.extend(fact_lines)
    if normalized_memory_text:
        summary_lines = _sanitize_memory_lines(normalized_memory_text.splitlines())
        if summary_lines:
            sections.append("summary:")
            sections.extend(summary_lines)

    if not sections:
        return None

    return _trim_text("\n".join(sections), max_chars=max_chars or _personal_memory_context_max_chars()) or None


async def get_global_memory_context(
    chat_id: int,
    *,
    max_facts: int = 8,
    max_chars: Optional[int] = None,
    query_text: Optional[str] = None,
    intent: Optional[str] = None,
    preferred_fact_types: Optional[list[str]] = None,
    max_candidate_facts: Optional[int] = None,
) -> Optional[str]:
    candidate_limit = max(max_facts, max_candidate_facts or _global_memory_candidate_facts())
    candidate_facts: list[GlobalMemoryFactRow] = await get_global_memory_facts(chat_id, limit=candidate_limit, min_confidence=0.2)
    facts = _select_memory_facts(
        candidate_facts,
        max_facts=max_facts,
        query_text=query_text,
        intent=intent,
        preferred_fact_types=preferred_fact_types,
    )
    fact_lines = _sanitize_memory_lines(_format_context_facts(facts))
    if not fact_lines:
        return None
    return _trim_text(f"global_memory[chat_id={chat_id}]:\n" + "\n".join(fact_lines), max_chars=max_chars or _global_memory_context_max_chars()) or None


async def audit_user_memory_texts(*, limit: Optional[int] = 200) -> list[MemoryTextAuditRow]:
    rows = await list_user_memory_overviews(limit=limit)
    findings: list[MemoryTextAuditRow] = []
    for row in rows:
        raw_text = row.memory_text or ""
        if not raw_text.strip():
            continue
        issues = _memory_text_issue_types(raw_text)
        if not issues:
            continue
        normalized = _coerce_memory_text(raw_text)
        findings.append(
            MemoryTextAuditRow(
                telegram_user_key=row.telegram_user_key,
                latest_display_name=row.latest_display_name,
                stored_length=len(raw_text),
                normalized_length=len(normalized),
                issue_types=issues,
                preview=raw_text.strip().replace("\n", " | "),
            )
        )
    return findings


async def refresh_user_memory_if_due(
    *,
    telegram_user_key: str,
    latest_display_name: str,
    today_utc: Optional[dt.date] = None,
    model: Optional[str] = None,
    force: bool = False,
) -> Optional[str]:
    if not telegram_user_key:
        return None

    # Group replies, candidate extraction, and admin commands share progress.
    lock = _MEMORY_REFRESH_LOCKS.setdefault(telegram_user_key, asyncio.Lock())
    async with lock:
        return await _refresh_user_memory(
            telegram_user_key=telegram_user_key,
            latest_display_name=latest_display_name,
            today_utc=today_utc,
            model=model,
            force=force,
        )


async def refresh_group_user_memory(
    chat_id: int,
    telegram_user_key: str,
    *,
    include_today: bool = False,
    force: bool = False,
    source_id: int | None = None,
) -> bool:
    lock = _MEMORY_REFRESH_LOCKS.setdefault(f"chat:{chat_id}:{telegram_user_key}", asyncio.Lock())
    async with lock:
        today = dt.datetime.now(dt.timezone.utc).date()
        return await long_memory.refresh_group_memory(
            chat_id,
            telegram_user_key,
            today=today,
            include_today=include_today,
            force=force,
            source_id=source_id,
            acquire_quota=lambda: _MEMORY_REFRESH_QUOTA.try_acquire(
                telegram_user_key, limit=_memory_refresh_daily_limit(), today=today,
            ),
        )


async def _refresh_user_memory(
    *,
    telegram_user_key: str,
    latest_display_name: str,
    today_utc: Optional[dt.date],
    model: Optional[str],
    force: bool,
) -> Optional[str]:
    today = today_utc or dt.datetime.now(dt.timezone.utc).date()
    default_target_date = _yesterday_utc(today)
    current = await get_user_memory(telegram_user_key)
    existing_facts = await get_user_memory_facts(telegram_user_key, limit=12, min_confidence=0.0)
    pending_candidates = await list_user_memory_candidates(
        telegram_user_key,
        status="pending",
        limit=MAX_CANDIDATES_FOR_REFRESH,
    )
    memory_is_empty = not _has_memory_content(current, existing_facts)
    candidate_trigger = bool(
        pending_candidates
        and (
            force
            or any(candidate.priority == "fast" for candidate in pending_candidates)
            or len(pending_candidates) >= _memory_candidate_auto_refresh_count()
        )
    )

    target_date = today if force else default_target_date
    target_date_str = target_date.isoformat()

    if (
        not force
        and not memory_is_empty
        and not candidate_trigger
        and current
        and current.message_cursor is None
        and current.last_refreshed_date
        and current.last_refreshed_date >= target_date_str
    ):
        return current.memory_text or None

    message_cursor = current.message_cursor if current and not force else None
    start_date_exclusive = (
        current.last_refreshed_date
        if current and not force and (message_cursor or not memory_is_empty)
        else None
    )
    rows = await get_user_messages_for_memory(
        telegram_user_key,
        start_date_exclusive=start_date_exclusive,
        end_date_inclusive=target_date_str,
        after_message=message_cursor,
        limit=None if force else MAX_SOURCE_MESSAGES + 1,
    )

    if not rows and not pending_candidates:
        await upsert_user_memory(
            telegram_user_key,
            latest_display_name=latest_display_name,
            memory_text=current.memory_text if current else "",
            last_refreshed_date=target_date_str,
        )
        return current.memory_text if current and current.memory_text else None

    # The extra row tells us whether there is still history below the date
    # cutoff. Persist an exact position when even one message remains.
    more_messages = not force and len(rows) > MAX_SOURCE_MESSAGES
    if more_messages:
        rows = rows[:MAX_SOURCE_MESSAGES]

    messages = _build_memory_messages(
        display_name=latest_display_name,
        existing_memory=current.memory_text if current else "",
        existing_facts=_format_facts_for_prompt(existing_facts),
        pending_candidates=_format_candidates_for_prompt(pending_candidates),
        source_messages=_format_messages_for_memory(rows),
        target_end_date=rows[-1].timestamp[:10] if more_messages else target_date_str,
    )
    if not force:
        daily_limit = _memory_refresh_daily_limit()
        if not _MEMORY_REFRESH_QUOTA.try_acquire(
            telegram_user_key,
            limit=daily_limit,
            today=today,
        ):
            logger.info(
                "Skipping memory refresh LLM call for %s: daily limit %d reached",
                telegram_user_key,
                daily_limit,
            )
            return current.memory_text if current and current.memory_text else None

    completion = await chat_completion_text(
        messages=messages,
        model=model,
        temperature=0.2,
        max_tokens=700,
    )
    payload = _parse_memory_refresh_payload(completion, rows)
    if not payload.memory_text:
        logger.warning("User memory refresh returned empty content for %s", telegram_user_key)
        return current.memory_text if current and current.memory_text else None

    visible_fact_ids = {fact.id for fact in existing_facts}
    await archive_user_memory_facts(
        telegram_user_key,
        [fact_id for fact_id in payload.archive_fact_ids if fact_id in visible_fact_ids],
    )
    await upsert_user_memory_facts(telegram_user_key, payload.facts)
    await mark_user_memory_candidates_status(
        [candidate.id for candidate in pending_candidates],
        "accepted",
        review_note="consolidated by memory refresh",
    )
    await upsert_user_memory(
        telegram_user_key,
        latest_display_name=latest_display_name,
        memory_text=payload.memory_text,
        last_refreshed_date=start_date_exclusive if more_messages else target_date_str,
        message_cursor=(rows[-1].timestamp, rows[-1].id) if more_messages else None,
    )
    return payload.memory_text
