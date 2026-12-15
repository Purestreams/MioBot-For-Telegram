"""Group-scoped extractive history. Only source IDs are cached, never chat text."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby

from app import database
from app.history_time import QueryTime, utc_bounds

_OVERVIEW = re.compile(
    r"聊(?:了|过|過|的|些|了些|過啲|过些)?(?:什么|什麼|啥|哪些|咩)|"
    r"讨论(?:了|过|的)?(?:什么|啥|哪些)|討論(?:了|過|的)?(?:什麼|哪些)|"
    r"发生了什么|發生了什麼|总结|總結|回顾|回顧|盘点|(?:熱門話題|热门话题|主要话题)(?:是什么|是什麼|有哪些)?|"
    r"多少条消息|聊了多少|what did (?:we|the group) (?:talk|chat) about|recap", re.I,
)
_FILLER = re.compile(
    r"@[a-z0-9_]+bot\b|小小宫|小小宮|\bmioo\b|帮我|幫我|看一下|看看|一下|请问|請問|"
    r"群聊|群里|群裡|群内|这个群|這個群|聊天记录|聊天記錄|聊天|大家|我们|我們|主要|"
    r"关于|關於|有关|有關|话题|話題|消息|内容|內容|事情|统计|統計|"
    r"[\s，。？！、,.!?:：~～]|[在了的些都啊呢嘛呀吧请請]", re.I,
)
_MEDIA = re.compile(r"^\[(?:图片|贴纸|视频|视频消息|动图|语音|音频|文件|位置|非文本消息)\]")
_URL = re.compile(r"https?://\S+")
_NOISE = frozenset("这个 那个 就是 没有 还是 我们 你们 他们 什么 可以 一个 怎么 现在 不是 感觉 但是 自己 时候 这样 已经 因为 所以 哈哈 了吧 了个 的话 真的 不知道".split())


def search_topic(topic: str) -> str:
    """Keep named people and topics out of the unfiltered group recap."""
    if not _OVERVIEW.search(topic):
        return topic
    return _FILLER.sub("", _OVERVIEW.sub("", topic))


def is_count_only(topic: str) -> bool:
    if not re.search(r"消息|群聊|群里|群裡|聊了多少条", topic):
        return False
    return bool(re.fullmatch(r"(?:一共|总共)?(?:有|发|聊)?多少条|数量|条数", _FILLER.sub("", topic)))


def is_overview(topic: str) -> bool:
    return is_count_only(topic) or (bool(_OVERVIEW.search(topic)) and not search_topic(topic))


@dataclass(frozen=True)
class Digest:
    total: int
    days: int
    requested_days: int
    context: str


@dataclass(frozen=True)
class Example:
    day: str
    source: int
    text: str
    score: float


def _daily(rows):
    """Prefer recurring terms and reply roots, diversify consecutive selections."""
    replies = Counter(row[2] for row in rows if row[2] is not None)
    terms = Counter()
    candidates = {}
    for mid, body, _ in rows:
        text = " ".join(_URL.sub("", body).split())[:180]
        if not text or _MEDIA.match(text) or text in candidates:
            continue
        tokens = set(database.history_search_terms(text, max_terms=48)) - _NOISE
        if not tokens:
            continue
        terms.update(tokens)
        candidates[text] = (mid, tokens)
    ranked = []
    for text, (mid, tokens) in candidates.items():
        common = sorted(((terms[t] - 1) * min(4, len(t)) for t in tokens), reverse=True)
        score = sum(common[:5]) / (len(tokens) ** 0.35) + min(replies[mid], 8) * 5 + min(len(text), 50) / 10
        ranked.append((score, mid, tokens))
    selected = []
    used = set()
    for score, mid, tokens in sorted(ranked, reverse=True):
        if len(tokens & used) > len(tokens) * 0.4:
            continue
        selected.append((mid, round(score, 2)))
        used.update(tokens)
        if len(selected) == 6:
            break
    return selected


def _rollup(ranked, limit):
    # First give each child period a slot, then use the strongest remaining examples.
    first = {}
    for item in ranked:
        first.setdefault(item.day, item)
    chosen = list(first.values())[:limit]
    chosen.extend(item for item in ranked if item != first[item.day])
    return chosen[:limit]


def _render(by_day):
    months = defaultdict(list)
    for day, examples in by_day.items():
        date = dt.date.fromisoformat(day)
        months[day[:7]].append((date.isocalendar()[:2], examples))
    lines = []
    per_month = max(1, min(48, 48 // max(1, len(months))))
    # Bound context even for a multi-year range with more than 48 months.
    keys = list(months)
    if len(keys) > 48:
        keys = [keys[round(i * (len(keys) - 1) / 47)] for i in range(48)]
    for month in keys:
        entries = months[month]
        weeks = []
        for _, group in groupby(entries, key=lambda pair: pair[0]):
            examples = [item for _, values in group for item in values]
            weeks.append(_rollup(sorted(examples, key=lambda item: -item.score), 12))
        # Interleave weeks so a busy week cannot exhaust a month's budget.
        interleaved = [week[i] for i in range(12) for week in weeks if i < len(week)]
        month_items = _rollup(interleaved, per_month)
        lines.append(f"{month} ({len(entries)} active days)")
        for item in sorted(month_items, key=lambda item: item.day):
            lines.append(f"{item.day} #{item.source} {item.text[:105]}")
    return "\n".join(lines)


def _digest(chat_id: int, period: QueryTime, exclude_id: int | None, overview: bool,
            deadline: float | None = None, exclude_telegram: int | None = None) -> Digest:
    bounds = utc_bounds(period.start, period.end, evening=period.evening)
    days = (dt.date.fromisoformat(period.end) - dt.date.fromisoformat(period.start)).days + 1
    with closing(sqlite3.connect(database._db_file_path(), timeout=5)) as db:
        if deadline is not None:
            db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            db.execute("PRAGMA busy_timeout=1000")
        db.execute("BEGIN")
        if exclude_telegram is not None and exclude_id is None:
            row = db.execute("SELECT id FROM messages WHERE chat_id=? AND telegram_message_id=?",
                             (chat_id, exclude_telegram)).fetchone()
            if row:
                exclude_id = row[0]
        where = "chat_id=? AND timestamp>=? AND timestamp<? AND id IS NOT ?"
        args = (chat_id, *bounds, exclude_id)
        counts = dict(db.execute(f"""SELECT date(timestamp,'+8 hours'), count(*) FROM messages
                                   WHERE {where} GROUP BY 1 ORDER BY 1""", args))
        total = sum(counts.values())
        header = (f"group_memory_history: {period.start} through {period.end} (Hong Kong), "
                  f"{total} stored messages, {len(counts)}/{days} days with records. "
                  "Missing days are unknown. Never infer activity from other dates.")
        if period.evening:
            header += " Evening only: 18:00 to midnight (Hong Kong)."
        if not total or not overview:
            return Digest(total, len(counts), days, header)
        cached = dict(db.execute("""SELECT day, sources FROM history_daily
            WHERE chat_id=? AND day BETWEEN ? AND ?""", (chat_id, period.start, period.end)))
        by_day = {}
        updates = []
        version = db.execute("PRAGMA data_version").fetchone()[0]
        for day in counts:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError
            start, stop = utc_bounds(day, day, evening=period.evening)
            if not period.evening and day in cached:
                selected = json.loads(cached[day])
            else:
                rows = db.execute("""SELECT id, content, reply_to_db_message_id
                    FROM messages WHERE chat_id=? AND timestamp>=? AND timestamp<? AND username!=?
                    ORDER BY timestamp,id""", (chat_id, start, stop, database.BOT_HISTORY_USERNAME)).fetchall()
                selected = _daily([row for row in rows if row[0] != exclude_id])
                if not period.evening and not any(row[0] == exclude_id for row in rows):
                    updates.append((chat_id, day, json.dumps(selected)))
            scores = dict(selected)
            by_day[day] = []
            if not scores:
                continue
            for mid, telegram_id, body in db.execute(f"""SELECT id, telegram_message_id, content FROM messages
                WHERE chat_id=? AND timestamp>=? AND timestamp<? AND username!=? AND id IS NOT ?
                AND id IN ({','.join('?' for _ in scores)})""",
                (chat_id, start, stop, database.BOT_HISTORY_USERNAME, exclude_id, *scores)):
                text = " ".join(_URL.sub("", body).split())
                by_day[day].append(Example(day, telegram_id or mid, text, scores[mid]))
        db.rollback()
        if updates:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA data_version").fetchone()[0] == version:
                db.executemany("INSERT OR REPLACE INTO history_daily VALUES(?,?,?)", updates)
            db.commit()
    summary = _render(by_day)
    return Digest(total, len(counts), days, header + "\nRepresentative excerpts, not a frequency ranking:\n" + summary)


async def history_digest(chat_id: int, period: QueryTime, *, exclude_id: int | None = None, overview: bool | None = None,
                         deadline: float | None = None, exclude_telegram: int | None = None) -> Digest:
    return await asyncio.to_thread(_digest, chat_id, period, exclude_id, is_overview(period.topic) if overview is None else overview,
                                   deadline, exclude_telegram)
