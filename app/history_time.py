"""Resolve chat-local calendar expressions before ranking historical evidence."""

import datetime as dt
import re
from calendar import monthrange
from dataclasses import dataclass

HK = dt.timezone(dt.timedelta(hours=8))
# Normalize explicit numeric dates before looking for relative years. Do not
# interpret arbitrary decimals, versions or embedded numeric identifiers as dates.
_NUMERIC = re.compile(
    r"(?<![a-zA-Z0-9_./])(?:(?P<full>(?:19|20)\d{2})(?P<sep>[./-]?)(?P<m>\d{1,2})(?P=sep)(?P<d>\d{1,2})"
    r"|(?P<relative>去年|前年|今年|\d{4}年)\s*(?P<rm>\d{1,2})[./](?P<rd>\d{1,2}))"
    r"(?![a-zA-Z0-9_]|[./]\d)(?:\s*[号號日])?"
)


def _normalize_dates(query: str) -> str:
    def expand(m):
        if m["relative"]:
            return f'{m["relative"]}{m["rm"]}月{m["rd"]}日'
        if not m["sep"] and len(m["m"] + m["d"]) != 4:
            return m[0]
        return f'{m["full"]}年{m["m"]}月{m["d"]}日'
    return _NUMERIC.sub(expand, query)


_DATE = re.compile(
    r"(?<!\d)(?:(?:(?P<year>\d{4}年|今年|去年|前年)\s*)?"
    r"(?P<month>\d{1,2}|[一二三四五六七八九十]{1,3})\s*月(?!前)"
    r"(?:\s*(?P<day>\d{1,2}|[一二三四五六七八九十廿]{1,3})\s*[日号號])?"
    r"|(?P<iso>\d{4}-\d{2}(?:-\d{2})?)(?!\d))"
)
_RELATIVE = re.compile(
    r"(?:(?:\d{4}年|今年|去年|前年)\s*)?第?[1-4一二三四]季度|"
    r"(?:去年|今年|前年|\d{4}年)(?:年?[初底末]|上半年|下半年)?|"
    r"上上?(?:個|个)?月|前(?:個|个)?月|(?:最近|过去|過去)(?:一[個个]?月|半年|一年|\d+天)|"
    r"(?:\d+|[一二两兩三四五六七八九十]+)(?:個|个)?月前|"
    r"[上本这這](?:周|週|星期)[一二三四五六日天]?|昨天|昨日|前天|今日|今天|"
    r"\b(?:last month|last week|last year|yesterday|today|\d+ months? ago)\b", re.I,
)
_EVENTS = re.compile(r"发生|發生|变化|變化|改动|改動|改过|改過|改了|改咗|做过|做過|\b(?:happened|change|changed|changes|events)\b", re.I)
_RANGE = re.compile(r"\s*(?:到|至|~|～|—|–|-)\s*")
_DAY = re.compile(r"\s*(\d{1,2}|[一二三四五六七八九十廿]{1,3})\s*[日号號]")


@dataclass(frozen=True)
class QueryTime:
    start: str
    end: str
    topic: str
    events_only: bool = False
    evening: bool = False
    partial: bool = False


def asks_about_events(query: str) -> bool:
    return bool(_EVENTS.search(query))


def has_time_expression(query: str) -> bool:
    query = _normalize_dates(query)
    return bool(_DATE.search(query) or _RELATIVE.search(query))


def utc_bounds(start: str, end: str, *, evening: bool = False) -> tuple[str, str]:
    # SQLite stores UTC seconds. Use an exclusive upper bound for fractional timestamps.
    midnight = dt.datetime.fromisoformat
    return (str(midnight(start) + dt.timedelta(hours=10 if evening else -8)), str(midnight(end) + dt.timedelta(hours=16)))


def _number(text: str) -> int:
    if text.isdigit():
        return int(text)
    text = text.replace("廿", "二十").replace("两", "二").replace("兩", "二")
    digits = {c: i for i, c in enumerate("零一二三四五六七八九")}
    if "十" in text:
        left, right = text.split("十", 1)
        return digits[left or "一"] * 10 + digits[right or "零"]
    return digits[text]


def _year(token: str, today: dt.date) -> int:
    if len(token) >= 4 and token[:4].isdigit():
        return int(token[:4])
    return today.year - (1 if token.startswith("去年") else 2 if token.startswith("前年") else 0)


def _month(year: int, month: int, day: int | None = None):
    return dt.date(year, month, day if day is not None else 1), dt.date(year, month, day if day is not None else monthrange(year, month)[1])


def _calendar(match, today, inherited=None):
    if iso := match["iso"]:
        return _month(*map(int, iso.split("-")))
    month = _number(match["month"])
    day = _number(match["day"]) if match["day"] else None
    if match["year"]:
        year = _year(match["year"], today)
    elif inherited:
        year = inherited.year + (month < inherited.month)
    else:
        year = today.year - ((month, day or 1) > (today.month, today.day))
    return _month(year, month, day)


def _relative(token, today):
    year = _year(token, today)
    if token.endswith("季度"):
        first = (_number(token[-3]) - 1) * 3 + 1
        return _month(year, first)[0], _month(year, first + 2)[1]
    if token.startswith(("最近", "过去", "過去")):
        if token.endswith("天"):
            return today - dt.timedelta(days=int(token[2:-1]) - 1), today
        y, m = divmod(today.year * 12 + today.month - 1 - (1 if "月" in token else 6 if "半" in token else 12), 12)
        return dt.date(y, m+1, min(today.day, monthrange(y, m+1)[1])), today
    if "月" in token or "month" in token:
        number = re.search(r"\d+|[一二两兩三四五六七八九十]+", token)
        months = _number(number[0]) if number else 2 if token.startswith("上上") else 1
        y, m = divmod(today.year * 12 + today.month - 1 - months, 12)
        return _month(y, m + 1)
    if token == "last year" or "年" in token:
        if token == "last year":
            year -= 1
        if token.endswith(("初", "底", "末")):
            return _month(year, 1 if token.endswith("初") else 12)
        first, last = (1, 6) if "上半年" in token else (7, 12) if "下半年" in token else (1, 12)
        return _month(year, first)[0], _month(year, last)[1]
    if "week" in token or any(w in token for w in ("周", "週", "星期")):
        current = token.startswith(("这", "這", "本"))
        monday = today - dt.timedelta(days=today.weekday() + (0 if current else 7))
        if token[-1] in "一二三四五六日天":
            day = monday + dt.timedelta(days="一二三四五六日".index(token[-1].replace("天", "日")))
            return day, day
        return monday, today if current else monday + dt.timedelta(days=6)
    day = today - dt.timedelta(days=2 if token == "前天" else 0 if token in ("今天", "今日", "today") else 1)
    return day, day


def _endpoint(match, query, today, inherited=None):
    stop = match.end()
    if match.re is _DATE:
        start, end = _calendar(match, today, inherited)
    else:
        start, end = _relative(match[0].casefold(), today)
        if start.day == 1 and start.month == end.month and start != end:
            if day := _DAY.match(query, stop):
                start = end = start.replace(day=_number(day[1]))
                stop = day.end()
    return start, end, stop


def comparison_periods(query: str, *, today: dt.date | None = None) -> tuple[QueryTime, ...]:
    """Month comparisons use the same elapsed days when one month is in progress."""
    if not re.search(r"对比|比較|比较|区别|區別|差别|不同|差異|差异|相比|compare|versus", query, re.I):
        return ()
    today = today or dt.datetime.now(HK).date()
    matches = list(_DATE.finditer(_normalize_dates(query)))
    if len(matches) != 2 or any(m["day"] or m["iso"] for m in matches):
        return ()
    try:
        first = _calendar(matches[0], today)
        inherited = first[0] if matches[0]["year"] else None
        bounds = [first, _calendar(matches[1], today, inherited)]
        if any(a.year < 2 or a.year > 9998 for a, _ in bounds):
            return ()
        partial = any(a <= today < b for a, b in bounds)
        return tuple(QueryTime(a.isoformat(), (a.replace(day=min(b.day, today.day))
                               if partial else b).isoformat(), "") for a, b in bounds)
    except (KeyError, ValueError, OverflowError):
        return ()


def resolve_query_time(query: str, *, today: dt.date | None = None) -> QueryTime | None:
    today = today or dt.datetime.now(HK).date()
    try:
        query = _normalize_dates(query)
        # Prefer a full calendar expression over its relative-year prefix.
        matches = (m for m in (_DATE.search(query), _RELATIVE.search(query)) if m)
        match = min(matches, key=lambda m: m.start(), default=None)
        if not match:
            return None
        start, end, stop = _endpoint(match, query, today)
        if sep := _RANGE.match(query, stop):
            if now := re.compile(r"现在|現在|如今|至今|今(?!年|天)").match(query, sep.end()):
                end, stop = today, now.end()
            elif weekday := re.compile(r"(?:周|週|星期)([一二三四五六日天])").match(query, sep.end()):
                if not re.fullmatch(r"[上本这這](?:周|週|星期)[一二三四五六日天]", match[0]):
                    return None
                offset = "一二三四五六日".index(weekday[1].replace("天", "日"))
                end, stop = start + dt.timedelta(days=offset - start.weekday()), weekday.end()
            elif second := _DATE.match(query, sep.end()) or _RELATIVE.match(query, sep.end()):
                _, end, stop = _endpoint(second, query, today, start)
            elif second := _DAY.match(query, sep.end()):
                end = start.replace(day=_number(second[1]))
                stop = second.end()
            else:
                return None
        if end < start or start.year < 2 or end.year > 9998:
            return None
        tail = query[stop:]
        evening = start == end and re.match(r"\s*(晚上|晚间|晚間|夜晚)", tail)
        if evening:
            tail = tail[evening.end():]
        # An unresolved qualifier after a year/month is a bound for the
        # agent's search, never a claim that the whole period was requested.
        partial = start != end and bool(re.match(
            r"\s*(?:国庆|國慶|春节|春節|中秋|元旦|圣诞|聖誕|端午|清明|五一|第.+?[周週]|[上下中]旬|月底|月初|初|末|底|[0-9]{1,2}[./月])",
            tail))
        topic = (query[:match.start()] + " " + tail).strip()
        return QueryTime(start.isoformat(), end.isoformat(), topic, asks_about_events(query),
                         evening=bool(evening), partial=partial)
    except (KeyError, ValueError, OverflowError):
        return None
