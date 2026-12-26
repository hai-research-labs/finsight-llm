"""The tagged figures of one annual report, with the part of the company they are about.

The SEC's company facts (finsight.sec.facts) hold only figures of the whole company. The
report itself holds more: since 2019 large companies tag every figure of their statements
and notes inside the HTML ("inline XBRL"), including sales by segment, product and region.

A tag points to a context, which gives the period and, for a part of the company, one
*member* on each *axis*: axis `us-gaap:StatementBusinessSegmentsAxis`, member
`nue:SteelMillsMember`. The words the company uses for a tag or member ("Steel mills") are
not in the HTML; they are in the file MetaLinks.json of the same filing (`labels`).

The management discussion is not tagged: the SEC permits tags only for the statements,
the notes and the schedules.
"""

from __future__ import annotations

import html as markup
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from bs4 import BeautifulSoup, Tag

_DIGITS = re.compile(r"\d[\d.,\s]*")
# Formats that print no digits: a dash or the word "no" for zero.
_ZERO = re.compile(r"(?:fixed-?zero|zero-?dash|num-?dash|nocontent)$", re.IGNORECASE)
_WORD_FORMAT = re.compile(r"numword|num-word", re.IGNORECASE)
_COMMA_DECIMAL = re.compile(r"num-?comma", re.IGNORECASE)


@dataclass(frozen=True)
class TaggedFact:
    tag: str  # "us-gaap:Revenues"
    value: float  # in single units: dollars, not millions
    unit: str  # "USD", "USD/shares", "shares", "pure"
    start: date | None  # None: a balance on the day `end`
    end: date
    members: tuple[tuple[str, str], ...]  # (axis, member), sorted; empty for the whole company

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1 if self.start else 0


@dataclass(frozen=True)
class _Context:
    start: date | None
    end: date
    members: tuple[tuple[str, str], ...]


def _text(parent: Tag, name: str) -> str | None:
    found = parent.find(_local(name))
    return found.get_text(strip=True) if found else None


def _local(name: str) -> re.Pattern[str]:
    """A tag by its name without the prefix, which each filer chooses freely."""
    return re.compile(rf"^(?:\w+:)?{name}$", re.IGNORECASE)


def _day(text: str) -> date:
    return date.fromisoformat(text.strip()[:10])


def _contexts(soup: BeautifulSoup) -> dict[str, _Context]:
    out: dict[str, _Context] = {}
    for tag in soup.find_all(_local("context")):
        start, end = _text(tag, "startdate"), _text(tag, "enddate")
        instant = _text(tag, "instant")
        last = instant or end
        if not last:
            continue
        members = [
            (str(m.get("dimension", "")), m.get_text(strip=True))
            for m in tag.find_all(re.compile(r"^(?:\w+:)?(?:explicit|typed)member$", re.IGNORECASE))
        ]
        out[str(tag.get("id"))] = _Context(
            _day(start) if start and not instant else None, _day(last), tuple(sorted(members))
        )
    return out


def _units(soup: BeautifulSoup) -> dict[str, str]:
    out: dict[str, str] = {}
    for tag in soup.find_all(_local("unit")):
        measures = [m.get_text(strip=True).split(":")[-1] for m in tag.find_all(_local("measure"))]
        out[str(tag.get("id"))] = "/".join(measures)
    return out


def _value(tag: Tag) -> float | None:
    """The number of an ix:nonFraction tag in single units, or None if it cannot be read."""
    fmt = str(tag.get("format", ""))
    if _ZERO.search(fmt):
        return 0.0
    if _WORD_FORMAT.search(fmt):
        return None  # "three": counts, never an amount
    text = tag.get_text(strip=True).replace("\xa0", " ")
    match = _DIGITS.search(text)
    if not match:
        return 0.0 if text in {"-", "\u2014", "\u2013"} else None
    digits = re.sub(r"\s", "", match.group())
    if _COMMA_DECIMAL.search(fmt):
        digits = digits.replace(".", "").replace(",", ".")
    number = float(digits.replace(",", "").rstrip("."))
    # The digits are kept exact: 24.6 at scale 9 is 24,600,000,000, not 24,600,000,000.000004.
    value = round(number * 10.0 ** int(str(tag.get("scale") or 0)), 6)
    return -value if tag.get("sign") == "-" else value


def read_facts(html: str) -> list[TaggedFact]:
    """Every tagged number of the report, each once although a report prints many of them twice."""
    soup = BeautifulSoup(html, "html.parser")
    contexts, units = _contexts(soup), _units(soup)
    facts: dict[TaggedFact, None] = {}
    for tag in soup.find_all(_local("nonfraction")):
        context = contexts.get(str(tag.get("contextref")))
        value = _value(tag)
        if context is None or value is None:
            continue
        unit = units.get(str(tag.get("unitref")), "")
        facts[
            TaggedFact(
                str(tag.get("name")), value, unit, context.start, context.end, context.members
            )
        ] = None
    return list(facts)


def labels(meta_links: Mapping[str, Any]) -> dict[str, str]:
    """Tag or member -> the company's own words for it, from the filing's MetaLinks.json.

    {"nue:SteelMillsMember": "Steel mills"}. The short form ("terse label") is what the
    report prints; "[Member]" at the end of the long form is a naming rule of XBRL."""
    out: dict[str, str] = {}
    for document in meta_links.get("instance", {}).values():
        for key, entry in document.get("tag", {}).items():
            languages: dict[str, Any] = entry.get("lang", {})
            roles: dict[str, str] = next(
                (words.get("role", {}) for words in languages.values()), {}
            )
            text = roles.get("terseLabel") or roles.get("label") or roles.get("verboseLabel")
            if text:
                name = str(key).replace("_", ":", 1)
                words = markup.unescape(str(text))  # "Structural Heart &amp; Aortic"
                out[name] = re.sub(r"\s*\[\w+\]$", "", words).strip()
    return out
