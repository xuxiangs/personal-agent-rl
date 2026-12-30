from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from ..utils import estimate_tokens

_QUOTE_EDGE = re.compile(r"^(?: |\.{3}|\u2026)+|(?: |\.{3}|\u2026)+$")


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def normalize_quote(text: str) -> str:
    return _QUOTE_EDGE.sub("", collapse_whitespace(text))


@dataclass
class EvidenceItem:
    id: str
    quote: str = ""
    why: str = ""
    confidence: float = 1.0


@dataclass
class EvidencePackage:
    items: list[EvidenceItem] = field(default_factory=list)
    brief: str = ""

    @classmethod
    def from_final(cls, final: dict) -> EvidencePackage:
        evidence = final.get("evidence", [])
        brief = final.get("brief", "")
        if not isinstance(evidence, list) or not isinstance(brief, str):
            raise TypeError("Evidence must be a list and brief must be text")
        items = []
        for raw in evidence:
            if isinstance(raw, str):
                raw = {"id": raw}
            if (
                not isinstance(raw, dict)
                or not isinstance(raw.get("id"), str)
                or not raw["id"]
            ):
                raise ValueError("Evidence items require a record ID")
            quote, why = raw.get("quote", ""), raw.get("why", "")
            if not isinstance(quote, str) or not isinstance(why, str):
                raise TypeError("Evidence quote and relevance must be text")
            confidence = raw.get("confidence", 1.0)
            if isinstance(confidence, bool) or not isinstance(
                confidence, (int, float, str)
            ):
                raise TypeError("Evidence confidence must be a number")
            try:
                confidence = float(confidence)
            except OverflowError as exc:
                raise ValueError("Evidence confidence must be finite") from exc
            if not math.isfinite(confidence):
                raise ValueError("Evidence confidence must be finite")
            items.append(EvidenceItem(raw["id"], quote, why, confidence))
        return cls(items=items, brief=brief)

    def ids(self) -> list[str]:
        return [i.id for i in self.items]

    def render(self) -> str:
        if not self.items and not self.brief:
            return ""
        lines = [f"Task brief: {self.brief or '(none)'}", "Evidence:"]
        if not self.items:
            lines.append("- (none)")
        for i in self.items:
            lines.append(f"- [{i.id}] {i.quote}" + (f" ({i.why})" if i.why else ""))
        return "\n".join(lines)

    def n_tokens(self) -> int:
        return estimate_tokens(self.render())

    def fake_ids(self, exists: Callable[[str], bool]) -> list[str]:
        return [i for i in self.ids() if not exists(i)]

    def bad_quotes(self, sources: dict[str, list[str]]) -> list[str]:
        bad = []
        for item in self.items:
            quote = normalize_quote(item.quote)
            if (
                item.id in sources
                and quote
                and not any(
                    quote in collapse_whitespace(source) for source in sources[item.id]
                )
            ):
                bad.append(item.id)
        return bad

    def clip(self, budget_tokens: int, max_quote_chars: int = 200) -> EvidencePackage:
        if type(budget_tokens) is not int or budget_tokens < 0:
            raise ValueError("Evidence budget must be a nonnegative integer")
        items = [
            EvidenceItem(i.id, i.quote[:max_quote_chars], i.why[:80], i.confidence)
            for i in self.items
        ]
        items.sort(key=lambda x: -x.confidence)
        pkg = EvidencePackage(items=[], brief=self.brief)
        if pkg.n_tokens() > budget_tokens:
            lo, hi = 0, len(self.brief)
            while lo < hi:
                middle = (lo + hi + 1) // 2
                pkg.brief = self.brief[:middle]
                if pkg.n_tokens() <= budget_tokens:
                    lo = middle
                else:
                    hi = middle - 1
            pkg.brief = self.brief[:lo]
        for item in items:
            pkg.items.append(item)
            while item.quote and pkg.n_tokens() > budget_tokens:
                item.quote = item.quote[: len(item.quote) // 2]
            if pkg.n_tokens() > budget_tokens:
                pkg.items.pop()
        return pkg
