"""Statements as numbered sentences, so every claim can point to exact text ("2025-03-12.S4")."""
from __future__ import annotations

import csv
import difflib
import html
import re
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
STATEMENTS = DATA / "statements"
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def parse(text: str) -> dict:
    meta, body, in_body = {}, [], False
    for line in text.splitlines():
        m = re.match(r"^(\w+):\s*(.+)$", line)
        if not in_body and m:
            meta[m[1]] = m[2].strip()
        elif line.strip() or in_body:
            in_body = True
            body.append(line)
    sents = [s.strip() for s in _SPLIT.split(" ".join(" ".join(body).split())) if s.strip()]
    return {**meta, "sentences": sents}


class Corpus:
    def __init__(self, folder: str | Path = STATEMENTS):
        self.docs = {p.stem: parse(p.read_text()) for p in sorted(Path(folder).glob("*.md"))}

    def ids(self) -> list[str]:
        return sorted(self.docs)

    def get(self, sid: str) -> dict:
        return self.docs[sid]

    def sentence(self, ref: str) -> str | None:
        """'2025-03-12.S4' -> sentence text (S1 is the first sentence)."""
        m = re.match(r"^(\d{4}-\d{2}-\d{2})\.S(\d+)$", ref or "")
        if not m or m[1] not in self.docs:
            return None
        sents = self.docs[m[1]]["sentences"]
        i = int(m[2]) - 1
        return sents[i] if 0 <= i < len(sents) else None

    def diff(self, a: str, b: str, threshold: float = 0.4) -> dict:
        """Align sentences by word similarity: edited pairs, removed sentences, added sentences."""
        sa, sb = self.docs[a]["sentences"], self.docs[b]["sentences"]
        pairs = sorted(((difflib.SequenceMatcher(a=norm(x).split(), b=norm(y).split()).ratio(), i, j)
                        for i, x in enumerate(sa) for j, y in enumerate(sb)), reverse=True)
        used_a, used_b, edited, same = set(), set(), [], 0
        for r, i, j in pairs:
            if r < threshold:
                break
            if i in used_a or j in used_b:
                continue
            used_a.add(i); used_b.add(j)
            if norm(sa[i]) == norm(sb[j]):
                same += 1
            else:
                edited.append({"from": {"ref": f"{a}.S{i + 1}", "text": sa[i]},
                               "to": {"ref": f"{b}.S{j + 1}", "text": sb[j]}, "similarity": round(r, 2)})
        return {"from": a, "to": b, "unchanged_sentences": same,
                "edited": sorted(edited, key=lambda e: e["from"]["ref"]),
                "removed": [{"ref": f"{a}.S{i + 1}", "text": x} for i, x in enumerate(sa) if i not in used_a],
                "added": [{"ref": f"{b}.S{j + 1}", "text": y} for j, y in enumerate(sb) if j not in used_b]}


def market() -> dict[str, dict]:
    with (DATA / "market.csv").open() as f:
        return {r["date"]: {k: float(v) for k, v in r.items() if k != "date"} for r in csv.DictReader(f)}


def fetch_statement(url: str, date: str, folder: Path = STATEMENTS) -> Path:  # pragma: no cover - network
    """Save a real statement page as plain text for analysis (you are responsible for usage rights)."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "replace")
    raw = re.sub(r"(?is)<(script|style|nav|header|footer).*?</\1>", " ", raw)
    text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))
    out = folder / f"{date}.md"
    out.write_text(f"date: {date}\nsource: {url}\n\n{' '.join(text.split())}\n")
    return out
