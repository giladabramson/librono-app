#!/usr/bin/env python3
"""Background-focused story-to-music test for 4 fixed segments.

This script is intentionally simple and deterministic for quick iteration.
It prefers ambient/instrumental/atmospheric tags from MusicSem semantic fields.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


TOKEN_RE = re.compile(r"[a-z0-9']+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "she", "so", "that", "the", "their", "them",
    "there", "they", "this", "to", "was", "we", "were", "what", "when", "which", "who",
    "will", "with", "you", "your",
}

POSITIVE_BG = {
    "ambient": 3,
    "atmospheric": 3,
    "instrumental": 3,
    "drone": 2,
    "calm": 2,
    "soothing": 2,
    "chill": 2,
    "background": 2,
    "cinematic": 2,
    "ethereal": 2,
    "melancholy": 2,
    "orchestral": 2,
    "piano": 1,
    "strings": 1,
    "slow": 1,
    "mood": 1,
}

NEGATIVE_BG = {
    "singer": 2,
    "lyrics": 2,
    "vocal": 2,
    "vocals": 2,
    "rap": 3,
    "aggressive": 2,
    "party": 2,
    "dancefloor": 2,
    "mosh": 2,
}

SEGMENTS: List[Tuple[str, str, Dict[str, int]]] = [
    (
        "The Silver Grove",
        (
            "The Mallorn trees did not shed their leaves like common oaks; they let them go one by one, like golden tears "
            "falling into glass-still water. Sacred silence, pale light, and the weight of ten thousand years created a long "
            "goodbye of profound beauty and grief."
        ),
        {"ethereal": 3, "ambient": 3, "calm": 3, "melancholy": 2, "atmospheric": 2, "strings": 1},
    ),
    (
        "The Sunken Citadel",
        (
            "A ruined basalt hall of forgotten kings, cracked obsidian, cold light on an empty throne, and the indifference "
            "of history. Majesty in ruin, hollow echoes, and vanished magic."
        ),
        {"cinematic": 3, "orchestral": 3, "instrumental": 2, "atmospheric": 2, "dark": 1, "epic": 2},
    ),
    (
        "The Dust-Choked Library",
        (
            "Sealed stacks of breathing books, whispering spells, blue ghost-light, and forbidden knowledge. Heavy academic "
            "silence, arcane melancholy, and the burden of ideas with no audience left."
        ),
        {"ambient": 3, "atmospheric": 3, "instrumental": 2, "drone": 2, "piano": 1, "melancholy": 2},
    ),
    (
        "The Ethereal Forge",
        (
            "A silent star-forge of ash and cold mithril, unfinished masterpieces, fading crystal light, and a heartbeat-like "
            "sea below. The unfinished symphony of abandoned craft and frozen potential."
        ),
        {"cinematic": 3, "ambient": 2, "instrumental": 3, "ethereal": 2, "orchestral": 2, "melancholy": 2},
    ),
]


@dataclass
class Track:
    unique_id: str
    song: str
    artist: str
    spotify_link: str
    thread: str
    semantic_text: str
    tokens: List[str]


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def parse_list_like(value: str) -> str:
    # Fast, robust normalization without ast dependency.
    if not value:
        return ""
    cleaned = value.replace("[", " ").replace("]", " ").replace("'", " ").replace('"', " ")
    cleaned = cleaned.replace(",", " ")
    return cleaned


def load_tracks(path: Path) -> List[Track]:
    rows: List[Track] = []
    seen = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = (row.get("unique_id") or "").strip()
            if not uid or uid in seen:
                continue
            seen.add(uid)

            fields = [
                row.get("song", ""),
                row.get("artist", ""),
                row.get("prompt", ""),
                parse_list_like(row.get("descriptive", "")),
                parse_list_like(row.get("contextual", "")),
                parse_list_like(row.get("situational", "")),
                parse_list_like(row.get("atmospheric", "")),
                parse_list_like(row.get("metadata", "")),
            ]
            semantic = " ".join(x for x in fields if x)
            toks = tokenize(semantic)
            if not toks:
                continue

            rows.append(
                Track(
                    unique_id=uid,
                    song=(row.get("song") or "").strip(),
                    artist=(row.get("artist") or "").strip(),
                    spotify_link=(row.get("spotify_link") or "").strip(),
                    thread=(row.get("thread") or "").strip(),
                    semantic_text=semantic.lower(),
                    tokens=toks,
                )
            )
    return rows


def build_idf(docs: Sequence[Track]) -> Dict[str, float]:
    df = defaultdict(int)
    for d in docs:
        for t in set(d.tokens):
            df[t] += 1
    n = len(docs)
    return {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}


def tfidf(tokens: Iterable[str], idf: Dict[str, float]) -> Dict[str, float]:
    c = Counter(tokens)
    total = sum(c.values()) or 1
    return {t: (n / total) * idf.get(t, 0.0) for t, n in c.items()}


def cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def keyword_score(text: str, weights: Dict[str, int]) -> int:
    score = 0
    for k, w in weights.items():
        if k in text:
            score += w
    return score


def recommend_for_segment(name: str, story: str, boosts: Dict[str, int], tracks: Sequence[Track], idf: Dict[str, float]) -> List[Tuple[float, Track]]:
    q_vec = tfidf(tokenize(story), idf)

    scored: List[Tuple[float, Track]] = []
    for tr in tracks:
        base = cos(q_vec, tfidf(tr.tokens, idf))
        pos = keyword_score(tr.semantic_text, POSITIVE_BG)
        neg = keyword_score(tr.semantic_text, NEGATIVE_BG)
        seg = keyword_score(tr.semantic_text, boosts)

        # Keep only clearly background-like candidates.
        if pos < 3:
            continue

        final = base + (0.018 * pos) + (0.016 * seg) - (0.012 * neg)
        if final > 0.10:
            scored.append((final, tr))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:5]


def main() -> None:
    dataset = Path("MusicSem/train.csv")
    tracks = load_tracks(dataset)
    idf = build_idf(tracks)

    out_md = [
        "# Background-Focused Story Music Test",
        "",
        "This run prefers ambient/instrumental/atmospheric candidates from MusicSem.",
        "",
    ]

    out_csv_rows = ["segment,rank,score,song,artist,unique_id,thread,spotify_link"]

    for title, story, boosts in SEGMENTS:
        picks = recommend_for_segment(title, story, boosts, tracks, idf)
        out_md.append(f"## {title}")
        out_md.append("")

        if not picks:
            out_md.append("No good background-style match found.")
            out_md.append("")
            continue

        for i, (score, tr) in enumerate(picks, start=1):
            out_md.append(
                f"{i}. {tr.song} - {tr.artist} | score={score:.4f} | unique_id={tr.unique_id} | thread={tr.thread}"
            )
            out_csv_rows.append(
                f'"{title}",{i},{score:.4f},"{tr.song}","{tr.artist}","{tr.unique_id}","{tr.thread}","{tr.spotify_link}"'
            )
        out_md.append("")

    Path("music_background_test_results.md").write_text("\n".join(out_md), encoding="utf-8")
    Path("music_background_test_results.csv").write_text("\n".join(out_csv_rows), encoding="utf-8")
    print("Wrote music_background_test_results.md")
    print("Wrote music_background_test_results.csv")


if __name__ == "__main__":
    main()
