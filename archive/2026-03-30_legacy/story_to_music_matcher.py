#!/usr/bin/env python3
"""Match a story segment to music tracks from the MusicSem dataset.

Usage examples:
  python story_to_music_matcher.py --story "A calm rainy night in the city" --top-k 10
  python story_to_music_matcher.py --story-file my_story.txt --dataset MusicSem/train.csv --top-k 5
"""

from __future__ import annotations

import argparse
import ast
import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple


TOKEN_RE = re.compile(r"[a-z0-9']+")

# Small stopword list to reduce noise while keeping descriptive words.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "she", "so", "that", "the", "their", "them",
    "there", "they", "this", "to", "was", "we", "were", "what", "when", "which", "who",
    "will", "with", "you", "your",
}


@dataclass
class TrackDoc:
    unique_id: str
    song: str
    artist: str
    spotify_link: str
    thread: str
    text: str
    tokens: List[str]


def parse_list_field(value: str) -> List[str]:
    """Parse serialized list fields in the CSV, fallback to raw text if needed."""
    if not value:
        return []
    value = value.strip()
    if not value:
        return []

    try:
        parsed = ast.literal_eval(value)
    except Exception:
        return [value]

    if isinstance(parsed, list):
        out: List[str] = []
        for item in parsed:
            if isinstance(item, (list, tuple)):
                out.extend(str(x) for x in item if x is not None)
            elif item is not None:
                out.append(str(item))
        return out

    return [str(parsed)]


def tokenize(text: str) -> List[str]:
    raw = TOKEN_RE.findall(text.lower())
    return [tok for tok in raw if tok not in STOPWORDS and len(tok) > 1]


def build_track_text(row: Dict[str, str]) -> str:
    parts: List[str] = []

    # Core identifiers.
    parts.extend([
        row.get("song", ""),
        row.get("artist", ""),
        row.get("thread", ""),
    ])

    # Semantic fields curated by the dataset.
    for key in ("prompt", "descriptive", "contextual", "situational", "atmospheric", "metadata"):
        value = row.get(key, "")
        if key in {"descriptive", "contextual", "situational", "atmospheric", "metadata"}:
            parts.extend(parse_list_field(value))
        else:
            parts.append(value)

    return " ".join(x for x in parts if x)


def load_dataset(path: Path) -> List[TrackDoc]:
    docs: List[TrackDoc] = []
    seen: Set[str] = set()

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            unique_id = (row.get("unique_id") or "").strip()
            if not unique_id:
                continue

            # MusicSem may repeat the same track under multiple discussions.
            # Keep first occurrence to avoid duplicate recommendations.
            if unique_id in seen:
                continue
            seen.add(unique_id)

            combined_text = build_track_text(row)
            toks = tokenize(combined_text)
            if not toks:
                continue

            docs.append(
                TrackDoc(
                    unique_id=unique_id,
                    song=(row.get("song") or "").strip(),
                    artist=(row.get("artist") or "").strip(),
                    spotify_link=(row.get("spotify_link") or "").strip(),
                    thread=(row.get("thread") or "").strip(),
                    text=combined_text,
                    tokens=toks,
                )
            )

    return docs


def build_idf(docs: Sequence[TrackDoc]) -> Dict[str, float]:
    n_docs = len(docs)
    df: Dict[str, int] = defaultdict(int)

    for doc in docs:
        for tok in set(doc.tokens):
            df[tok] += 1

    # Smoothed IDF to avoid division by zero and excessive extremes.
    return {tok: math.log((1 + n_docs) / (1 + freq)) + 1.0 for tok, freq in df.items()}


def tfidf_vector(tokens: Iterable[str], idf: Dict[str, float]) -> Dict[str, float]:
    counts = Counter(tokens)
    total = sum(counts.values()) or 1
    vec: Dict[str, float] = {}

    for tok, cnt in counts.items():
        tf = cnt / total
        vec[tok] = tf * idf.get(tok, 0.0)

    return vec


def cosine_similarity(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0

    # Iterate over smaller vector for faster dot product.
    if len(a) > len(b):
        a, b = b, a

    dot = sum(weight * b.get(tok, 0.0) for tok, weight in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


def recommend_tracks(story_segment: str, docs: Sequence[TrackDoc], top_k: int) -> List[Tuple[float, TrackDoc]]:
    idf = build_idf(docs)
    doc_vecs = [(doc, tfidf_vector(doc.tokens, idf)) for doc in docs]

    query_tokens = tokenize(story_segment)
    query_vec = tfidf_vector(query_tokens, idf)

    scored: List[Tuple[float, TrackDoc]] = []
    for doc, vec in doc_vecs:
        score = cosine_similarity(query_vec, vec)
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def read_story_arg(story: str | None, story_file: str | None) -> str:
    if story and story.strip():
        return story.strip()

    if story_file:
        content = Path(story_file).read_text(encoding="utf-8")
        if content.strip():
            return content.strip()

    raise ValueError("Provide either --story or --story-file with non-empty text.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Match a story segment to music tracks.")
    parser.add_argument("--dataset", default="MusicSem/train.csv", help="Path to MusicSem CSV file")
    parser.add_argument("--story", default=None, help="Story segment text")
    parser.add_argument("--story-file", default=None, help="Path to a text file containing the story segment")
    parser.add_argument("--top-k", type=int, default=10, help="Number of recommendations")
    args = parser.parse_args()

    story_segment = read_story_arg(args.story, args.story_file)
    dataset_path = Path(args.dataset)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    docs = load_dataset(dataset_path)
    if not docs:
        raise RuntimeError("No valid tracks were loaded from dataset.")

    results = recommend_tracks(story_segment, docs, max(1, args.top_k))

    if not results:
        print("No matching tracks found. Try a longer story segment with mood/context words.")
        return

    print(f"Story: {story_segment}\n")
    print(f"Top {len(results)} matches:\n")

    for i, (score, doc) in enumerate(results, start=1):
        print(f"{i}. {doc.song} - {doc.artist}")
        print(f"   score: {score:.4f}")
        if doc.spotify_link:
            print(f"   spotify: {doc.spotify_link}")
        if doc.thread:
            print(f"   source thread: {doc.thread}")
        print()


if __name__ == "__main__":
    main()
