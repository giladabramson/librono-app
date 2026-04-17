#!/usr/bin/env python3
"""Run a simple base test: map 4 story segments to music from MusicSem.

Output:
- music_base_test_results.md (easy-to-read combined report)
"""

from __future__ import annotations

from pathlib import Path

from story_to_music_matcher import load_dataset, recommend_tracks


SEGMENTS = [
    (
        "The Silver Grove (Nature and Elven Melancholy)",
        """
        The Mallorn trees did not shed their leaves like common oaks; they let them go one by one, like golden tears
        falling into the glass-still waters of the basin. Here, the air tasted of ancient starlight and pressed flowers,
        a sweetness so sharp it felt like a grief. There were no birds in the Silver Grove, for the silence was too
        sacred to be broken by anything as trivial as a song. The light did not seem to come from the sun, but rather
        radiated from the white bark of the trees themselves, casting long, pale shadows that never moved.

        The atmosphere was one of The Long Goodbye. It was not the sadness of a funeral, but the sadness of a sunset
        that lasted for a century. It was a place of profound beauty that had simply run out of time.
        """,
    ),
    (
        "The Sunken Citadel (Epic Ruin and Lost Kings)",
        """
        The Great Hall of Orod-Naar was once the beating heart of a kingdom that defied the clouds, but now it belonged
        to the lichen and the mountain mist. The massive basalt pillars, carved with the lineage of seven forgotten kings,
        lay like toppled giants across a floor of cracked obsidian. A single shaft of light pierced the gloom through a hole
        in the vaulted ceiling, illuminating a throne that sat empty.

        The atmosphere was Majesty in Ruin. There was no malice here, only the crushing indifference of history.
        The magic had not been driven out; it had simply evaporated.
        """,
    ),
    (
        "The Dust-Choked Library (Academic and Arcane Melancholy)",
        """
        The Restricted Section of the Spire had been sealed since the Great Cleansing, and the air inside had become a
        thick, ink-scented soup. Thousands of leather-bound volumes lined the shelves, their spines cracked and bleeding
        gold leaf onto the floor. These were not ordinary books; they breathed.

        The atmosphere was one of Forbidden Knowledge. It felt like a secret kept too long, a truth that had turned
        into a burden. To walk between the shelves was to feel thousands of invisible eyes watching you.
        """,
    ),
    (
        "The Ethereal Forge (Craft and Mythic Melancholy)",
        """
        At the edge of the world, where the stars meet the sea, stood the Forge of the Star-Smiths. The bellows were
        silent, and the great anvil of white mithril sat cold under a layer of fine, silver ash. The walls were lined
        with armor that no man could wear and swords that had never tasted blood.

        The atmosphere was The Unfinished Symphony. It was the sadness of the craftsman who realizes his finest work
        will never be used. It was a place of infinite potential frozen in the exact moment of its abandonment.
        """,
    ),
]


def main() -> None:
    dataset = Path("MusicSem/train.csv")
    if not dataset.exists():
        raise FileNotFoundError(f"Missing dataset: {dataset}")

    docs = load_dataset(dataset)

    lines: list[str] = []
    lines.append("# Story to Music Base Test Results")
    lines.append("")
    lines.append("Using MusicSem train set and simple TF-IDF matching.")
    lines.append("")

    for idx, (title, text) in enumerate(SEGMENTS, start=1):
        results = recommend_tracks(text, docs, top_k=5)
        lines.append(f"## {idx}. {title}")
        lines.append("")

        if not results:
            lines.append("No matches found.")
            lines.append("")
            continue

        lines.append("Top matches:")
        lines.append("")
        for rank, (score, doc) in enumerate(results, start=1):
            lines.append(
                f"{rank}. {doc.song} - {doc.artist} | score={score:.4f} | {doc.spotify_link}"
            )
        lines.append("")

        best_score, best_doc = results[0]
        lines.append(
            f"Recommended pick: {best_doc.song} - {best_doc.artist} (score={best_score:.4f})"
        )
        lines.append("")

    out_file = Path("music_base_test_results.md")
    out_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
