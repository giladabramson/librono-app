#!/usr/bin/env python3
import argparse
import base64
import html
import json
import os
import re
import sys
from pathlib import Path

from google import genai
from google.genai import types

TEXT_MODEL = "gemini-2.5-flash"
MUSIC_MODEL = "lyria-3-clip-preview"

GLOBAL_VIBE = {
    "genre": "Victorian noir cinematic ambient",
    "tempo_anchor_bpm": 78,
    "shared_palette": [
        "felt piano",
        "low strings",
        "subtle clarinet",
        "soft tape hiss texture",
        "sub bass drones",
    ],
    "motif": "short descending three-note motif recurring in each cue",
    "mix_direction": "wide, restrained dynamics, dialogue-friendly background bed",
    "loop_requirement": "instrumental, seamless loopable background",
}

SPLITTER_SYSTEM = (
    "You are a narrative segmentation agent. You receive numbered paragraphs from one chapter. "
    "Return ONLY JSON array. Split into vibe-based contiguous sections. "
    "Each object keys: id, title, vibe, start_para, end_para. "
    "Rules: coverage starts at paragraph 1, no gaps, no overlaps, end at final paragraph, "
    "3-6 sections depending on length, keep section titles short."
)

PROMPT_AGENT_SYSTEM = (
    "You are a film-music prompt designer for loopable background music. "
    "Given section text and a global suite anchor, return strict JSON with keys: emotion, bpm, "
    "instrumentation, style, continuity_note, lyriaprompt. "
    "Rules: instrumental only, no vocals, seamless loopable background, 3-minute intent, concise and production-ready."
)


def first_audio_bytes(response) -> bytes:
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                data = inline_data.data
                if isinstance(data, bytes):
                    return data
                if isinstance(data, str):
                    try:
                        return base64.b64decode(data)
                    except Exception:
                        return data.encode("utf-8", errors="ignore")
    return b""


def extract_json(text: str):
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\[[\s\S]*\]|\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON found in model output")
    return json.loads(match.group(0))


def clean_chapter_text(raw: str) -> str:
    start_match = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK[\s\S]*?\*\*\*", raw)
    if start_match:
        raw = raw[start_match.end():]
    end_match = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK[\s\S]*", raw)
    if end_match:
        raw = raw[: end_match.start()]
    return raw


def extract_sherlock_chapter_one(raw: str) -> tuple[str, str]:
    text = clean_chapter_text(raw)

    start = re.search(r"^\s*I\.\s+A SCANDAL IN BOHEMIA\s*$", text, flags=re.MULTILINE)
    if not start:
        raise ValueError("Could not locate Chapter 1 heading 'I. A SCANDAL IN BOHEMIA'")

    # Find next story heading in all-caps roman numeral format.
    next_heading = re.search(r"^\s*II\.\s+THE RED-HEADED LEAGUE\s*$", text[start.end():], flags=re.MULTILINE)
    if not next_heading:
        raise ValueError("Could not locate Chapter 2 heading boundary")

    chapter_body = text[start.end(): start.end() + next_heading.start()].strip()
    title = "A Scandal in Bohemia"
    return title, chapter_body


def split_into_paragraphs(chapter_text: str) -> list[str]:
    chunks = re.split(r"\n\s*\n", chapter_text)
    paras = []
    for c in chunks:
        line = " ".join(x.strip() for x in c.splitlines() if x.strip())
        if len(line) < 25:
            continue
        # Skip pure section markers like "I." "II."
        if re.fullmatch(r"[IVXLCDM]+\.", line.strip()):
            continue
        paras.append(line)
    if not paras:
        raise ValueError("No usable paragraphs found")
    return paras


def segment_with_agent(client: genai.Client, paragraphs: list[str], target_sections: int) -> list[dict]:
    # Use compact paragraph previews to reduce token load for long chapters.
    numbered = "\n".join([f"P{i+1}: {p[:220]}" for i, p in enumerate(paragraphs)])
    prompt = (
        f"Target sections: {target_sections}.\n"
        f"Total paragraphs: {len(paragraphs)}\n"
        f"Paragraphs:\n{numbered}\n\n"
        "Return JSON array only."
    )
    sections = None
    last_error = None
    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=TEXT_MODEL,
                contents=[types.Content(role="user", parts=[types.Part(text=SPLITTER_SYSTEM + "\n\n" + prompt)])],
                config=types.GenerateContentConfig(temperature=0.2),
            )
            sections = extract_json(getattr(response, "text", ""))
            break
        except Exception as exc:
            last_error = exc
            print(f"Segmentation retry {attempt}/3 failed: {exc}")

    if sections is None:
        print("Segmentation model unavailable; using deterministic fallback split.")
        n = len(paragraphs)
        chunk = max(1, n // target_sections)
        fallback = []
        start = 1
        for i in range(1, target_sections + 1):
            end = n if i == target_sections else min(n, start + chunk - 1)
            fallback.append(
                {
                    "id": f"seg{i}",
                    "title": f"Section {i}",
                    "vibe": "Narrative transition",
                    "start_para": start,
                    "end_para": end,
                }
            )
            start = end + 1
        return fallback

    if not isinstance(sections, list) or not sections:
        raise ValueError("Splitter returned invalid sections")

    # Normalize and validate coverage.
    normalized = []
    for i, s in enumerate(sections, start=1):
        start_para = int(s.get("start_para", i))
        end_para = int(s.get("end_para", start_para))
        normalized.append(
            {
                "id": f"seg{i}",
                "title": str(s.get("title", f"Section {i}")),
                "vibe": str(s.get("vibe", "")),
                "start_para": start_para,
                "end_para": end_para,
            }
        )

    normalized.sort(key=lambda x: x["start_para"])

    # Force contiguous coverage if model output is messy.
    cursor = 1
    for idx, sec in enumerate(normalized):
        sec["start_para"] = max(cursor, sec["start_para"])
        if idx < len(normalized) - 1:
            next_start = max(sec["start_para"], normalized[idx + 1]["start_para"] - 1)
            sec["end_para"] = min(max(sec["end_para"], sec["start_para"]), next_start)
        else:
            sec["end_para"] = len(paragraphs)
        cursor = sec["end_para"] + 1

    if normalized[0]["start_para"] != 1:
        normalized[0]["start_para"] = 1
    normalized[-1]["end_para"] = len(paragraphs)

    return normalized


def build_music_prompt(client: genai.Client, section: dict, previous_continuity: str) -> dict:
    section_index = int(section["id"].replace("seg", ""))
    user_msg = (
        f"Global vibe JSON: {json.dumps(GLOBAL_VIBE)}\n"
        f"Section number: {section_index}\n"
        f"Section title: {section['title']}\n"
        f"Section vibe: {section['vibe']}\n"
        f"Previous continuity note: {previous_continuity}\n"
        f"Section text: {section['text']}\n\n"
        "Output JSON only."
    )

    response = client.models.generate_content(
        model=TEXT_MODEL,
        contents=[types.Content(role="user", parts=[types.Part(text=PROMPT_AGENT_SYSTEM + "\n\n" + user_msg)])],
        config=types.GenerateContentConfig(temperature=0.35),
    )

    data = extract_json(getattr(response, "text", ""))
    required = ["emotion", "bpm", "instrumentation", "style", "continuity_note", "lyriaprompt"]
    for key in required:
        if key not in data:
            raise ValueError(f"Prompt-agent missing key: {key}")

    anchor_prefix = (
        f"Connected suite anchor: {GLOBAL_VIBE['genre']}, tempo around {GLOBAL_VIBE['tempo_anchor_bpm']} BPM, "
        f"shared palette {', '.join(GLOBAL_VIBE['shared_palette'])}, motif: {GLOBAL_VIBE['motif']}. "
    )
    lyria_prompt = str(data["lyriaprompt"])
    if "connected suite anchor" not in lyria_prompt.lower():
        lyria_prompt = anchor_prefix + lyria_prompt

    suffix = " Instrumental only. No vocals. Seamless loopable 3-minute background track."
    if "instrumental" not in lyria_prompt.lower():
        lyria_prompt += " Instrumental only."
    if "loop" not in lyria_prompt.lower():
        lyria_prompt += " Seamless loopable."
    if "background" not in lyria_prompt.lower():
        lyria_prompt += " Background music bed."
    if "3-minute" not in lyria_prompt.lower() and "3 minute" not in lyria_prompt.lower():
        lyria_prompt += " 3-minute structure."

    data["lyriaprompt"] = lyria_prompt.strip() + suffix
    return data


def generate_track(client: genai.Client, prompt: str, out_path: Path) -> int:
    attempts = [
        prompt,
        prompt + " Keep arrangement sparse and simple.",
        "Create a Victorian noir cinematic ambient instrumental loop, seamless and background-only, no vocals.",
    ]

    audio_bytes = b""
    last_error = None
    for i, attempt_prompt in enumerate(attempts, start=1):
        try:
            response = client.models.generate_content(
                model=MUSIC_MODEL,
                contents=attempt_prompt,
                config=types.GenerateContentConfig(response_modalities=["AUDIO"]),
            )
            audio_bytes = first_audio_bytes(response)
            if audio_bytes:
                break
            last_error = RuntimeError("No audio bytes")
            print(f"Retry {i}/{len(attempts)}: empty audio, retrying...")
        except Exception as exc:
            last_error = exc
            print(f"Retry {i}/{len(attempts)} failed: {exc}")

    if not audio_bytes:
        raise RuntimeError(f"Unable to generate track: {last_error}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio_bytes)
    return out_path.stat().st_size


def render_html(manifest: list[dict], chapter_title: str, out_html: Path) -> None:
    article_blocks = []
    options = []
    label_map_lines = []

    for idx, item in enumerate(manifest, start=1):
        track = item["file"]
        title = html.escape(item["title"])
        vibe = html.escape(item.get("vibe", ""))
        emotion = html.escape(str(item.get("emotion", "")))
        bpm = html.escape(str(item.get("bpm", "")))
        style = html.escape(str(item.get("style", "")))
        text = html.escape(item["text"])
        label = f"Segment {idx} - {title}"
        label_esc = html.escape(label)

        article_blocks.append(
            f'''      <article class="story" data-track-id="{track}">
        <h2>{idx}. {title}</h2>
        <p class="mood">{vibe} | {emotion} | {bpm} BPM | {style}</p>
        <p>{text}</p>
        <button type="button" data-track-id="{track}" data-label="{label_esc}">Play This Segment</button>
      </article>'''
        )
        options.append(f'        <option value="{track}">{idx}) {label_esc}</option>')
        label_map_lines.append(f"      '{track}': '{label_esc}'")

    first_track = manifest[0]["file"]
    first_label = f"Segment 1 - {manifest[0]['title']}"

    html_doc = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(chapter_title)} + Music Reader</title>
  <style>
    :root {{ --bg:#f5f0e8; --card:#fffaf3; --ink:#2b241f; --muted:#6e6258; --accent:#7a4f2a; --line:#e5d8c7; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font-family: Georgia, "Times New Roman", serif; color:var(--ink); background:radial-gradient(circle at 15% 15%, #fff5df 0%, transparent 35%),radial-gradient(circle at 85% 20%, #f1e1c2 0%, transparent 30%),linear-gradient(180deg,#f8f2e8 0%,#f2e9dc 100%); min-height:100vh; }}
    .layout {{ display:grid; grid-template-columns:minmax(0,1.5fr) minmax(320px,0.9fr); gap:18px; max-width:1400px; margin:0 auto; padding:20px; }}
    .panel {{ background:var(--card); border:1px solid var(--line); border-radius:14px; box-shadow:0 8px 24px rgba(43,36,31,0.06); }}
    .stories {{ padding:18px; }}
    h1 {{ margin:0 0 8px; font-size:1.8rem; }}
    .sub {{ margin:0 0 16px; color:var(--muted); }}
    .story {{ padding:16px; border:1px solid var(--line); border-radius:12px; margin-bottom:14px; background:#fffdfa; }}
    .story h2 {{ margin:0 0 6px; font-size:1.2rem; }}
    .mood {{ margin:0 0 10px; color:var(--accent); font-size:0.95rem; font-weight:600; }}
    .story p {{ margin:0 0 10px; line-height:1.55; font-size:1rem; }}
    .story button {{ border:0; background:var(--accent); color:#fff; padding:8px 12px; border-radius:8px; cursor:pointer; font-weight:600; }}
    .story button:hover {{ background:#5f3e22; }}
    .player {{ position:sticky; top:16px; align-self:start; padding:16px; height:fit-content; }}
    .now {{ margin:0 0 10px; color:var(--muted); font-size:0.95rem; }}
    .track {{ margin:0 0 12px; font-size:1.05rem; color:var(--ink); }}
    select {{ width:100%; border-radius:8px; border:1px solid var(--line); padding:8px; margin-bottom:12px; background:#fff; font-size:0.95rem; }}
    audio {{ width:100%; border-radius:8px; margin-bottom:12px; }}
    .meta {{ font-size:0.9rem; color:var(--muted); line-height:1.4; }}
    @media (max-width:980px) {{ .layout {{ grid-template-columns:1fr; }} .player {{ position:static; }} }}
  </style>
</head>
<body>
  <main class="layout">
    <section class="panel stories">
      <h1>{html.escape(chapter_title)}</h1>
      <p class="sub">Auto-switched, connected-suite Lyria background tracks per vibe section.</p>
{chr(10).join(article_blocks)}
    </section>
    <aside class="panel player">
      <p class="now">Now reading with:</p>
      <h3 class="track" id="trackLabel">{html.escape(first_label)}</h3>
      <label for="trackSelect">Choose segment track</label>
      <select id="trackSelect">
{chr(10).join(options)}
      </select>
      <audio id="bgAudio" controls loop preload="metadata">
        <source src="{first_track}" type="audio/mpeg" />
      </audio>
      <p class="meta">Source: Gemini segmentation + prompt agent + Google Lyria audio generation. Each section is tied via a shared suite anchor.</p>
    </aside>
  </main>
  <script>
    const select = document.getElementById('trackSelect');
    const audio = document.getElementById('bgAudio');
    const label = document.getElementById('trackLabel');
    const labelMap = {{
{',\n'.join(label_map_lines)}
    }};
    let currentTrackId = select.value;
    function setTrack(trackId) {{
      if (!trackId || trackId === currentTrackId) return;
      currentTrackId = trackId;
      const wasPlaying = !audio.paused;
      audio.src = trackId;
      audio.load();
      label.textContent = labelMap[trackId] || trackId;
      select.value = trackId;
      if (wasPlaying) audio.play().catch(() => {{}});
    }}
    select.addEventListener('change', (e) => setTrack(e.target.value));
    document.querySelectorAll('button[data-track-id]').forEach((btn) => btn.addEventListener('click', () => setTrack(btn.dataset.trackId)));
    const storySections = document.querySelectorAll('.story[data-track-id]');
    const observer = new IntersectionObserver((entries) => {{
      const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio);
      if (visible.length > 0) setTrack(visible[0].target.dataset.trackId);
    }}, {{ threshold:[0.45,0.7], rootMargin:'-8% 0px -35% 0px' }});
    storySections.forEach((section) => observer.observe(section));
  </script>
</body>
</html>'''

    out_html.write_text(html_doc, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chapter -> sections -> Lyria tracks -> HTML")
    parser.add_argument("--chapter-file", required=True, help="Path to source text file")
    parser.add_argument("--chapter-number", type=int, default=1, help="Chapter number (currently used for Sherlock extraction)")
    parser.add_argument("--output-prefix", default="sherlock_ch1", help="Prefix for output files")
    parser.add_argument("--target-sections", type=int, default=4, help="Desired number of vibe sections")
    args = parser.parse_args()

    if args.chapter_number != 1:
        print("Note: current extractor is tuned for Sherlock Chapter 1 in Adventures text.")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY is not set")
        return 1

    chapter_path = Path(args.chapter_file)
    if not chapter_path.exists():
        print(f"ERROR: chapter file not found: {chapter_path}")
        return 1

    client = genai.Client(api_key=api_key)
    raw = chapter_path.read_text(encoding="utf-8", errors="ignore")
    chapter_title, chapter_text = extract_sherlock_chapter_one(raw)
    paragraphs = split_into_paragraphs(chapter_text)

    print(f"Chapter: {chapter_title}")
    print(f"Paragraphs: {len(paragraphs)}")

    sections = segment_with_agent(client, paragraphs, args.target_sections)
    for sec in sections:
        start = sec["start_para"] - 1
        end = sec["end_para"]
        sec["text"] = "\n\n".join(paragraphs[start:end])

    out_dir = Path("generated_music")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    previous_continuity = "Opening cue establishes detective-noir tonal DNA."

    for idx, sec in enumerate(sections, start=1):
        print(f"\n[{idx}/{len(sections)}] {sec['title']} ({sec['start_para']}-{sec['end_para']})")
        spec = build_music_prompt(client, sec, previous_continuity)
        out_file = out_dir / f"{args.output_prefix}_{sec['id']}.mp3"
        print(f"Generating: {out_file}")
        size = generate_track(client, spec["lyriaprompt"], out_file)

        item = {
            "id": sec["id"],
            "title": sec["title"],
            "vibe": sec["vibe"],
            "start_para": sec["start_para"],
            "end_para": sec["end_para"],
            "text": sec["text"],
            "emotion": spec["emotion"],
            "bpm": spec["bpm"],
            "instrumentation": spec["instrumentation"],
            "style": spec["style"],
            "continuity_note": spec["continuity_note"],
            "lyria_prompt": spec["lyriaprompt"],
            "file": str(out_file).replace("\\", "/"),
            "bytes": size,
        }
        manifest.append(item)
        previous_continuity = str(spec["continuity_note"])
        print(f"Saved: {out_file} ({size} bytes)")

    manifest_path = out_dir / f"{args.output_prefix}_manifest.json"
    sections_path = out_dir / f"{args.output_prefix}_sections.json"
    html_path = Path(f"{args.output_prefix}_reader.html")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sections_path.write_text(json.dumps(sections, indent=2), encoding="utf-8")
    render_html(manifest, f"Sherlock Holmes Chapter 1: {chapter_title}", html_path)

    print(f"\nWrote manifest: {manifest_path}")
    print(f"Wrote sections: {sections_path}")
    print(f"Wrote HTML: {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
