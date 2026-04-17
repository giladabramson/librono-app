#!/usr/bin/env python3
import html
import json
from pathlib import Path

ROOT = Path("c:/Users/yoyo7/librono_app")
MANIFEST_PATH = ROOT / "generated_music" / "alchemist_lyria_manifest.json"
OUT_HTML = ROOT / "story_music_reader.html"


def main() -> int:
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"Manifest not found: {MANIFEST_PATH}")

    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not data:
        raise SystemExit("Manifest is empty")

    article_blocks = []
    options = []
    label_map_lines = []

    for idx, item in enumerate(data, start=1):
        track = item["file"]
        title = html.escape(str(item["title"]))
        text = html.escape(str(item["text"]))
        emotion = html.escape(str(item.get("emotion", "")))
        bpm = html.escape(str(item.get("bpm", "")))
        style = html.escape(str(item.get("style", "")))
        label = f"Segment {idx} - {title}"
        label_esc = html.escape(label)

        article_blocks.append(
            f'''      <article class="story" data-track-id="{track}">
        <h2>{idx}. {title}</h2>
        <p class="mood">{emotion} | {bpm} BPM | {style}</p>
        <p>{text}</p>
        <button type="button" data-track-id="{track}" data-label="{label_esc}">Play This Segment</button>
      </article>'''
        )

        options.append(f'        <option value="{track}">{idx}) {label_esc}</option>')
        label_map_lines.append(f"      '{track}': '{label_esc}'")

    first_track = data[0]["file"]
    first_label = f"Segment 1 - {data[0]['title']}"

    html_doc = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Story + Music Reader</title>
  <style>
    :root {{
      --bg: #f5f0e8;
      --card: #fffaf3;
      --ink: #2b241f;
      --muted: #6e6258;
      --accent: #7a4f2a;
      --line: #e5d8c7;
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      color: var(--ink);
      background:
        radial-gradient(circle at 15% 15%, #fff5df 0%, transparent 35%),
        radial-gradient(circle at 85% 20%, #f1e1c2 0%, transparent 30%),
        linear-gradient(180deg, #f8f2e8 0%, #f2e9dc 100%);
      min-height: 100vh;
    }}

    .layout {{
      display: grid;
      grid-template-columns: minmax(0, 1.5fr) minmax(320px, 0.9fr);
      gap: 18px;
      max-width: 1400px;
      margin: 0 auto;
      padding: 20px;
    }}

    .panel {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 14px;
      box-shadow: 0 8px 24px rgba(43, 36, 31, 0.06);
    }}

    .stories {{ padding: 18px; }}

    h1 {{ margin: 0 0 8px; font-size: 1.8rem; letter-spacing: 0.2px; }}

    .sub {{ margin: 0 0 16px; color: var(--muted); }}

    .story {{
      padding: 16px;
      border: 1px solid var(--line);
      border-radius: 12px;
      margin-bottom: 14px;
      background: #fffdfa;
    }}

    .story h2 {{ margin: 0 0 6px; font-size: 1.2rem; }}

    .mood {{ margin: 0 0 10px; color: var(--accent); font-size: 0.95rem; font-weight: 600; }}

    .story p {{ margin: 0 0 10px; line-height: 1.55; font-size: 1rem; }}

    .story button {{
      border: 0;
      background: var(--accent);
      color: #fff;
      padding: 8px 12px;
      border-radius: 8px;
      cursor: pointer;
      font-weight: 600;
    }}

    .story button:hover {{ background: #5f3e22; }}

    .player {{
      position: sticky;
      top: 16px;
      align-self: start;
      padding: 16px;
      height: fit-content;
    }}

    .now {{ margin: 0 0 10px; color: var(--muted); font-size: 0.95rem; }}

    .track {{ margin: 0 0 12px; font-size: 1.05rem; color: var(--ink); }}

    select {{
      width: 100%;
      border-radius: 8px;
      border: 1px solid var(--line);
      padding: 8px;
      margin-bottom: 12px;
      background: #fff;
      font-size: 0.95rem;
    }}

    audio {{ width: 100%; border-radius: 8px; margin-bottom: 12px; }}

    .meta {{ font-size: 0.9rem; color: var(--muted); line-height: 1.4; }}

    @media (max-width: 980px) {{
      .layout {{ grid-template-columns: 1fr; }}
      .player {{ position: static; }}
    }}
  </style>
</head>
<body>
  <main class="layout">
    <section class="panel stories">
      <h1>Story + Music Reader</h1>
      <p class="sub">The player auto-switches as you scroll. Each segment uses a connected suite cue (shared motif + palette) generated from section emotion.</p>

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

      <p class="meta">
        Source: Google Lyria generated clips from a section-aware prompt agent with a shared suite vibe.<br />
        Note: Each section has its own loopable generated background track.
      </p>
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
      if (!trackId || trackId === currentTrackId) {{
        return;
      }}
      currentTrackId = trackId;
      const wasPlaying = !audio.paused;
      audio.src = trackId;
      audio.load();
      label.textContent = labelMap[trackId] || trackId;
      select.value = trackId;
      if (wasPlaying) {{
        audio.play().catch(() => {{}});
      }}
    }}

    select.addEventListener('change', (e) => {{
      setTrack(e.target.value);
    }});

    document.querySelectorAll('button[data-track-id]').forEach((btn) => {{
      btn.addEventListener('click', () => {{
        setTrack(btn.dataset.trackId);
      }});
    }});

    const storySections = document.querySelectorAll('.story[data-track-id]');
    const observer = new IntersectionObserver(
      (entries) => {{
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible.length > 0) {{
          const trackId = visible[0].target.dataset.trackId;
          setTrack(trackId);
        }}
      }},
      {{
        threshold: [0.45, 0.7],
        rootMargin: '-8% 0px -35% 0px'
      }}
    );

    storySections.forEach((section) => observer.observe(section));
  </script>
</body>
</html>
'''

    OUT_HTML.write_text(html_doc, encoding="utf-8")
    print(f"Regenerated HTML: {OUT_HTML}")
    print(f"Sections: {len(data)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
