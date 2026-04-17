#!/usr/bin/env python3
import argparse
import base64
import html
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from google import genai
from google.genai import types

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

TEXT_MODEL = "gemini-2.5-flash"
LYRIA_MODEL = "lyria-3-clip-preview"
ACE_DEFAULT_MODEL = "fal-ai/ace-step"

GLOBAL_VIBE = {
    "genre": "dark fantasy cinematic ambient",
    "tempo_anchor_bpm": 84,
    "shared_palette": [
        "low strings",
        "felt piano",
        "sub bass drones",
        "metallic percussion textures",
        "breathy ambient pads",
    ],
    "motif": "short descending motif returning in every cue",
    "mix_direction": "wide, moody, restrained, dialogue-friendly background bed",
    "loop_requirement": "instrumental, seamless, loopable, 3-minute intent",
}

BACKGROUND_PROFILES = {
    "subtle": {
        "mix_direction": "very gentle, low-intrusion, dialogue-friendly background bed",
        "directive": (
            "Keep the music understated and background-first. Avoid dominant hooks,"
            " avoid loud transients, and keep rhythmic energy restrained."
        ),
    },
    "balanced": {
        "mix_direction": "restrained, supportive, cinematic background bed",
        "directive": (
            "Keep the cue supportive and readable in the background. Moderate dynamics"
            " are allowed, but avoid an in-your-face lead."
        ),
    },
    "present": {
        "mix_direction": "present but controlled, still background-appropriate",
        "directive": (
            "Allow stronger rhythmic and melodic presence while staying instrumental"
            " and suitable under narration."
        ),
    },
}

SPLITTER_SYSTEM = (
    "You are a narrative segmentation agent. You receive contiguous paragraphs from a single episode or chapter. "
    "Return ONLY JSON array. Split into vibe-based contiguous sections. "
    "Each object keys: id, title, vibe, start_para, end_para. "
    "Rules: coverage starts at paragraph 1, no gaps, no overlaps, end at final paragraph, "
    "3-6 sections depending on length, keep section titles short, favor emotional beats and action changes."
)

PROMPT_AGENT_SYSTEM = (
    "You are a film-music prompt designer for loopable background music. "
    "Given section text and a global suite anchor, return strict JSON with keys: emotion, bpm, "
    "instrumentation, style, continuity_note, lyriaprompt. "
    "Rules: instrumental only, no vocals, seamless loopable background, 3-minute intent, concise and production-ready. "
    "Prioritize background utility over foreground spectacle: music may be very gentle and not always obvious."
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


def load_source_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        if PdfReader is None:
            raise RuntimeError("pypdf is not installed; cannot read PDF")
        reader = PdfReader(str(path))
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts)
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_episode(raw: str, start_marker: str, end_marker: str) -> tuple[str, str]:
    start_idx = raw.find(start_marker)
    if start_idx < 0:
        raise ValueError(f"Start marker not found: {start_marker}")
    end_idx = raw.find(end_marker, start_idx + len(start_marker))
    if end_idx < 0:
        raise ValueError(f"End marker not found: {end_marker}")
    return raw[start_idx:end_idx].strip(), raw[start_idx:end_idx].strip()


def split_into_paragraphs(text: str) -> list[str]:
    raw_paras = re.split(r"\n\s*\n", text)
    paras = []
    for para in raw_paras:
        cleaned = " ".join(x.strip() for x in para.splitlines() if x.strip())
        cleaned = re.sub(r"^\s*[IVXLCDM]+\.\s*$", "", cleaned).strip()
        if len(cleaned) < 20:
            continue
        if cleaned.startswith("Sanderson/"):
            continue
        paras.append(cleaned)
    if not paras:
        raise ValueError("No usable paragraphs found")
    return paras


def summarize_section(section_text: str, section_index: int) -> dict:
    lowered = section_text.lower()

    # Ordered prologue beat map for Warbreaker when the model is unavailable.
    prologue_ordered = {
        1: {
            "title": "Prison Tension",
            "vibe": "Confinement & Threat",
            "emotion": "cold tension, danger, restrained anger",
            "bpm": 74,
            "instrumentation": "low strings, felt piano, distant metallic percussion, sub bass drones",
            "style": "dark fantasy suspense ambient",
            "continuity_note": "The scene establishes the prison trap and Vasher's controlled, dangerous stillness.",
            "lyriaprompt": "A dark fantasy suspense ambient cue with low strings, felt piano, distant metallic percussion, and sub bass drones. Keep it restrained, tense, and motionless on the surface, with a subtle pulse underneath."
        },
        2: {
            "title": "Awakening and Escape",
            "vibe": "Magic & Precision",
            "emotion": "focused urgency, controlled power, stealth",
            "bpm": 82,
            "instrumentation": "felt piano, low strings, breathy pads, soft ticking percussion, muted metallic textures",
            "style": "magical stealth ambient",
            "continuity_note": "Vasher uses Awakening and careful motion to recover his keys and regain Breath.",
            "lyriaprompt": "A magical stealth ambient cue with felt piano, low strings, breathy pads, soft ticking percussion, and muted metallic textures. The mood should feel precise, secretive, and quietly urgent."
        },
        3: {
            "title": "The Bargain in the Cell",
            "vibe": "Interrogation & Deal",
            "emotion": "grim negotiation, moral weight, controlled menace",
            "bpm": 78,
            "instrumentation": "low strings, tense piano stabs, sub bass drones, sparse metallic hits, breath-like pads",
            "style": "tense cinematic fantasy ambient",
            "continuity_note": "Vasher confronts Vahr and forces a brutal bargain over Breath and death.",
            "lyriaprompt": "A tense cinematic fantasy ambient cue with low strings, tense piano stabs, sub bass drones, sparse metallic hits, and breath-like pads. Keep it dark, controlled, and morally heavy, as if the room is holding its breath."
        },
        4: {
            "title": "Blood and Nightblood",
            "vibe": "Violent Escape",
            "emotion": "violence, resolve, grim efficiency",
            "bpm": 96,
            "instrumentation": "deep percussion, low brass hits, distorted strings, bass drones, sharp metallic accents",
            "style": "cinematic action ambient",
            "continuity_note": "The escape turns lethal as Nightblood enters the scene and the prison becomes a kill zone.",
            "lyriaprompt": "A cinematic action ambient cue with deep percussion, low brass hits, distorted strings, bass drones, and sharp metallic accents. It should feel fast, grim, and relentlessly forward-driving while staying instrumental and loopable."
        },
    }

    if section_index in prologue_ordered:
        ordered = prologue_ordered[section_index].copy()
        if section_index == 2 and not any(word in lowered for word in ["key", "cloak", "awaken", "breath", "command", "straw"]):
            ordered["title"] = "Awakening and Escape"
        return ordered

    if any(word in lowered for word in ["prison", "guard", "cell", "dungeon", "hang"]):
        return {
            "title": "Prison Tension",
            "vibe": "Confinement & Threat",
            "emotion": "cold tension, danger, restrained anger",
            "bpm": 74,
            "instrumentation": "low strings, felt piano, distant metallic percussion, sub bass drones",
            "style": "dark fantasy suspense ambient",
            "continuity_note": "The scene establishes the prison trap and Vasher's controlled, dangerous stillness.",
            "lyriaprompt": "A dark fantasy suspense ambient cue with low strings, felt piano, distant metallic percussion, and sub bass drones. Keep it restrained, tense, and motionless on the surface, with a subtle pulse underneath."
        }

    if any(word in lowered for word in ["key", "cloak", "awaken", "breath", "command", "straw"]):
        return {
            "title": "Awakening and Escape",
            "vibe": "Magic & Precision",
            "emotion": "focused urgency, controlled power, stealth",
            "bpm": 82,
            "instrumentation": "felt piano, low strings, breathy pads, soft ticking percussion, muted metallic textures",
            "style": "magical stealth ambient",
            "continuity_note": "Vasher uses Awakening and careful motion to recover his keys and regain Breath.",
            "lyriaprompt": "A magical stealth ambient cue with felt piano, low strings, breathy pads, soft ticking percussion, and muted metallic textures. The mood should feel precise, secretive, and quietly urgent."
        }

    if any(word in lowered for word in ["blood", "kill", "dead", "hallway", "escape", "nightblood", "sword"]):
        return {
            "title": "Blood and Nightblood",
            "vibe": "Violent Escape",
            "emotion": "violence, resolve, grim efficiency",
            "bpm": 96,
            "instrumentation": "deep percussion, low brass hits, distorted strings, bass drones, sharp metallic accents",
            "style": "cinematic action ambient",
            "continuity_note": "The escape turns lethal as Nightblood enters the scene and the prison becomes a kill zone.",
            "lyriaprompt": "A cinematic action ambient cue with deep percussion, low brass hits, distorted strings, bass drones, and sharp metallic accents. It should feel fast, grim, and relentlessly forward-driving while staying instrumental and loopable."
        }

    return {
        "title": f"Section {section_index}",
        "vibe": "Transition",
        "emotion": "unease and forward motion",
        "bpm": 80,
        "instrumentation": "low strings, felt piano, subtle drones, restrained percussion",
        "style": "dark cinematic ambient",
        "continuity_note": "A transitional episode beat connecting the suite.",
        "lyriaprompt": "A dark cinematic ambient cue with low strings, felt piano, subtle drones, and restrained percussion. Keep it seamless, instrumental, and loopable."
    }


def segment_with_agent(client: genai.Client, paragraphs: list[str], target_sections: int) -> list[dict]:
    numbered = "\n".join([f"P{i+1}: {p[:220]}" for i, p in enumerate(paragraphs)])
    prompt = (
        f"Target sections: {target_sections}.\n"
        f"Total paragraphs: {len(paragraphs)}\n"
        f"Paragraphs:\n{numbered}\n\n"
        "Return JSON array only."
    )
    last_error = None
    sections = None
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
            section_text = "\n\n".join(paragraphs[start - 1:end])
            summary = summarize_section(section_text, i)
            fallback.append(
                {
                    "id": f"seg{i}",
                    "title": summary["title"],
                    "vibe": summary["vibe"],
                    "start_para": start,
                    "end_para": end,
                }
            )
            start = end + 1
        return fallback

    if not isinstance(sections, list) or not sections:
        raise ValueError("Splitter returned invalid sections")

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


def build_music_prompt(
    client: genai.Client,
    section: dict,
    previous_continuity: str,
    background_profile: str,
) -> dict:
    section_index = int(section["id"].replace("seg", ""))
    profile = BACKGROUND_PROFILES.get(background_profile, BACKGROUND_PROFILES["subtle"])
    vibe = dict(GLOBAL_VIBE)
    vibe["mix_direction"] = profile["mix_direction"]
    vibe["background_directive"] = profile["directive"]
    user_msg = (
        f"Global vibe JSON: {json.dumps(vibe)}\n"
        f"Section number: {section_index}\n"
        f"Section title: {section['title']}\n"
        f"Section vibe: {section['vibe']}\n"
        f"Previous continuity note: {previous_continuity}\n"
        f"Section text: {section['text']}\n\n"
        "Output JSON only."
    )
    try:
        response = client.models.generate_content(
            model=TEXT_MODEL,
            contents=[types.Content(role="user", parts=[types.Part(text=PROMPT_AGENT_SYSTEM + "\n\n" + user_msg)])],
            config=types.GenerateContentConfig(temperature=0.35),
        )
        data = extract_json(getattr(response, "text", ""))
        for key in ["emotion", "bpm", "instrumentation", "style", "continuity_note", "lyriaprompt"]:
            if key not in data:
                raise ValueError(f"Prompt-agent missing key: {key}")
    except Exception as exc:
        print(f"Prompt-agent unavailable, using deterministic fallback: {exc}")
        data = summarize_section(section["text"], section_index)

    anchor_prefix = (
        f"Connected suite anchor: {vibe['genre']}, tempo around {vibe['tempo_anchor_bpm']} BPM, "
        f"shared palette {', '.join(vibe['shared_palette'])}, motif: {vibe['motif']}. "
        f"Mix direction: {vibe['mix_direction']}. {vibe['background_directive']} "
    )
    lyria_prompt = str(data["lyriaprompt"])
    if "connected suite anchor" not in lyria_prompt.lower():
        lyria_prompt = anchor_prefix + lyria_prompt

    suffix = (
        " Instrumental only. No vocals. Seamless loopable 3-minute background track."
        " Keep foreground sparse, keep dynamics gentle, and avoid overpowering lead elements."
    )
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


def _find_audio_url(value):
    if isinstance(value, dict):
        for key in ["audio_url", "url", "audio"]:
            if key in value:
                found = _find_audio_url(value[key])
                if found:
                    return found
        for item in value.values():
            found = _find_audio_url(item)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_audio_url(item)
            if found:
                return found
    elif isinstance(value, str) and value.startswith("http"):
        return value
    return None


def generate_track_lyria(client: genai.Client, prompt: str, out_path: Path) -> int:
    attempts = [
        prompt,
        prompt + " Keep arrangement sparse, soft-transient, and low-intrusion.",
        "Create a gentle dark fantasy ambient instrumental loop, seamless and background-only, no vocals, restrained percussion, low-intensity dynamics.",
    ]

    audio_bytes = b""
    last_error = None
    for i, attempt_prompt in enumerate(attempts, start=1):
        try:
            response = client.models.generate_content(
                model=LYRIA_MODEL,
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


def generate_track_ace(prompt: str, out_path: Path, ace_model: str) -> int:
    try:
        import fal_client
    except Exception as exc:
        raise RuntimeError("fal-client is not installed. Install with: pip install fal-client") from exc

    handler = fal_client.submit(
        ace_model,
        arguments={
            "prompt": prompt,
            "tags": "instrumental, background, loopable, cinematic",
        },
    )
    result = handler.get()
    audio_url = _find_audio_url(result)
    if not audio_url:
        raise RuntimeError(f"ACE response did not include an audio URL: {result}")

    with urllib.request.urlopen(audio_url) as response:
        audio_bytes = response.read()
    if not audio_bytes:
        raise RuntimeError("ACE audio download returned empty bytes")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio_bytes)
    return out_path.stat().st_size


def generate_track(
    client: genai.Client,
    prompt: str,
    out_path: Path,
    music_backend: str,
    ace_model: str,
) -> int:
    if music_backend == "ace":
        return generate_track_ace(prompt, out_path, ace_model)
    return generate_track_lyria(client, prompt, out_path)


def render_html(manifest: list[dict], episode_title: str, out_html: Path, backend_label: str) -> None:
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
  <title>{html.escape(episode_title)} + Music Reader</title>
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
      <h1>{html.escape(episode_title)}</h1>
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
    <p class="meta">Source: Gemini segmentation + prompt agent + {html.escape(backend_label)} audio generation. Each section is tied via a shared suite anchor.</p>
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
    parser = argparse.ArgumentParser(description="Generic chapter/episode -> sections -> Lyria tracks -> HTML")
    parser.add_argument("--source-file", required=True, help="Path to source PDF or text file")
    parser.add_argument("--start-marker", required=True, help="Marker where the episode begins")
    parser.add_argument("--end-marker", required=True, help="Marker where the episode ends")
    parser.add_argument("--output-prefix", default="episode", help="Prefix for output files")
    parser.add_argument("--target-sections", type=int, default=4, help="Desired number of vibe sections")
    parser.add_argument("--title", default="Episode Reader", help="HTML title and heading")
    parser.add_argument(
        "--background-profile",
        choices=["subtle", "balanced", "present"],
        default="subtle",
        help="How forward the background music should feel",
    )
    parser.add_argument(
        "--music-backend",
        choices=["lyria", "ace"],
        default="lyria",
        help="Audio backend to use for track generation",
    )
    parser.add_argument(
        "--ace-model",
        default=ACE_DEFAULT_MODEL,
        help="Fal model id for ACE generation when --music-backend ace",
    )
    args = parser.parse_args()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY is not set")
        return 1
    if args.music_backend == "ace" and not os.getenv("FAL_KEY"):
        print("ERROR: FAL_KEY is not set (required for --music-backend ace)")
        return 1

    source_path = Path(args.source_file)
    if not source_path.exists():
        print(f"ERROR: source file not found: {source_path}")
        return 1

    client = genai.Client(api_key=api_key)
    raw = load_source_text(source_path)
    episode_text, _ = extract_episode(raw, args.start_marker, args.end_marker)
    paragraphs = split_into_paragraphs(episode_text)

    print(f"Episode: {args.title}")
    print(f"Paragraphs: {len(paragraphs)}")

    sections = segment_with_agent(client, paragraphs, args.target_sections)
    for sec in sections:
        start = sec["start_para"] - 1
        end = sec["end_para"]
        sec["text"] = "\n\n".join(paragraphs[start:end])

    out_dir = Path("generated_music")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    previous_continuity = "Opening cue establishes tonal DNA."

    for idx, sec in enumerate(sections, start=1):
        print(f"\n[{idx}/{len(sections)}] {sec['title']} ({sec['start_para']}-{sec['end_para']})")
        spec = build_music_prompt(
            client=client,
            section=sec,
            previous_continuity=previous_continuity,
            background_profile=args.background_profile,
        )
        out_file = out_dir / f"{args.output_prefix}_{sec['id']}.mp3"
        print(f"Generating: {out_file}")
        size = generate_track(
            client=client,
            prompt=spec["lyriaprompt"],
            out_path=out_file,
            music_backend=args.music_backend,
            ace_model=args.ace_model,
        )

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
    backend_label = "Google Lyria" if args.music_backend == "lyria" else f"Fal ({args.ace_model})"
    render_html(manifest, args.title, html_path, backend_label)

    print(f"\nWrote manifest: {manifest_path}")
    print(f"Wrote sections: {sections_path}")
    print(f"Wrote HTML: {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
