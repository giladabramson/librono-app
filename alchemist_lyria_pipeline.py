#!/usr/bin/env python3
import base64
import json
import os
import re
import sys
from pathlib import Path

from google import genai
from google.genai import types

SECTIONS = [
    {
        "id": "seg1",
        "title": "Golden Discovery to Violet Omen",
        "text": (
            "Caelum held the vial of liquid sunlight to the arched window, watching golden swirls turn "
            "in a slow, hypnotic waltz. The laboratory breathed lavender, parchment, and hard-earned calm. "
            "Then a shadow detached from the velvet drapes, and the gold did not fade, it curdled into bruised "
            "violet. The hum became a low vibration, and something sharp began scraping stone in the silence."
        ),
    },
    {
        "id": "seg2",
        "title": "Cataclysmic Assault",
        "text": (
            "The oak door exploded into splinters. Emerald fire tore through the room, turning notes into ash. "
            "Caelum dove behind lead and stone while masonry thundered down around him, his pulse pounding like "
            "a trapped war drum inside roaring heat and smoke."
        ),
    },
    {
        "id": "seg3",
        "title": "Ashen Aftermath",
        "text": (
            "He crawled through debris to the balcony and looked back at the blackened ribcage of his laboratory. "
            "A scorched page drifted through soot and rain and fell with a soft splash. The fire was dead, the enemy "
            "gone, and all that remained was charcoal air and an irreversible silence too heavy to break."
        ),
    },
]

TEXT_MODEL = "gemini-2.5-flash"

GLOBAL_VIBE = {
    "suite_name": "The Alchemist's Amber - Connected Score",
    "genre": "dark ethereal cinematic ambient",
    "tempo_anchor_bpm": 82,
    "shared_palette": [
        "evolving synth pads",
        "felt piano",
        "low cello drones",
        "sub bass pulses",
        "soft metallic textures",
    ],
    "mix_direction": "wide, atmospheric, restrained dynamics, no harsh highs",
    "motif": "three-note descending motif reappears in each cue",
    "loop_requirement": "seamless, instrumental, background-focused",
}

PROMPT_AGENT_SYSTEM = (
    "You are a film-music prompt designer for loopable background music. "
    "Given a story section, return strict JSON with keys: emotion, bpm, instrumentation, style, continuity_note, lyriaprompt. "
    "Rules: instrumental only, no vocals, loopable, seamless background, exactly 3-minute intent, "
    "clear mood and tempo, concise and production-ready. Keep all cues in one connected suite by preserving a shared genre, "
    "palette, and motif while still adapting intensity per section."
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


def extract_json_block(text: str) -> dict:
    text = text.strip()
    # Try plain JSON first.
    try:
        return json.loads(text)
    except Exception:
        pass

    # Try fenced JSON block.
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in prompt-agent response")
    return json.loads(match.group(0))


def build_music_prompt(
    client: genai.Client,
    title: str,
    section_text: str,
    section_index: int,
    previous_continuity: str,
) -> dict:
    user_msg = (
        f"Global vibe JSON: {json.dumps(GLOBAL_VIBE)}\n"
        f"Section number: {section_index}\n"
        f"Previous section continuity note: {previous_continuity}\n"
        f"Section title: {title}\n"
        f"Section text: {section_text}\n\n"
        "Output JSON only."
    )

    response = client.models.generate_content(
        model=TEXT_MODEL,
        contents=[
            types.Content(role="user", parts=[types.Part(text=PROMPT_AGENT_SYSTEM + "\n\n" + user_msg)])
        ],
        config=types.GenerateContentConfig(temperature=0.4),
    )

    raw = getattr(response, "text", "") or ""
    data = extract_json_block(raw)

    # Guardrails for required keys.
    for key in ["emotion", "bpm", "instrumentation", "style", "continuity_note", "lyriaprompt"]:
        if key not in data:
            raise ValueError(f"Prompt-agent missing key: {key}")

    # Ensure loop/background constraints are explicit in final Lyria prompt.
    lyria_prompt = str(data["lyriaprompt"])
    anchor_prefix = (
        f"Connected suite anchor: {GLOBAL_VIBE['genre']}, tempo around {GLOBAL_VIBE['tempo_anchor_bpm']} BPM, "
        f"shared palette {', '.join(GLOBAL_VIBE['shared_palette'])}, motif: {GLOBAL_VIBE['motif']}. "
    )
    if "connected suite anchor" not in lyria_prompt.lower():
        lyria_prompt = anchor_prefix + lyria_prompt
    safety_suffix = " Instrumental only. No vocals. Seamless loopable 3-minute background track."
    if "instrumental" not in lyria_prompt.lower():
        lyria_prompt += " Instrumental only."
    if "loop" not in lyria_prompt.lower():
        lyria_prompt += " Seamless loopable."
    if "background" not in lyria_prompt.lower():
        lyria_prompt += " Background music bed."
    if "3-minute" not in lyria_prompt.lower() and "3 minute" not in lyria_prompt.lower():
        lyria_prompt += " 3-minute structure."

    data["lyriaprompt"] = lyria_prompt.strip() + safety_suffix
    return data


def generate_lyria_track(client: genai.Client, prompt: str, out_path: Path) -> int:
    attempts = [
        prompt,
        prompt + " Keep arrangement sparse and simple.",
        "Create a dark ethereal ambient instrumental loop, seamless and background-only, no vocals.",
    ]

    audio_bytes = b""
    last_error = None
    for i, prompt_try in enumerate(attempts, start=1):
        try:
            response = client.models.generate_content(
                model="lyria-3-clip-preview",
                contents=prompt_try,
                config=types.GenerateContentConfig(response_modalities=["AUDIO"]),
            )
            audio_bytes = first_audio_bytes(response)
            if audio_bytes:
                break
            last_error = RuntimeError("Lyria returned no audio bytes")
            print(f"Retry {i}/{len(attempts)}: empty audio bytes, trying fallback...")
        except Exception as exc:
            last_error = exc
            print(f"Retry {i}/{len(attempts)} failed: {exc}")

    if not audio_bytes:
        raise RuntimeError(f"Unable to generate audio after retries: {last_error}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio_bytes)
    return out_path.stat().st_size


def main() -> int:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY is not set in this terminal.")
        print('PowerShell: $env:GOOGLE_API_KEY = "YOUR_KEY"')
        return 1

    client = genai.Client(api_key=api_key)
    out_dir = Path("generated_music")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    previous_continuity = "Opening cue sets tonal DNA for the suite."
    for idx, section in enumerate(SECTIONS, start=1):
        print(f"\n[{idx}/{len(SECTIONS)}] Building prompt for: {section['title']}")
        spec = build_music_prompt(
            client,
            section["title"],
            section["text"],
            idx,
            previous_continuity,
        )

        out_file = out_dir / f"alchemist_{section['id']}.mp3"
        print(f"Generating Lyria track -> {out_file}")
        size = generate_lyria_track(client, spec["lyriaprompt"], out_file)

        manifest.append(
            {
                "id": section["id"],
                "title": section["title"],
                "text": section["text"],
                "emotion": spec["emotion"],
                "bpm": spec["bpm"],
                "instrumentation": spec["instrumentation"],
                "style": spec["style"],
                "continuity_note": spec["continuity_note"],
                "lyria_prompt": spec["lyriaprompt"],
                "file": str(out_file).replace("\\", "/"),
                "bytes": size,
            }
        )
        previous_continuity = str(spec["continuity_note"])
        print(f"Saved {out_file} ({size} bytes)")

    manifest_path = out_dir / "alchemist_lyria_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
