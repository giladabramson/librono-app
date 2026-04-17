#!/usr/bin/env python3
import argparse
import html
import json
import os
import urllib.request
from pathlib import Path


ACE_DEFAULT_MODEL = "fal-ai/ace-step"

STYLE_PROFILES = {
    "medieval_court": {
        "name": "Medieval Court Fantasy",
        "global_direction": (
            "High-fantasy medieval score built from acoustic historical colors: lute, harp, recorder, viol,"
            " frame drum, low war drum, hand percussion, and airy choir textures."
        ),
        "forbidden": "No electric guitar. No modern synth leads. No EDM drums.",
    },
    "medieval_dark": {
        "name": "Dark Monastic Fantasy",
        "global_direction": (
            "Dark medieval atmosphere with monastic and battlefield undertones: hurdy-gurdy, bowed strings,"
            " low choir drones, taiko-like war drums, bone flute, and sparse bell tones."
        ),
        "forbidden": "No electric guitar. No rock kit. No modern pop production.",
    },
    "chill_casual_fantasy": {
        "name": "Chill Casual Fantasy",
        "global_direction": (
            "Warm, relaxed fantasy underscore with acoustic and organic colors: nylon guitar, soft piano,"
            " light hand percussion, brushed frame drum, upright bass, airy woodwinds, and gentle room ambience."
        ),
        "forbidden": "No electric guitar distortion. No aggressive rock drums. No harsh synth leads.",
    },
}

MIX_PROFILES = {
    "soft_contrast_a": {
        "label": "Soft Contrast A",
        "low": {"foundation": 0.22, "pulse": 0.06, "motif": 0.18, "rhythm": 0.00, "impact": 0.00},
        "medium": {"foundation": 0.36, "pulse": 0.14, "motif": 0.26, "rhythm": 0.06, "impact": 0.00},
        "high_tension": {"foundation": 0.52, "pulse": 0.26, "motif": 0.22, "rhythm": 0.14, "impact": 0.03},
        "combat": {"foundation": 0.68, "pulse": 0.42, "motif": 0.28, "rhythm": 0.30, "impact": 0.10},
    },
    "soft_contrast_b": {
        "label": "Soft Contrast B",
        "low": {"foundation": 0.18, "pulse": 0.02, "motif": 0.14, "rhythm": 0.00, "impact": 0.00},
        "medium": {"foundation": 0.30, "pulse": 0.10, "motif": 0.24, "rhythm": 0.05, "impact": 0.00},
        "high_tension": {"foundation": 0.46, "pulse": 0.22, "motif": 0.20, "rhythm": 0.12, "impact": 0.02},
        "combat": {"foundation": 0.64, "pulse": 0.40, "motif": 0.26, "rhythm": 0.28, "impact": 0.08},
    },
    "soft_contrast_c": {
        "label": "Soft Contrast C",
        "low": {"foundation": 0.20, "pulse": 0.04, "motif": 0.12, "rhythm": 0.00, "impact": 0.00},
        "medium": {"foundation": 0.34, "pulse": 0.12, "motif": 0.20, "rhythm": 0.04, "impact": 0.00},
        "high_tension": {"foundation": 0.50, "pulse": 0.20, "motif": 0.24, "rhythm": 0.10, "impact": 0.02},
        "combat": {"foundation": 0.62, "pulse": 0.36, "motif": 0.32, "rhythm": 0.24, "impact": 0.06},
    },
    "chill_lifted_drums": {
        "label": "Chill Lifted Drums",
        "low": {"foundation": 0.26, "pulse": 0.05, "motif": 0.22, "rhythm": 0.02, "impact": 0.00},
        "medium": {"foundation": 0.34, "pulse": 0.14, "motif": 0.26, "rhythm": 0.10, "impact": 0.00},
        "high_tension": {"foundation": 0.44, "pulse": 0.24, "motif": 0.24, "rhythm": 0.22, "impact": 0.03},
        "combat": {"foundation": 0.56, "pulse": 0.34, "motif": 0.20, "rhythm": 0.42, "impact": 0.06},
    },
}


LAYER_SPECS = [
    {
        "id": "foundation",
        "label": "Foundation Drone",
        "tags": "instrumental, background, dark-fantasy, drone, loopable",
        "prompt_hint": "deep evolving low drone and dark harmonic bed",
    },
    {
        "id": "pulse",
        "label": "Pulse Bass",
        "tags": "instrumental, background, pulse, bass, loopable",
        "prompt_hint": "subtle low pulse and bass ostinato, restrained and steady",
    },
    {
        "id": "motif",
        "label": "Motif Lead",
        "tags": "instrumental, background, motif, melodic, loopable",
        "prompt_hint": "short descending motif on felt piano and airy synth lead",
    },
    {
        "id": "rhythm",
        "label": "Rhythm Engine",
        "tags": "instrumental, background, percussion, cinematic, loopable",
        "prompt_hint": "soft-to-medium cinematic percussion texture and ticking rhythm",
    },
    {
        "id": "impact",
        "label": "Impact Layer",
        "tags": "instrumental, background, impact, action, loopable",
        "prompt_hint": "sparse metallic hits and low action accents for peaks",
    },
]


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


def generate_layer(prompt: str, tags: str, out_path: Path, ace_model: str, guidance_scale: float) -> int:
    try:
        import fal_client
    except Exception as exc:
        raise RuntimeError("fal-client is not installed. Install with: pip install fal-client") from exc

    attempts = [
        {"prompt": prompt, "tags": tags, "guidance_scale": guidance_scale},
        {"prompt": prompt, "tags": tags},
        {"prompt": prompt},
    ]
    last_error = None
    result = None
    for req in attempts:
        try:
            handler = fal_client.submit(ace_model, arguments=req)
            result = handler.get()
            break
        except Exception as exc:
            last_error = exc
            continue

    if result is None:
        raise RuntimeError(f"Model request failed for {ace_model}: {last_error}")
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


def classify_intensity(title: str, vibe: str, text: str) -> str:
    title_l = (title or "").lower()
    vibe_l = (vibe or "").lower()
    blob = f"{title_l} {vibe_l} {(text or '').lower()}"

    if any(token in title_l for token in ["blood", "nightblood", "violent"]):
        return "combat"
    if any(token in title_l for token in ["bargain", "interrogation", "deal"]):
        return "high_tension"
    if any(token in title_l for token in ["awakening", "escape"]):
        return "medium"

    if any(token in vibe_l for token in ["violent", "action"]):
        return "combat"
    if any(token in vibe_l for token in ["interrogation", "deal", "threat", "tension", "confinement"]):
        return "high_tension"
    if any(token in vibe_l for token in ["magic", "precision", "stealth", "transition"]):
        return "medium"

    if any(token in blob for token in ["blood", "nightblood", "battle", "kill"]):
        return "combat"
    if any(token in blob for token in ["bargain", "interrogation", "deal"]):
        return "high_tension"
    if any(token in blob for token in ["awaken", "magic", "stealth", "precision"]):
        return "medium"
    return "low"


def mix_for_intensity(intensity: str, mix_profile: str) -> dict:
    profile = MIX_PROFILES.get(mix_profile, MIX_PROFILES["soft_contrast_a"])
    return profile.get(intensity, profile["medium"])


def render_html(chapter_title: str, sections: list[dict], layers: list[dict], out_html: Path) -> None:
    layer_sources = "\n".join(
        [
            f"      <audio id=\"layer_{l['id']}\" loop preload=\"auto\" src=\"{html.escape(l['file'])}\"></audio>"
            for l in layers
        ]
    )

    story_blocks = []
    segment_jump_buttons = []
    for idx, sec in enumerate(sections, start=1):
        title = html.escape(sec["title"])
        vibe = html.escape(sec.get("vibe", ""))
        text = html.escape(sec.get("text", ""))
        intensity = html.escape(sec["intensity"])
        segment_jump_buttons.append(
            f'<button type="button" class="seg-jump" data-target="{sec["id"]}">{idx}. {title}</button>'
        )
        story_blocks.append(
            f'''      <article class="story" data-segment-id="{sec['id']}">
        <h2>{idx}. {title}</h2>
        <p class="meta">{vibe} | intensity: {intensity}</p>
        <p>{text}</p>
      </article>'''
        )

    section_mix = {sec["id"]: sec["mix"] for sec in sections}

    html_doc = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(chapter_title)} - Vertical Remix Reader</title>
  <style>
    :root {{ --bg:#efe8df; --card:#fffaf4; --ink:#1f1b18; --muted:#6a5f55; --accent:#8d4e2a; --line:#e4d6c6; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font-family: "Georgia", serif; color:var(--ink); background:radial-gradient(circle at 20% 10%, #fff5e7 0%, transparent 35%), linear-gradient(180deg,#f7f0e6,#ece3d6); }}
    .layout {{ max-width:1400px; margin:0 auto; padding:20px; display:grid; grid-template-columns:minmax(0,1.45fr) minmax(320px,0.95fr); gap:18px; }}
    .panel {{ background:var(--card); border:1px solid var(--line); border-radius:14px; box-shadow:0 8px 22px rgba(35,28,22,0.06); }}
    .stories {{ padding:18px; }}
    h1 {{ margin:0 0 8px; font-size:1.85rem; }}
    .sub {{ margin:0 0 16px; color:var(--muted); }}
    .story {{ background:#fffdfa; border:1px solid var(--line); border-radius:12px; padding:14px; margin-bottom:12px; }}
    .story.active {{ border-color:var(--accent); box-shadow:0 0 0 2px rgba(141,78,42,0.16); }}
    .story h2 {{ margin:0 0 6px; font-size:1.2rem; }}
    .story .meta {{ margin:0 0 10px; color:var(--accent); font-size:0.95rem; font-weight:600; }}
    .story p {{ margin:0 0 10px; line-height:1.55; }}
    .mix {{ padding:16px; position:sticky; top:16px; align-self:start; }}
    .controls {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:10px; }}
    .seg-controls {{ display:flex; gap:8px; margin-bottom:10px; }}
    button {{ border:0; border-radius:8px; padding:8px 12px; font-weight:700; cursor:pointer; }}
    .start {{ background:var(--accent); color:#fff; }}
    .stop {{ background:#d8c7b4; color:#2f261f; }}
    .navbtn {{ background:#f0e4d6; color:#2f261f; }}
    .segment-nav {{ display:grid; grid-template-columns:1fr; gap:6px; max-height:220px; overflow:auto; padding:8px; border:1px solid var(--line); border-radius:10px; background:#fffdfa; margin-bottom:10px; }}
    .seg-jump {{ width:100%; text-align:left; background:#f7efe4; color:#33271f; border:1px solid #e7d7c4; }}
    .seg-jump.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
    .state {{ color:var(--muted); font-size:0.95rem; margin:8px 0 14px; }}
    .meter {{ display:grid; grid-template-columns:1fr 60px; gap:8px; align-items:center; margin:8px 0; }}
    .bar {{ height:10px; background:#eadfd2; border-radius:999px; overflow:hidden; }}
    .fill {{ height:100%; width:0%; background:linear-gradient(90deg,#9f6439,#6d3e20); transition:width 500ms ease; }}
    .layer-label {{ font-size:0.92rem; color:var(--ink); }}
    .seg {{ margin-top:14px; font-size:0.94rem; color:var(--muted); }}
    .hint {{ margin:2px 0 10px; font-size:0.86rem; color:var(--muted); }}
    @media (max-width:980px) {{ .layout {{ grid-template-columns:1fr; }} .mix {{ position:static; }} }}
  </style>
</head>
<body>
  <main class="layout">
    <section class="panel stories">
      <h1>{html.escape(chapter_title)}</h1>
      <p class="sub">One 3-minute loopable chapter score with vertical remixing. Segment changes only alter layer gains.</p>
{chr(10).join(story_blocks)}
    </section>
    <aside class="panel mix">
      <h3>Adaptive Mix Console</h3>
      <div class="controls">
        <button class="start" id="startBtn">Start Music</button>
        <button class="stop" id="stopBtn">Stop Music</button>
      </div>
            <div class="seg-controls">
                <button type="button" class="navbtn" id="prevSegBtn">Prev Segment</button>
                <button type="button" class="navbtn" id="nextSegBtn">Next Segment</button>
            </div>
            <div class="segment-nav" id="segmentNav">
{chr(10).join([f"        {b}" for b in segment_jump_buttons])}
            </div>
            <p class="hint">Tip: use J/K or Left/Right arrows to move through segments.</p>
      <p class="state" id="state">Idle. Scroll the chapter to switch intensity.</p>
      <div id="meters"></div>
      <p class="seg" id="segmentLabel">Current segment: none</p>
{layer_sources}
    </aside>
  </main>
  <script>
    const LAYERS = {json.dumps([{"id": l["id"], "label": l["label"], "file": l["file"]} for l in layers])};
    const SECTION_MIX = {json.dumps(section_mix)};

    const stateEl = document.getElementById('state');
    const segmentLabelEl = document.getElementById('segmentLabel');
    const metersRoot = document.getElementById('meters');
        const stories = Array.from(document.querySelectorAll('.story[data-segment-id]'));
        const jumpButtons = Array.from(document.querySelectorAll('.seg-jump[data-target]'));

    const layerAudio = Object.fromEntries(LAYERS.map((l) => [l.id, document.getElementById(`layer_${{l.id}}`)]));
    const meterFills = {{}};
    let currentSegmentId = null;

        function segmentIndexById(segmentId) {{
            return stories.findIndex((s) => s.dataset.segmentId === segmentId);
        }}

        function highlightSegment(segmentId) {{
            stories.forEach((s) => s.classList.toggle('active', s.dataset.segmentId === segmentId));
            jumpButtons.forEach((b) => b.classList.toggle('active', b.dataset.target === segmentId));
        }}

        function goToSegment(segmentId) {{
            const story = stories.find((s) => s.dataset.segmentId === segmentId);
            if (!story) return;
            story.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
            setMix(segmentId);
        }}

        function goRelative(delta) {{
            if (!stories.length) return;
            let idx = segmentIndexById(currentSegmentId);
            if (idx < 0) idx = 0;
            idx = Math.max(0, Math.min(stories.length - 1, idx + delta));
            goToSegment(stories[idx].dataset.segmentId);
        }}

    LAYERS.forEach((layer) => {{
            const audioEl = layerAudio[layer.id];
            audioEl.volume = 0;

      const row = document.createElement('div');
      row.className = 'meter';
      row.innerHTML = `<span class="layer-label">${{layer.label}}</span><div class="bar"><div class="fill" id="fill_${{layer.id}}"></div></div>`;
      metersRoot.appendChild(row);
      meterFills[layer.id] = row.querySelector('.fill');
    }});

    function syncLayers() {{
      const audios = Object.values(layerAudio);
      if (!audios.length) return;
      const master = audios[0];
      if (!master || master.paused) return;
      const t = master.currentTime;
      audios.slice(1).forEach((a) => {{
        if (Math.abs(a.currentTime - t) > 0.08) a.currentTime = t;
      }});
    }}

    function setMix(segmentId) {{
      if (!segmentId || !SECTION_MIX[segmentId]) return;
      currentSegmentId = segmentId;
      const mix = SECTION_MIX[segmentId];
            LAYERS.forEach((layer) => {{
                const layerId = layer.id;
                const target = Number(mix[layerId] || 0);
                layerAudio[layerId].volume = Math.max(0, Math.min(1, target));
                meterFills[layerId].style.width = `${{Math.round(target * 100)}}%`;
            }});
            highlightSegment(segmentId);
    segmentLabelEl.textContent = `Current segment: ${{segmentId}}`;
    stateEl.textContent = `Playing adaptive mix for ${{segmentId}}`;
    }}

    async function startAll() {{
      const audios = Object.values(layerAudio);
      const startTime = audios[0].currentTime || 0;
            let playFailures = 0;
      await Promise.all(audios.map(async (a) => {{
        a.currentTime = startTime;
                try {{ await a.play(); }} catch (_) {{ playFailures += 1; }}
      }}));
            if (playFailures > 0) {{
                stateEl.textContent = `Playback blocked for ${{playFailures}} layer(s). Click Start again.`;
            }} else {{
                stateEl.textContent = 'Music playing. Scroll story to change intensity.';
            }}
      if (!currentSegmentId) {{
        const firstStory = document.querySelector('.story[data-segment-id]');
        if (firstStory) setMix(firstStory.dataset.segmentId);
      }}
    }}

    function stopAll() {{
      Object.values(layerAudio).forEach((a) => a.pause());
      stateEl.textContent = 'Stopped.';
    }}

    document.getElementById('startBtn').addEventListener('click', startAll);
    document.getElementById('stopBtn').addEventListener('click', stopAll);
        document.getElementById('prevSegBtn').addEventListener('click', () => goRelative(-1));
        document.getElementById('nextSegBtn').addEventListener('click', () => goRelative(1));
        jumpButtons.forEach((btn) => btn.addEventListener('click', () => goToSegment(btn.dataset.target)));

        document.addEventListener('keydown', (evt) => {{
            const tag = (evt.target && evt.target.tagName) ? evt.target.tagName.toLowerCase() : '';
            if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
            if (evt.key === 'ArrowRight' || evt.key.toLowerCase() === 'k') goRelative(1);
            if (evt.key === 'ArrowLeft' || evt.key.toLowerCase() === 'j') goRelative(-1);
        }});

    setInterval(syncLayers, 1200);

    const observer = new IntersectionObserver((entries) => {{
      const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio);
      if (visible.length > 0) setMix(visible[0].target.dataset.segmentId);
    }}, {{ threshold:[0.45,0.7], rootMargin:'-8% 0px -35% 0px' }});

    document.querySelectorAll('.story[data-segment-id]').forEach((el) => observer.observe(el));
  </script>
</body>
</html>'''

    out_html.write_text(html_doc, encoding="utf-8")


def build_layer_prompt(
    chapter_title: str,
    layer_hint: str,
    duration_seconds: int,
    style_profile: str,
    tempo_bpm: int,
    mix_notes: str,
) -> str:
    profile = STYLE_PROFILES.get(style_profile, STYLE_PROFILES["medieval_court"])
    genre = profile["name"]
    mood = "immersive, clear, musical, natural"
    instrumentation = f"{profile['global_direction']} Layer focus: {layer_hint}."
    return (
        f"[Genre: {genre}] "
        f"[Tempo: {tempo_bpm} BPM] "
        f"[Mood: {mood}] "
        f"[Instrumentation: {instrumentation}] "
        f"[Mix: {mix_notes}] "
        f"Compose one layer for a chapter-wide vertical remix score for '{chapter_title}'. "
        "This layer must align perfectly with the other layers in tempo, phrasing, and harmonic center. "
        f"Duration around {duration_seconds} seconds, loop-friendly, instrumental only, no vocals, no abrupt ending. "
        f"{profile['forbidden']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate one chapter-wide vertical remix score with ACE layers")
    parser.add_argument("--sections-file", required=True, help="JSON file containing chapter sections")
    parser.add_argument("--output-prefix", default="episode_vertical", help="Output prefix for files")
    parser.add_argument("--title", default="Episode Vertical Remix", help="Reader title")
    parser.add_argument("--ace-model", default=ACE_DEFAULT_MODEL, help="Fal model id")
    parser.add_argument(
        "--style-profile",
        choices=sorted(STYLE_PROFILES.keys()),
        default="medieval_court",
        help="Prompt style profile for layer generation",
    )
    parser.add_argument(
        "--mix-profile",
        choices=sorted(MIX_PROFILES.keys()),
        default="soft_contrast_a",
        help="Layer gain profile for segment intensity changes",
    )
    parser.add_argument("--duration-seconds", type=int, default=180, help="Target layer duration")
    parser.add_argument("--tempo-bpm", type=int, default=102, help="Target tempo used in structured prompts")
    parser.add_argument(
        "--mix-notes",
        default="clean stereo mix, natural dynamics, breathable transients, avoid over-compression",
        help="Structured prompt mix directive",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=8.5,
        help="Guidance scale for model control (typically 7.0-10.0 for natural results)",
    )
    parser.add_argument(
        "--skip-layer-generation",
        action="store_true",
        help="Reuse existing generated layers from manifest instead of generating new ones",
    )
    args = parser.parse_args()

    if not os.getenv("FAL_KEY"):
        raise RuntimeError("FAL_KEY is not set")

    sections_path = Path(args.sections_file)
    if not sections_path.exists():
        raise FileNotFoundError(f"Sections file not found: {sections_path}")

    sections = json.loads(sections_path.read_text(encoding="utf-8"))
    if not isinstance(sections, list) or not sections:
        raise ValueError("Sections file must contain a non-empty JSON array")

    out_dir = Path("generated_music")
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_manifest_path = out_dir / f"{args.output_prefix}_layers.json"
    if args.skip_layer_generation:
        if not layer_manifest_path.exists():
            raise FileNotFoundError(
                f"Layer manifest not found for reuse mode: {layer_manifest_path}"
            )
        layer_manifest = json.loads(layer_manifest_path.read_text(encoding="utf-8"))
        print(f"Reusing existing layers from: {layer_manifest_path}")
    else:
        layer_manifest = []
        for layer in LAYER_SPECS:
            out_file = out_dir / f"{args.output_prefix}_layer_{layer['id']}.mp3"
            prompt = build_layer_prompt(
                args.title,
                layer["prompt_hint"],
                args.duration_seconds,
                args.style_profile,
                args.tempo_bpm,
                args.mix_notes,
            )
            print(f"Generating layer: {layer['label']}")
            size = generate_layer(prompt, layer["tags"], out_file, args.ace_model, args.guidance_scale)
            layer_manifest.append(
                {
                    "id": layer["id"],
                    "label": layer["label"],
                    "file": str(out_file).replace("\\", "/"),
                    "bytes": size,
                    "prompt": prompt,
                }
            )
            print(f"Saved: {out_file} ({size} bytes)")
        layer_manifest_path.write_text(json.dumps(layer_manifest, indent=2), encoding="utf-8")

    enhanced_sections = []
    for section in sections:
        intensity = classify_intensity(section.get("title", ""), section.get("vibe", ""), section.get("text", ""))
        enhanced = dict(section)
        enhanced["intensity"] = intensity
        enhanced["mix"] = mix_for_intensity(intensity, args.mix_profile)
        enhanced_sections.append(enhanced)

    section_mix_path = out_dir / f"{args.output_prefix}_segment_mix.json"
    html_path = Path(f"{args.output_prefix}_reader.html")

    section_mix_path.write_text(json.dumps(enhanced_sections, indent=2), encoding="utf-8")
    render_html(args.title, enhanced_sections, layer_manifest, html_path)

    print(f"Wrote layer manifest: {layer_manifest_path}")
    print(f"Wrote segment mix map: {section_mix_path}")
    print(f"Wrote HTML reader: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
