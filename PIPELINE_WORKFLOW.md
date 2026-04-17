# Chapter-to-Music HTML Pipeline

## Goal
Given one chapter text, automatically:
1. Split it into vibe-based sections.
2. Convert each section into a music-generation prompt.
3. Generate music per section with Google Lyria.
4. Build an HTML reader that binds each section to its generated track.

## Prerequisites
- Environment variable: `GOOGLE_API_KEY`
- Python environment at `.venv`
- Package: `google-genai`

PowerShell setup (current terminal):
```powershell
$env:GOOGLE_API_KEY = "YOUR_KEY"
```

## Stage 1: Chapter Input
- Input: raw chapter text (plain text string)
- Responsibility: user or upstream loader
- Output: chapter text blob

Planned interface:
- `chapter_text` variable or `--chapter-file path/to/chapter.txt`

## Stage 2: Vibe-Based Section Splitter Agent
- Agent role: read chapter and split by emotional/vibe transitions
- Model call: Gemini text model (via `google-genai`)
- Output format (JSON):
```json
[
  {
    "section_id": "seg1",
    "title": "...",
    "vibe": "...",
    "text": "..."
  }
]
```

Rules:
- Keep narrative continuity.
- Prefer 3-6 sections depending on chapter length.
- Each section should have distinct emotional identity.

## Stage 3: Section-to-Prompt Agent
- Agent role: map each section to a production-ready Lyria prompt
- Model call: Gemini text model
- Output per section:
```json
{
  "emotion": "...",
  "bpm": 82,
  "instrumentation": "...",
  "style": "...",
  "continuity_note": "...",
  "lyria_prompt": "..."
}
```

Connectivity constraints:
- Shared suite genre and palette across all sections.
- Reused motif across all prompts.
- Previous section `continuity_note` is fed into next section prompt generation.

## Stage 4: Music Generation API (Lyria)
- API: `lyria-3-clip-preview`
- Request modality: `response_modalities=["AUDIO"]`
- Output: one MP3 file per section in `generated_music/`

Current script implementing generation logic:
- `alchemist_lyria_pipeline.py`

Manifest output:
- `generated_music/alchemist_lyria_manifest.json`
- Contains section metadata, generated prompts, and produced file paths.

## Stage 5: HTML Stitcher
- Input: section manifest JSON + generated MP3 files
- Output: `story_music_reader.html`
- Behavior:
  - Render section cards with text and mood tags
  - Attach section buttons to corresponding MP3 files
  - Auto-switch audio by scroll intersection
  - Dropdown manual override

Current script:
- `regenerate_alchemist_html.py`

## Runbook (Current)
1. Generate suite tracks and manifest:
```powershell
cd c:/Users/yoyo7/librono_app
c:/Users/yoyo7/librono_app/.venv/Scripts/python.exe alchemist_lyria_pipeline.py
```

2. Regenerate HTML from manifest:
```powershell
cd c:/Users/yoyo7/librono_app
c:/Users/yoyo7/librono_app/.venv/Scripts/python.exe regenerate_alchemist_html.py
```

3. Open reader:
- `story_music_reader.html`

## Active Files (Keep)
- `alchemist_lyria_pipeline.py`
- `regenerate_alchemist_html.py`
- `lyria_generate.py`
- `run_lyria.ps1`
- `story_music_reader.html`
- `generated_music/`
- `PIPELINE_WORKFLOW.md`

## Notes
- Current pipeline is implemented for Alchemist sections already.
- Generalized chapter ingestion/splitting can be added by replacing hardcoded section text in `alchemist_lyria_pipeline.py` with chapter input + Stage 2 model split output.
