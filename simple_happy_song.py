#!/usr/bin/env python3
import argparse
import os
import urllib.request
from pathlib import Path


def find_audio_url(value):
    if isinstance(value, dict):
        for key in ["audio_url", "url", "audio"]:
            if key in value:
                found = find_audio_url(value[key])
                if found:
                    return found
        for item in value.values():
            found = find_audio_url(item)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = find_audio_url(item)
            if found:
                return found
    elif isinstance(value, str) and value.startswith("http"):
        return value
    return None


def build_structured_prompt(
    genre: str,
    tempo_bpm: int,
    mood: str,
    instrumentation: str,
    mix_notes: str,
    duration_seconds: int,
) -> str:
    return (
        f"[Genre: {genre}] "
        f"[Tempo: {tempo_bpm} BPM] "
        f"[Mood: {mood}] "
        f"[Instrumentation: {instrumentation}] "
        f"[Mix: {mix_notes}] "
        f"Create an instrumental track around {duration_seconds} seconds, loop-friendly form, "
        "clear stereo image, and natural dynamics."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate one simple happy song with ACE")
    parser.add_argument(
        "--prompt",
        default="",
        help="Optional raw prompt. If omitted, a structured technical prompt is generated from the fields below.",
    )
    parser.add_argument("--model", default="fal-ai/ace-step")
    parser.add_argument("--output", default="generated_music/happy_simple_song.mp3")
    parser.add_argument("--tags", default="instrumental, happy, upbeat, light-drums, loopable")
    parser.add_argument("--genre", default="indie pop")
    parser.add_argument("--tempo-bpm", type=int, default=112)
    parser.add_argument("--mood", default="happy, warm, casual, uplifting")
    parser.add_argument(
        "--instrumentation",
        default="light acoustic drums, round bass, bright piano, clean guitar, soft pads",
    )
    parser.add_argument(
        "--mix-notes",
        default="clean mix, breathable dynamics, no clipping, no distortion, balanced low end",
    )
    parser.add_argument("--duration-seconds", type=int, default=180)
    parser.add_argument("--guidance-scale", type=float, default=8.5)
    args = parser.parse_args()

    if not os.getenv("FAL_KEY"):
        raise RuntimeError("FAL_KEY is not set")

    try:
        import fal_client
    except Exception as exc:
        raise RuntimeError("fal-client is not installed. Install with: pip install fal-client") from exc

    final_prompt = args.prompt.strip() if args.prompt else build_structured_prompt(
        genre=args.genre,
        tempo_bpm=args.tempo_bpm,
        mood=args.mood,
        instrumentation=args.instrumentation,
        mix_notes=args.mix_notes,
        duration_seconds=args.duration_seconds,
    )

    request_args = {
        "prompt": final_prompt,
        "tags": args.tags,
        "guidance_scale": args.guidance_scale,
    }

    try:
        handler = fal_client.submit(args.model, arguments=request_args)
        result = handler.get()
    except Exception as exc:
        # Some models/endpoints do not expose guidance_scale; retry without it.
        if "guidance" in str(exc).lower() or "unprocessable" in str(exc).lower():
            fallback_args = {
                "prompt": final_prompt,
                "tags": args.tags,
            }
            handler = fal_client.submit(args.model, arguments=fallback_args)
            result = handler.get()
        else:
            raise

    print(f"Model: {args.model}")
    print(f"Guidance: {args.guidance_scale}")
    print(f"Prompt: {final_prompt}")
    audio_url = find_audio_url(result)
    if not audio_url:
        raise RuntimeError(f"No audio URL found in response: {result}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(audio_url) as response:
        audio_bytes = response.read()

    if not audio_bytes:
        raise RuntimeError("Downloaded audio was empty")

    out_path.write_bytes(audio_bytes)
    print(f"Saved: {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
