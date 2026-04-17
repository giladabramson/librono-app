#!/usr/bin/env python3
import argparse
import base64
import os
import sys
from pathlib import Path

from google import genai
from google.genai import types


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
                    # SDK may return base64 string in some versions.
                    try:
                        return base64.b64decode(data)
                    except Exception:
                        return data.encode("utf-8", errors="ignore")
    return b""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate audio with Google Lyria via Gemini API")
    parser.add_argument("--prompt", required=True, help="Text prompt describing the music")
    parser.add_argument("--out", default="loop.mp3", help="Output file path, default: loop.mp3")
    parser.add_argument("--model", default="lyria-3-clip-preview", help="Model name")
    args = parser.parse_args()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY is not set.")
        print("PowerShell (current terminal only):")
        print('  $env:GOOGLE_API_KEY = "YOUR_NEW_KEY"')
        return 1

    client = genai.Client(api_key=api_key)

    try:
        response = client.models.generate_content(
            model=args.model,
            contents=args.prompt,
            config=types.GenerateContentConfig(response_modalities=["AUDIO"]),
        )
    except Exception as exc:
        print("Generation request failed.")
        print(f"Details: {exc}")
        print("Common causes:")
        print("- Key/project missing access to preview model")
        print("- Billing/quota restrictions")
        print("- Region/model availability")
        return 2

    audio_bytes = first_audio_bytes(response)
    if not audio_bytes:
        print("No audio bytes were returned by the API.")
        print("Try a simpler prompt or verify model access.")
        return 3

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio_bytes)

    print(f"Saved audio: {out_path}")
    print(f"Size: {out_path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
