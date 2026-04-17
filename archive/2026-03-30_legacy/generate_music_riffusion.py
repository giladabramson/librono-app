#!/usr/bin/env python3
"""
Generate music from text prompts using Riffusion.
Converts text descriptions to music spectrograms then to audio.
"""

import torch
import numpy as np
from pathlib import Path
import time
from PIL import Image
import librosa
import soundfile as sf

# Try importing riffusion components
try:
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import load_image
except ImportError:
    print("Installing required diffusers...")
    import subprocess
    subprocess.check_call([
        "c:/Users/yoyo7/librono_app/.venv/Scripts/pip.exe",
        "install", "diffusers", "transformers", "accelerate", "librosa", "soundfile"
    ])
    from diffusers import StableDiffusionPipeline

def setup_device():
    """Setup computation device."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    return device

def load_riffusion_model(device):
    """
    Load Riffusion model (Stable Diffusion fine-tuned for spectrograms).
    """
    print("Loading Riffusion model...")
    
    # Riffusion model ID on HuggingFace
    model_id = "riffusion/riffusion-model-v1"
    
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None
    )
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()  # For lower VRAM usage
    
    return pipe

def spectrogram_to_audio(spectrogram_image, sr=16000):
    """
    Convert spectrogram image to audio.
    Riffusion outputs mel-spectrograms as images.
    """
    print("Converting spectrogram to audio...")
    
    # Convert PIL image to numpy array
    spec_array = np.array(spectrogram_image)
    
    # Normalize to 0-1 range
    spec_array = spec_array.astype(np.float32) / 255.0
    
    # Convert RGB to grayscale if needed
    if len(spec_array.shape) == 3:
        spec_array = np.mean(spec_array, axis=2)
    
    # Transpose if needed (librosa expects mel_spec shape: (n_mels, time_steps))
    if spec_array.shape[0] != 128:  # Standard mel bin count
        spec_array = spec_array.T
    
    # Convert mel-spectrogram to audio using Griffin-Lim
    # Normalize to db scale
    S = librosa.power_to_db(spec_array, ref=1.0)
    
    # Invert mel-spectrogram to waveform
    try:
        audio = librosa.griffinlim(spec_array, sr=sr, n_iter=32)
    except Exception as e:
        print(f"Griffin-Lim error: {e}, using simpler inversion...")
        # Fallback: simple ISTFT
        audio = librosa.feature.inverse.mel_to_audio(spec_array, sr=sr)
    
    return audio

def generate_music_from_prompt(prompt, output_path, device, pipe, duration_seconds=30):
    """
    Generate music from text prompt using Riffusion.
    
    Args:
        prompt: Text description of desired music
        output_path: Where to save the audio
        device: torch device
        pipe: Loaded diffusion pipeline
        duration_seconds: Target duration (note: Riffusion generates fixed-size spectrograms)
    """
    print(f"\nGenerating music from prompt: '{prompt}'")
    print("Running diffusion pipeline (this may take 1-2 minutes)...")
    
    start_time = time.time()
    
    with torch.no_grad():
        # Generate spectrogram image from text
        # Riffusion uses specific prompt format
        riffusion_prompt = f"a spectrogram showing {prompt}"
        
        image = pipe(
            prompt=riffusion_prompt,
            num_inference_steps=50,
            guidance_scale=7.5,
            height=512,
            width=512
        ).images[0]
    
    elapsed = time.time() - start_time
    print(f"Spectrogram generated in {elapsed:.1f}s")
    
    # Convert spectrogram to audio
    audio = spectrogram_to_audio(image)
    
    # Save audio
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    sf.write(str(output_path), audio, samplerate=16000)
    
    duration = len(audio) / 16000
    file_size = output_path.stat().st_size / (1024**2)
    
    print(f"\n{'='*70}")
    print(f"SUCCESS!")
    print(f"Audio duration: {duration:.1f}s")
    print(f"File saved: {output_path}")
    print(f"File size: {file_size:.1f} MB")
    print(f"{'='*70}\n")
    
    return audio

def main():
    """Test Riffusion music generation."""
    print("="*70)
    print("RIFFUSION MUSIC GENERATION TEST")
    print("="*70)
    
    device = setup_device()
    
    try:
        pipe = load_riffusion_model(device)
    except Exception as e:
        print(f"ERROR loading model: {e}")
        print("Trying to install missing dependencies...")
        import subprocess
        subprocess.check_call([
            "c:/Users/yoyo7/librono_app/.venv/Scripts/pip.exe",
            "install", "-U", "diffusers[torch]", "transformers", "accelerate"
        ])
        pipe = load_riffusion_model(device)
    
    # Test prompts
    prompts = [
        "ambient mysterious detective music, Victorian era, loopable",
        "calm peaceful ambient background, slow relaxing music",
    ]
    
    output_dir = Path("c:/Users/yoyo7/librono_app/generated_music")
    output_dir.mkdir(exist_ok=True)
    
    for idx, prompt in enumerate(prompts, 1):
        filename = f"riffusion_test_{idx}.wav"
        output_file = output_dir / filename
        
        try:
            print(f"\n--- Prompt {idx} ---")
            generate_music_from_prompt(
                prompt=prompt,
                output_path=output_file,
                device=device,
                pipe=pipe,
                duration_seconds=30
            )
        except Exception as e:
            print(f"ERROR generating music: {e}")
            print("Skipping this prompt...")
            continue
    
    print("\n" + "="*70)
    print("GENERATION COMPLETE!")
    print(f"Output folder: {output_dir}")
    print("="*70)

if __name__ == "__main__":
    main()
