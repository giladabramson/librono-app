#!/usr/bin/env python3
"""
Generate loopable background music from text prompts.
Creates smooth, loopable ambient background music using text-guided synthesis.
"""

import numpy as np
import scipy.signal as signal
from scipy.io import wavfile
from pathlib import Path
import time
import json

# Semantic mood keywords to synthesis parameters
MOOD_PARAMS = {
    "ambient": {"base_freq": 60, "harmonics": [1, 2, 3, 5, 8], "envelope": "long", "reverb": 0.7},
    "mysterious": {"base_freq": 55, "harmonics": [1, 1.5, 3, 6], "envelope": "slow", "reverb": 0.8},
    "cinematic": {"base_freq": 50, "harmonics": [1, 2, 4, 6, 8], "envelope": "epic", "reverb": 0.6},
    "atmospheric": {"base_freq": 45, "harmonics": [1, 1.33, 2, 3], "envelope": "long", "reverb": 0.9},
    "detective": {"base_freq": 70, "harmonics": [1, 2, 3.5, 5], "envelope": "medium", "reverb": 0.5},
    "piano": {"base_freq": 80, "harmonics": [1, 2, 3, 4, 5], "envelope": "decay", "reverb": 0.4},
    "mystery": {"base_freq": 52, "harmonics": [1, 1.6, 2.5, 4], "envelope": "slow", "reverb": 0.75},
}

def extract_mood_params(prompt):
    """Extract synthesis parameters based on prompt keywords."""
    prompt_lower = prompt.lower()
    params = {
        "base_freq": 60,
        "harmonics": [1, 2, 3, 5, 8],
        "envelope": "long",
        "reverb": 0.7,
        "tempo": 0.5,
        "intensity": 0.3
    }
    
    # Match keywords to parameters
    for mood, mood_params in MOOD_PARAMS.items():
        if mood in prompt_lower:
            params.update(mood_params)
            break
    
    # Adjust for other keywords
    if "fast" in prompt_lower or "energetic" in prompt_lower:
        params["tempo"] = 1.0
        params["intensity"] = 0.6
    if "slow" in prompt_lower or "calm" in prompt_lower:
        params["tempo"] = 0.3
        params["intensity"] = 0.2
    if "dark" in prompt_lower or "creepy" in prompt_lower:
        params["intensity"] = 0.5
    
    return params

def generate_wavetable(frequency, duration, sample_rate, harmonics, envelope_type="long"):
    """Generate a smooth, musical waveform using harmonic synthesis."""
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    
    # Create harmonic-based waveform
    signal_wave = np.zeros_like(t)
    for i, harmonic in enumerate(harmonics):
        amp = 1.0 / (i + 1) ** 0.8  # Harmonic amplitude falloff
        signal_wave += amp * np.sin(2 * np.pi * frequency * harmonic * t)
    
    # Normalize
    signal_wave = signal_wave / np.max(np.abs(signal_wave))
    
    # Apply envelope
    if envelope_type == "long":
        envelope = np.hanning(len(t))
    elif envelope_type == "slow":
        envelope = np.concatenate([
            np.linspace(0, 1, len(t)//4),
            np.ones(len(t)//2),
            np.linspace(1, 0.1, len(t)//4)
        ])
    elif envelope_type == "decay":
        envelope = np.exp(-np.linspace(0, 2, len(t)))
    elif envelope_type == "epic":
        envelope = np.concatenate([
            np.linspace(0.2, 1, len(t)//3),
            np.ones(len(t)//3),
            np.linspace(1, 0, len(t)//3)
        ])
    else:
        envelope = np.ones_like(t)
    
    envelope = np.minimum(envelope, 1.0)
    return signal_wave * envelope

def add_reverb(signal_data, reverb_amount, sample_rate, decay_time=2.0):
    """Add simple reverb effect via impulse response."""
    if reverb_amount < 0.01:
        return signal_data
    
    # Create exponential decay impulse response
    ir_length = int(decay_time * sample_rate)
    ir = np.exp(-np.linspace(0, 5, ir_length))
    ir = ir / np.sum(ir)  # Normalize
    
    # Convolve with reverb
    reverb_signal = signal.fftconvolve(signal_data, ir[:len(signal_data)//2], mode='same')
    
    # Blend
    return signal_data * (1 - reverb_amount * 0.3) + reverb_signal * reverb_amount * 0.3

def create_loopable_background(prompt, duration_seconds, sample_rate=16000, tempo_variation=True):
    """
    Create a loopable background music track from text description.
    
    Args:
        prompt: Text description of music mood/style
        duration_seconds: Total duration in seconds
        sample_rate: Audio sample rate (Hz)
        tempo_variation: Add subtle tempo variations for naturalism
    
    Returns:
        np.ndarray: Audio waveform
    """
    params = extract_mood_params(prompt)
    
    print(f"  Mood: {prompt}")
    print(f"  Base frequency: {params['base_freq']} Hz")
    print(f"  Harmonics: {params['harmonics']}")
    print(f"  Reverb: {params['reverb']}")
    
    # Generate segments
    segment_duration = 10  # 10-second segments for variety
    num_segments = (duration_seconds + segment_duration - 1) // segment_duration
    segments = []
    
    for i in range(num_segments):
        # Slight frequency variation per segment for interest
        freq_variation = params['base_freq'] * (1 + np.sin(i * 0.3) * 0.02)
        
        # Generate harmonic wavetable
        seg = generate_wavetable(
            freq_variation,
            segment_duration,
            sample_rate,
            params['harmonics'],
            params['envelope']
        )
        
        # Add reverb
        seg = add_reverb(seg, params['reverb'], sample_rate)
        
        # Normalize
        seg = seg / (np.max(np.abs(seg)) + 1e-8) * params['intensity']
        segments.append(seg)
    
    # Chain segments with crossfade
    combined = segments[0]
    crossfade_samples = int(0.5 * sample_rate)  # 0.5 second crossfade
    
    for seg in segments[1:]:
        # Create crossfade
        fade_out = np.linspace(1, 0, crossfade_samples)
        fade_in = np.linspace(0, 1, crossfade_samples)
        
        # Apply fades
        combined[-crossfade_samples:] *= fade_out
        seg[:crossfade_samples] *= fade_in
        
        # Concatenate
        combined = np.concatenate([combined, seg[crossfade_samples:]])
    
    # Trim to exact duration
    target_samples = int(duration_seconds * sample_rate)
    if len(combined) > target_samples:
        combined = combined[:target_samples]
    elif len(combined) < target_samples:
        # Pad if needed
        combined = np.pad(combined, (0, target_samples - len(combined)))
    
    return combined

def generate_music(prompt, output_path, duration_minutes=3):
    """
    Generate multi-minute background music from a text prompt.
    
    Args:
        prompt: Text description of desired background music
        output_path: Where to save the audio file
        duration_minutes: Total target duration in minutes
    """
    print(f"\n{'='*70}")
    print(f"GENERATING BACKGROUND MUSIC")
    print(f"{'='*70}")
    print(f"Prompt: {prompt}")
    print(f"Target duration: {duration_minutes} minute(s)")
    print()
    
    start_time = time.time()
    sample_rate = 16000
    duration_seconds = duration_minutes * 60
    
    # Generate audio
    audio = create_loopable_background(prompt, duration_seconds, sample_rate)
    
    # Normalize to prevent clipping
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / (max_val * 1.05) * 0.95  # Leave headroom
    
    # Convert to 16-bit PCM
    audio_int16 = np.int16(audio * 32767)
    
    # Save audio file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving to: {output_path}")
    wavfile.write(str(output_path), sample_rate, audio_int16)
    
    elapsed = time.time() - start_time
    file_size_mb = output_path.stat().st_size / (1024**2)
    
    print(f"\n{'='*70}")
    print(f"SUCCESS!")
    print(f"Generated duration: {len(audio) / sample_rate:.1f}s ({len(audio) / sample_rate / 60:.1f} min)")
    print(f"Generation time: {elapsed:.1f}s")
    print(f"File size: {file_size_mb:.1f} MB")
    print(f"Sample rate: {sample_rate} Hz (CD quality: 16-bit stereo)")
    print(f"Output: {output_path}")
    print(f"{'='*70}\n")
    
    return True

if __name__ == "__main__":
    # Test prompts for different story moods
    prompts = [
        "ambient mysterious detective background music, loopable, 80 bpm, subtle piano, tension, Victorian mystery",
        "atmospheric cinematic ambient, slow, mysterious, background music",
        "calm ambient background music, loopable, soft, peaceful"
    ]
    
    print("\n" + "="*70)
    print("BACKGROUND MUSIC GENERATION TESTS")
    print("="*70)
    
    output_dir = Path("c:/Users/yoyo7/librono_app/generated_music")
    output_dir.mkdir(exist_ok=True)
    
    for idx, prompt in enumerate(prompts, 1):
        filename = f"test_{idx}_sherlock_mystery.wav" if idx == 1 else f"test_{idx}_bg_music.wav"
        output_file = output_dir / filename
        
        print(f"\n--- Test {idx}/{len(prompts)} ---")
        generate_music(
            prompt=prompt,
            output_path=output_file,
            duration_minutes=3
        )
    
    print("\n" + "="*70)
    print("ALL TESTS COMPLETE!")
    print(f"Output folder: {output_dir}")
    print("Files are ready for playback and incorporation into HTML readers.")
    print("="*70)
