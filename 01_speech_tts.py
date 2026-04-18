"""
Text-to-Speech (TTS) Tutorial
==============================
Convert text into spoken audio using different providers.

Providers covered:
  1. OpenAI TTS (tts-1, tts-1-hd)
  2. Google Gemini TTS

Run:
  python 01_speech_tts.py
"""

import os
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 1. OpenAI TTS
# ---------------------------------------------------------------------------
def openai_tts():
    """
    OpenAI offers two TTS models:
      - tts-1     : faster, lower quality
      - tts-1-hd  : slower, higher quality

    Voices: alloy, ash, ballad, coral, echo, fable, nova, onyx, sage, shimmer
    Formats: mp3, opus, aac, flac, wav, pcm
    """
    from openai import OpenAI

    client = OpenAI()  # uses OPENAI_API_KEY env var

    text = "Hello! This is a text-to-speech demo. I can read anything you want."

    # Basic usage
    response = client.audio.speech.create(
        model="tts-1-hd",
        voice="nova",
        input=text,
    )
    output_path = OUTPUT_DIR / "openai_tts_basic.mp3"
    response.stream_to_file(str(output_path))
    print(f"[OpenAI TTS] Saved to {output_path}")

    # Streaming — useful for long text, starts playing before full generation
    response = client.audio.speech.create(
        model="tts-1",
        voice="alloy",
        input="This is a streaming example. The audio is sent back in chunks.",
        response_format="opus",
    )
    output_path = OUTPUT_DIR / "openai_tts_streaming.opus"
    response.stream_to_file(str(output_path))
    print(f"[OpenAI TTS] Streamed to {output_path}")

    # Try different voices
    for voice in ["alloy", "echo", "fable", "nova", "shimmer"]:
        response = client.audio.speech.create(
            model="tts-1",
            voice=voice,
            input=f"Hi, I'm the {voice} voice.",
        )
        path = OUTPUT_DIR / f"openai_tts_{voice}.mp3"
        response.stream_to_file(str(path))
        print(f"[OpenAI TTS] Voice '{voice}' -> {path}")


# ---------------------------------------------------------------------------
# 2. Google Gemini TTS
# ---------------------------------------------------------------------------
def google_tts():
    """
    Google's Gemini 2.5 Flash supports native audio output.
    You can generate speech by requesting audio modality in the response.
    """
    import google.generativeai as genai

    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

    model = genai.GenerativeModel("gemini-2.5-flash-preview-tts")

    response = model.generate_content(
        "Say in a cheerful tone: Welcome to the multimodal AI tutorial!",
        generation_config=genai.GenerationConfig(
            response_modalities=["AUDIO"],
            speech_config=genai.types.SpeechConfig(
                voice_config=genai.types.VoiceConfig(
                    prebuilt_voice_config=genai.types.PrebuiltVoiceConfig(
                        voice_name="Kore",  # Options: Aoede, Charon, Fenrir, Kore, Puck
                    )
                )
            ),
        ),
    )

    # Extract audio data from the response
    audio_data = response.candidates[0].content.parts[0].inline_data.data

    import wave
    output_path = OUTPUT_DIR / "google_tts.wav"
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(audio_data)
    print(f"[Google TTS] Saved to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("TEXT-TO-SPEECH TUTORIAL")
    print("=" * 60)

    if os.environ.get("OPENAI_API_KEY"):
        print("\n--- OpenAI TTS ---")
        openai_tts()
    else:
        print("\n[SKIP] Set OPENAI_API_KEY to try OpenAI TTS")

    if os.environ.get("GOOGLE_API_KEY"):
        print("\n--- Google TTS ---")
        google_tts()
    else:
        print("\n[SKIP] Set GOOGLE_API_KEY to try Google TTS")

    print("\nDone! Check the 'outputs/' folder for audio files.")
