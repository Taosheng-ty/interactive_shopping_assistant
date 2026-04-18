"""
Speech-to-Text (STT) Tutorial
==============================
Transcribe audio files into text using different providers.

Providers covered:
  1. OpenAI Whisper (whisper-1)
  2. OpenAI GPT-4o Audio (native audio input)
  3. Google Gemini (audio input)

Run:
  python 02_speech_stt.py
"""

import os
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def create_sample_audio():
    """Create a sample audio file for testing (uses OpenAI TTS)."""
    from openai import OpenAI
    client = OpenAI()

    sample_path = OUTPUT_DIR / "sample_for_transcription.mp3"
    if not sample_path.exists():
        response = client.audio.speech.create(
            model="tts-1",
            voice="nova",
            input="Artificial intelligence is transforming how we interact with technology. "
                  "From voice assistants to autonomous vehicles, AI is everywhere.",
        )
        response.stream_to_file(str(sample_path))
        print(f"Created sample audio: {sample_path}")
    return sample_path


# ---------------------------------------------------------------------------
# 1. OpenAI Whisper — dedicated transcription model
# ---------------------------------------------------------------------------
def openai_whisper(audio_path: Path):
    """
    Whisper supports: mp3, mp4, mpeg, mpga, m4a, wav, webm
    Max file size: 25 MB

    Features:
      - transcriptions: audio -> text in same language
      - translations: audio in any language -> English text
    """
    from openai import OpenAI
    client = OpenAI()

    # Basic transcription
    with open(audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
        )
    print(f"[Whisper] Transcription: {transcript.text}")

    # With timestamps (verbose JSON)
    with open(audio_path, "rb") as f:
        detailed = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
        )
    print(f"[Whisper] Words with timestamps:")
    if detailed.words:
        for w in detailed.words[:10]:
            print(f"  {w.start:.2f}s - {w.end:.2f}s : {w.word}")

    # Translation (any language -> English)
    with open(audio_path, "rb") as f:
        translation = client.audio.translations.create(
            model="whisper-1",
            file=f,
        )
    print(f"[Whisper] Translation: {translation.text}")

    return transcript.text


# ---------------------------------------------------------------------------
# 2. OpenAI GPT-4o with audio input — understand audio natively
# ---------------------------------------------------------------------------
def openai_gpt4o_audio(audio_path: Path):
    """
    GPT-4o can accept audio as input and reason about it.
    This goes beyond transcription — it can understand tone, emotion, etc.
    """
    import base64
    from openai import OpenAI
    client = OpenAI()

    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode()

    response = client.chat.completions.create(
        model="gpt-4o-audio-preview",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_b64,
                            "format": "mp3",
                        },
                    },
                    {
                        "type": "text",
                        "text": "Transcribe this audio, then describe the speaker's tone and pace.",
                    },
                ],
            }
        ],
    )
    print(f"[GPT-4o Audio] {response.choices[0].message.content}")


# ---------------------------------------------------------------------------
# 3. Google Gemini — audio understanding
# ---------------------------------------------------------------------------
def google_gemini_audio(audio_path: Path):
    """
    Gemini can accept audio files and reason about them.
    Supports: WAV, MP3, AIFF, AAC, OGG, FLAC
    """
    import google.generativeai as genai

    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    model = genai.GenerativeModel("gemini-2.5-flash")

    audio_file = genai.upload_file(str(audio_path))
    print(f"[Gemini] Uploaded: {audio_file.name}")

    response = model.generate_content([
        audio_file,
        "Transcribe this audio word-for-word, then summarize the key points.",
    ])
    print(f"[Gemini Audio] {response.text}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("SPEECH-TO-TEXT TUTORIAL")
    print("=" * 60)

    audio_path = None

    if os.environ.get("OPENAI_API_KEY"):
        print("\n--- Creating sample audio ---")
        audio_path = create_sample_audio()

        print("\n--- OpenAI Whisper ---")
        openai_whisper(audio_path)

        print("\n--- GPT-4o Audio Understanding ---")
        openai_gpt4o_audio(audio_path)
    else:
        print("\n[SKIP] Set OPENAI_API_KEY to try OpenAI STT")

    if os.environ.get("GOOGLE_API_KEY") and audio_path:
        print("\n--- Google Gemini Audio ---")
        google_gemini_audio(audio_path)
    else:
        print("\n[SKIP] Set GOOGLE_API_KEY to try Gemini Audio")

    print("\nDone!")
