# Multimodal AI Tutorial

Hands-on playground for speech, image, video, and multimodal AI.

## Setup

```bash
pip install --user openai anthropic google-genai replicate flask
```

Set your API keys (at minimum, set OPENAI_API_KEY):
```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."   # optional, for Claude vision
export GOOGLE_API_KEY="..."             # optional, for Gemini
export REPLICATE_API_TOKEN="..."        # optional, for Flux/video
```

## Web Apps

### 1. Playground (individual feature demos)
```bash
python app.py
# Open https://localhost:5001
```
Tabs for each modality: TTS, STT, image generation, vision, video generation, multimodal chat.

### 2. Agentic Chat (recommended)
```bash
python agent_chat.py
# Open https://localhost:5002
```
Full conversational assistant that can:
- **Talk & listen** — voice input (mic) + voice output (TTS)
- **Generate images** — just ask "draw me a..." or "create an image of..."
- **Understand images** — upload an image and ask about it
- **Generate videos** — ask "make a video of..."
- Uses GPT-4o with tool-calling to decide when to invoke each capability

### 3. Standalone scripts (no web server)
| File | What it covers |
|------|---------------|
| `01_speech_tts.py` | Text-to-Speech (OpenAI TTS, Google TTS) |
| `02_speech_stt.py` | Speech-to-Text (Whisper, GPT-4o Audio, Gemini) |
| `03_image_generation.py` | Image generation (DALL-E 3, GPT Image, Imagen, Flux) |

## Notes

- Both web apps use HTTPS with a self-signed certificate (accept the browser warning).
- Audio files, generated images, and videos are saved to `./outputs/`.
- The agentic chat stores conversation in memory (resets on server restart).
