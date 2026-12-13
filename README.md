# Real-time multimodal voice agent

Talk to an assistant that sees you through your webcam, answers aloud, and stops when you interrupt.

## Features

- **Three modes:** Friend, Interview coach, and Guide (describes what is ahead; a demo, not a safety aid)
- **Agent's eye view:** the exact picture sent to the model, with time spent in each stage
- Spoken barge-in plus a Stop button

## Results

| | Target | Measured |
|---|---|---|
| Time to first audio, median of 10 | < 500 ms | 1952 ms (not met) |
| Barge-in | < 150 ms | 97 ms (one sample) |

Details in [REPORT.md](REPORT.md) and `results/benchmark-final.txt`.

## Run

1. Create `.env` with `GROQ_API_KEY=...` and `DEEPGRAM_API_KEY=...`
2. Windows:

       python -m venv .venv
       .venv\Scripts\activate
       pip install -r requirements.txt
       uvicorn app.main:app --port 8000

   Or Docker: `docker build -t voice-agent . && docker run --env-file .env -p 8000:8000 voice-agent`
3. Open http://localhost:8000 and click Start. Use headphones.

## Architecture

    browser mic  --16 kHz PCM--+                +--> Silero VAD --> speech start (barge-in) / end
    browser cam  --JPEG 2 fps--+--WebSocket--> server --> Deepgram STT (streaming)
                                                   --> keyframe filter (latest changed frame)
                      on speech end: transcript + keyframe + history --> Groq VLM (streaming)
                                                   --> Deepgram TTS (streaming) --> browser playback

| File | Job |
|---|---|
| `app/main.py` | WebSocket transport |
| `app/session.py` | orchestration, barge-in, context, metrics |
| `app/vad.py` | voice activity detection |
| `app/vision.py` | keyframe filtering |
| `app/stt.py`, `app/llm.py`, `app/tts.py` | streaming inference clients |

## Measure

    python -m unittest
    python bench.py --runs 10     # server must be running

Every turn and barge-in is also appended to `metrics.jsonl`.

- **TTFAB**: `bench.py` times from the last audible block of the question to the first reply audio.
  The server's own figure (in `metrics.jsonl`) starts where the VAD heard speech stop.
- **Barge-in**: 96 ms detection window plus the round trip until the browser confirms silence.

## Settings (`.env`)

`SILENCE_MS`, `SCENE_THRESHOLD`, `LLM_MODEL`, `STT_MODEL`, `TTS_MODEL`

## Limits

Groq's free tier allows few image requests per minute. When it is hit, the reply is generated
without the image and the agent says it cannot see.

`models/silero_vad.onnx` is from [Silero VAD](https://github.com/snakers4/silero-vad) (MIT licence).
