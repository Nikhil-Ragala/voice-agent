# Nova: Real-Time Multimodal Voice Agent

**Author:** Nikhil Ragala &nbsp;|&nbsp; **Challenge:** Real-Time Multimodal Voice Agent (Sub-500ms Video-to-Speech Streaming)

## Overview

This project is a voice assistant, named **Nova**, that runs in the browser. The user talks to it while
the webcam is on. Nova listens, looks at what the camera currently shows, and answers out loud, one
chunk of audio at a time. The user can interrupt at any moment and Nova stops speaking immediately.

Most voice assistants work in strict turns: transcribe the whole utterance, send it to a language model
with one still image, wait for the whole answer, then turn it into speech. That adds up to 2.5-5 seconds
of silence after the user stops talking. This project replaces the sequence with **streams that overlap**:
speech is transcribed while the user is still finishing, the reply is generated as a stream of tokens, and
speech synthesis starts on the first few words, before the sentence is complete.

**Results in brief** (details in *Evaluation* below):

| Requirement | Target | Result | Status |
|---|---|---|---|
| Time to first audio after the user stops speaking | < 500 ms | median **1952 ms** over 10 runs (range 1555-2057) | **Not met** |
| Cancel generation and playback on interruption | < 150 ms | **97 ms** (one live measurement) | Met |
| Continuous video without overloading the model | required | about 73% of frames dropped; one image sent per question | Met |
| Conversation memory across turns | required | last 6 exchanges kept | Met |
| Visual-verbal accuracy | not specified | 10/10 named the object; 4/10 also invented extra shapes | Partly |

Latency is about four times the target. It is still lower than the 2.5-5 s the challenge quotes for
sequential systems, and the *Analysis* section below explains where the time goes. To try it yourself, go to *Quick start*.

## Quick start

You need Python 3.10 or newer, Chrome, headphones (otherwise Nova can hear and interrupt herself) and two
free API keys: [Groq](https://console.groq.com) and [Deepgram](https://console.deepgram.com).

1. Create a file named `.env` in the project folder:

   ```
   GROQ_API_KEY=your_groq_key
   DEEPGRAM_API_KEY=your_deepgram_key
   ```

2. Install and run.

   Windows:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn app.main:app --port 8000
   ```

   macOS / Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn app.main:app --port 8000
   ```

   Docker (not build-tested): `docker build -t voice-agent . && docker run --env-file .env -p 8000:8000 voice-agent`

3. Open http://localhost:8000, click **Start**, and allow microphone and camera.

Groq's free tier allows only a few image questions per minute. Leave about 20 seconds between questions;
when the limit is hit Nova says her camera view is paused.

To measure it yourself (the server must be running):

```
python -m unittest            # unit tests
python bench.py --runs 10     # about 4 minutes
```

Every real turn and interruption is also appended to `metrics.jsonl`.

## System design

![Architecture](docs/architecture.svg)

The browser sends microphone audio and webcam frames over **one WebSocket**. The server is an asynchronous
Python program (FastAPI) in which each job is a separate module:

| Module | Responsibility |
|---|---|
| `app/main.py` | WebSocket endpoint, nothing else |
| `app/session.py` | orchestration: routes input, runs each reply as a task, handles interruption, writes metrics |
| `app/vad.py` | voice activity detection (Silero VAD, ONNX, CPU) |
| `app/vision.py` | keyframe filter |
| `app/stt.py`, `app/llm.py`, `app/tts.py` | clients for speech-to-text, vision-language model, text-to-speech |
| `static/` | browser client: capture, playback, interface |
| `bench.py` | repeatable latency and accuracy benchmark |

**What happens in one turn**

1. Audio and frames stream in continuously. Audio goes to the VAD and straight on to Deepgram, which
   returns interim transcripts while the user is still talking. Frames go to the keyframe filter.
2. After 64 ms of silence the server asks Deepgram to finalise the transcript. It does not wait for the
   full 256 ms pause to end; in the final benchmark the transcript was ready a median of 136 ms after the pause ended.
3. After 256 ms of silence the utterance is over. The server starts a reply task with the transcript, the
   current keyframe and the conversation history, and sends them to the vision-language model.
4. Tokens stream back. As soon as the first clause (or about five words) exists it goes to the
   text-to-speech service, which returns audio chunks that are forwarded to the browser and queued for
   gapless playback.
5. If the user starts speaking again, the VAD fires, the server tells the browser to stop, cancels the task
   and resets the speech connection.

**Design choices**

- *Decoupled stages.* Input handling, inference and playback never block each other. A reply is one asyncio
  task, so cancelling it cancels everything downstream in one call.
- *No setup time inside a turn.* The speech-to-text and text-to-speech sockets are opened when the page
  connects, and one HTTP client keeps its connection to the model provider open.
- *Reasoning switched off.* The model's "thinking" mode is disabled (`reasoning_effort: none`) because
  hidden reasoning tokens would add delay before the first audible word. Answers are capped at 120 tokens,
  which suits one or two spoken sentences.
- *Binary protocol.* Every binary message starts with one byte (1 = audio, 2 = frame). Server events are small
  JSON messages.

## How each phase was implemented

### Phase 1: Streaming ingestion and voice activity detection

The browser captures the microphone at 16 kHz with echo cancellation and noise suppression, cuts it into
512-sample (32 ms) 16-bit blocks in an AudioWorklet, and sends each block immediately. Webcam frames are
sent as 640x480 JPEGs twice per second. The client reconnects automatically if the socket drops.

On the server, Silero VAD scores each 32 ms block for speech probability. Two thresholds are used so the
detector does not flicker:

- speech **starts** after 3 consecutive blocks (96 ms) at probability >= 0.6
- speech **ends** after 8 consecutive blocks (256 ms) below 0.35
- a **pause** event fires after 2 quiet blocks (64 ms), used to finalise the transcript early

The 256 ms end-of-speech pause is the main tuning knob (`SILENCE_MS`): shorter is faster but cuts people
off mid-sentence.

### Phase 2: Dynamic visual buffering and token optimisation

A language model counts every image as 2,048 input tokens on this provider. Sending every frame would mean
about 4,100 tokens per second of video, which would fill the 131k-token context window in roughly half a
minute and far exceeds the free tier's 8,000 tokens per minute. The filter therefore keeps **one current
frame** and the model sees that frame only, once per question.

For each incoming frame the server makes a 32x24 grayscale thumbnail and compares it with the stored
keyframe by mean absolute pixel difference (scale 0-255):

- difference >= 12: the scene changed, so this frame becomes the new keyframe
- difference < 12 but the keyframe is older than 2 s: refresh it, so the image is never more than about
  2.5 s old
- otherwise the frame is dropped, except that a visibly more detailed shot of the same scene (larger JPEG)
  replaces the stored one, which keeps motion-blurred frames out

Across five live sessions **204 of 767 frames (27%) became keyframes**; 73% were dropped. The filter's
effect on the model is that it always receives the newest meaningful view in a single image.

### Phase 3: Pipelined streaming inference

Every network hop streams, so nothing waits for a complete result:

- **Speech to text:** Deepgram `nova-3` over WebSocket with interim results.
- **Vision-language model:** `qwen/qwen3.8-27b` on Groq, streaming tokens. The prompt contains the
  system instruction for the current mode, the last six exchanges and the user's words with the keyframe
  attached. If the provider rate-limits the request, it is retried once without the image and the model is
  told explicitly that it has no picture. (Early builds simply dropped the image and the model sometimes
  guessed.)
- **Text to speech:** Deepgram `aura-2-thalia-en` over WebSocket. The first chunk of reply text (a clause, or
  about five words) is sent and flushed immediately, the rest follows as it arrives, and a final flush ends
  the reply. Audio comes back as 24 kHz PCM and is played in order without gaps.

Very short filler such as "okay" or "yeah" is ignored, so it does not spend a rate-limited model call.

### Phase 4: Interruption handling and final optimisation

While Nova is speaking, the VAD keeps running. As soon as it confirms speech (96 ms), the server:

1. tells the browser to stop, and the browser silences every queued audio buffer at once;
2. cancels the reply task, which stops token generation and speech synthesis;
3. closes and re-opens the text-to-speech socket so no stale audio leaks into the next reply;
4. keeps any words from a turn that was cancelled before being answered, and merges them into the next
   one, so a user who pauses and then continues is not misheard.

The interrupted reply is saved in the history marked "(interrupted)". A **Stop** button gives the same
effect on demand.

## Additional features

- **Three modes**, switched from the interface: *Friend* (relaxed chat), *Interview coach* (asks one
  interview question at a time and gives one specific tip, told not to comment on looks) and *Guide* (says
  what is ahead, left and right, and mentions obstacles or readable text; a demonstration, not a safety aid).
- **Agent's eye view:** the page shows the exact picture sent to the model, whether it was actually used,
  and a bar for each pipeline stage with its time in milliseconds.
- **Metrics log:** every turn and interruption is appended to `metrics.jsonl`.

## Evaluation

### Method

`bench.py` replays one recorded question ("What object can you see in the picture, and what colour is it?",
generated with Deepgram speech synthesis) through the real server and the real Groq and Deepgram services.
It sends a synthetic test image (a red circle on white), streams the audio at real-time speed, starts a
timer at the last audible block of the question, and stops it at the first byte of reply audio. Each run
uses a fresh connection, with 22 s between runs to stay under the free-tier limit. Accuracy is a keyword
check for "red" in the reply. All latency figures below come from live services on a Windows laptop in
India; simulated services were used only to test program logic.

### Time to first audio (10 runs per build)

| | Earlier build (11 Dec) | Final build (13 Dec) |
|---|---|---|
| Median | 1871 ms | **1952 ms** |
| Fastest / slowest | 1554 / 2496 ms | 1555 / 2057 ms |
| Named the red circle | 10/10 | 10/10 |
| Also described shapes that are not there | 2/10 (1 more unsure) | 4/10 |

Ten runs is a small sample, so the 80 ms difference between the builds is within normal variation (the
final build adds the Nova interface and new prompts, and it also sends the picture to the browser before
calling the model, which sits in the delay path).

### Where the time goes (median per stage, from the server's own clock)

| Stage | Earlier build | Final build |
|---|---|---|
| End-of-speech pause | 256 ms | 256 ms |
| Final transcript ready | 82 ms | 136 ms |
| Vision model, first token | 523 ms | 584 ms |
| Reply text to first audio byte | 704 ms | 768 ms |
| **Server total** | **1609 ms** | **1740 ms** |

`bench.py` reports about 210-260 ms more than the server total, because its timer starts at the last loud
block of the question while the server's starts when the VAD decides speech has ended. The larger figure
is used as the headline. The last stage includes both the model producing its first clause and the speech
service synthesising it; they were not measured separately.

### Interruption

On the earlier build one live interruption took **97 ms** from the user's voice to confirmed silence: 96 ms
for the VAD to confirm speech, plus about 1 ms for the stop message to reach the browser and be
acknowledged (browser and server were on the same machine). Server-side cancellation measured 0-13 ms in
five further live interruptions. The figure does not include audio hardware buffering.

### Frame filtering

204 of 767 received frames became keyframes across five live sessions, a 73% reduction, with the model
receiving one image per question.

### Live testing

Room descriptions were generally accurate (wall colour, wardrobe, bed, headphones, shirt colour). Small
objects such as a pen were sometimes only vaguely identified, and one early reply described the wrong shirt,
most likely because the rate limiter had dropped the image, which led to the "no picture" instruction.
Speech recognition occasionally misheard words ("room" as "role"). With the free tier, roughly three image
questions per minute work; after that Nova says her camera view is paused.

## Analysis: why 500 ms was not reached

The four stages above add to about 1.7 s before the benchmark's extra offset. About 15% of the server
total is the deliberate pause that decides the user has finished, and most of the rest is two calls to
hosted free-tier services reached over the internet from India. Changes that would reduce each stage, **none of which were tried**:

- *Pause:* shorten to 100-150 ms with a smarter end-of-turn model, accepting more false cut-offs.
- *Model:* send the preview picture to the browser after the call starts instead of before it; start the model on the interim transcript before the pause ends and discard it if the words
  change; shrink the image from 640x480 to reduce prefill; run the server in the provider's region.
- *Voice:* use a speech service advertising first audio under 100 ms, or a self-hosted model, and start
  speaking from a shorter first chunk.
- *Everything together:* self-host speech recognition, the vision model and speech synthesis on one GPU so
  that no stage crosses the internet.

## Limitations

- The **500 ms target is not met.** The measured median is 1952 ms.
- **Free-tier rate limit.** About three image questions per minute; beyond that the picture is withheld.
- **Accuracy test is narrow:** one synthetic image and a keyword check. In 4 of 10 final-build answers the
  model invented partial shapes at the image edges. Information retention by the keyframe filter was not
  measured beyond the counts above, and VAD precision was checked on live speech but not against labelled data.
- **Interruption** has one timed live sample, taken on the earlier build.
- Headphones are needed; otherwise Nova can hear and interrupt herself.
- Transport is WebSocket, not WebRTC. The Dockerfile has not been build-tested.

## Conclusion

The project delivers a working end-to-end streaming voice agent with live vision: continuous capture,
voice detection, frame filtering, pipelined inference, conversation memory and fast interruption, with
clean separation between modules and measured results for each requirement. Interruption meets its target,
and first-audio latency (about 1.95 s) is well below sequential designs but still four times the 500 ms goal.
Reaching the goal would most likely need changes to where the models run, not only to the application code.

## Configuration

Optional settings go in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `SILENCE_MS` | 256 | pause that ends your turn (shorter is faster but may cut you off) |
| `COACH_SILENCE_MS` | 700 | pause that ends your turn in Interview coach mode (answers are longer, with pauses) |
| `SCENE_THRESHOLD` | 12 | pixel change (0-255) that counts as a new scene |
| `LLM_MODEL` | `qwen/qwen3.8-27b` | vision-language model on Groq |
| `STT_MODEL` | `nova-3` | Deepgram speech-to-text model |
| `TTS_MODEL` | `aura-2-thalia-en` | Deepgram voice |

## Repository contents

```
app/            server: main.py, session.py, vad.py, vision.py, stt.py, llm.py, tts.py, config.py
static/         browser client (capture, playback, interface)
models/         Silero VAD model
tests/          unit tests
bench.py        latency and accuracy benchmark
results/        raw benchmark output (benchmark-final.txt is the final build)
docs/           architecture diagram
REPORT.md/.pdf  the same write-up as this page, as a standalone report
```

## Credits

Voice activity detection uses the [Silero VAD](https://github.com/snakers4/silero-vad) model (MIT licence).


