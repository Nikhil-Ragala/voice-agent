"""Streaming vision-language replies from Groq."""
import json
import logging

import httpx

from . import config

log = logging.getLogger("uvicorn.error")

BASE = (
    "You are Nova, a friendly voice assistant who can see the user through their webcam. "
    "The attached image is the current camera view. Reply in one or two short spoken "
    "sentences in plain English, with no markdown or emoji. Describe only what you can "
    "actually see; if you are unsure, say so. "
)

MODES = {
    "friend": BASE + "Chat like a warm, relaxed friend.",
    "coach": BASE + (
        "You are in interview coach mode. Ask one interview question at a time. After each "
        "answer give one specific, kind tip about the answer, or about posture, eye line or "
        "framing if the image clearly shows it. Do not judge looks, body or background."
    ),
    "guide": BASE + (
        "You are in guide mode for someone who cannot see well. Say what is directly ahead "
        "first, then what is left and right as it appears in the image. Mention obstacles or "
        "readable text. Never claim a path is safe."
    ),
}

# One shared client keeps the TLS connection open between turns.
client = httpx.AsyncClient(timeout=20)


def _headers():
    return {"Authorization": f"Bearer {config.GROQ_KEY}"}


async def warm_up():
    try:
        await client.get(f"{config.GROQ_URL}/models", headers=_headers())
    except httpx.HTTPError as err:
        log.warning("could not reach Groq: %s", err)


async def stream_reply(history: list, text: str, image: str | None, mode: str, info: dict):
    """Yield reply tokens. On a rate limit, retry once without the image."""
    for attempt_image in ([image, None] if image else [None]):
        content = text
        system = MODES[mode]
        if attempt_image:
            content = [{"type": "text", "text": text},
                       {"type": "image_url", "image_url": {"url": attempt_image}}]
        else:
            system = (
                "You are Nova, a friendly voice assistant. You have NO camera image for this message. "
                "Never describe or guess anything visual, even if it was discussed earlier. If the "
                "question needs sight, say your camera view is paused for a few seconds and ask "
                "them to try again. Reply in one short spoken sentence."
            )
        body = {
            "model": config.LLM_MODEL,
            "messages": [{"role": "system", "content": system}, *history,
                         {"role": "user", "content": content}],
            "reasoning_effort": "none",
            "max_completion_tokens": 120,
            "temperature": 0.4,
            "stream": True,
        }
        async with client.stream("POST", f"{config.GROQ_URL}/chat/completions",
                                 headers=_headers(), json=body) as res:
            if res.status_code == 429 and attempt_image:
                log.warning("Groq rate limit: retrying without the image")
                continue
            info["saw"] = bool(attempt_image)
            if res.status_code != 200:
                detail = (await res.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"Groq {res.status_code}: {detail}")
            async for line in res.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices")
                token = choices[0]["delta"].get("content") if choices else None
                if token:
                    yield token
            return
