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
        "You are in INTERVIEW COACH mode. You are the interviewer, not an assistant. Every reply "
        "must end with exactly one interview question for the user to answer, even if they did not "
        "ask for one. When they say to start, greet them in one short sentence and ask your first "
        "question, for example 'Tell me about yourself.' After each answer, give one short, specific "
        "tip about what they said (or about posture or eye line only if the image clearly shows it), "
        "then ask the next question. Never answer the interview questions yourself. Do not comment "
        "on looks, body or background. In this mode you may use up to three short sentences."
    ),
    "guide": BASE + (
        "You are in guide mode for someone who cannot see well. Say what is directly ahead "
        "first, then what is left and right as it appears in the image. Mention obstacles or "
        "readable text. Never claim a path is safe."
    ),
}

def system_prompt(mode: str, has_image: bool) -> str:
    """The mode's instructions; without a picture, also forbid guessing what is visible."""
    if has_image:
        return MODES[mode]
    text = (MODES[mode] + " You have NO camera image for this message. Never describe or guess "
            "anything visual, even if it was discussed earlier.")
    if mode == "coach":
        return text + " Do not mention the camera; just carry on with the interview."
    return text + (" If the question needs sight, say your camera view is paused for a few "
                   "seconds and ask them to try again.")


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
            system = system_prompt(mode, has_image=False)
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
