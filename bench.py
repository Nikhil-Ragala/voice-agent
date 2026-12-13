"""Benchmark: replay one spoken question N times against the running server.

    python bench.py --runs 10
"""
import argparse
import asyncio
import io
import json
import statistics
import time

import httpx
from PIL import Image, ImageDraw
from websockets.asyncio.client import connect

from app import config

QUESTION = "What object can you see in the picture, and what colour is it?"


def question_audio() -> bytes:
    cache = config.ROOT / "bench_question.pcm"
    if not cache.exists():
        url = config.DEEPGRAM_URL.replace("wss", "https").replace("ws:", "http:")
        res = httpx.post(f"{url}/speak?model={config.TTS_MODEL}&encoding=linear16&sample_rate=16000&container=none",
                         headers={"Authorization": f"Token {config.DEEPGRAM_KEY}"},
                         json={"text": QUESTION}, timeout=30)
        res.raise_for_status()
        cache.write_bytes(res.content)
    return cache.read_bytes()


def test_image() -> bytes:
    img = Image.new("RGB", (640, 480), "white")
    ImageDraw.Draw(img).ellipse((200, 120, 440, 360), fill="red")
    out = io.BytesIO()
    img.save(out, "JPEG")
    return out.getvalue()


async def one_run(url, pcm, image):
    async with connect(url, max_size=None) as ws:
        await ws.send(b"\x02" + image)
        first_audio, answer, marks = None, "", {}
        speech_over = None

        async def talk():
            nonlocal speech_over
            silence = bytes(1024)
            chunks = [silence] * 10 + [pcm[i:i + 1024].ljust(1024, b"\0") for i in range(0, len(pcm), 1024)]
            loud = [i for i, c in enumerate(chunks)
                    if max(map(abs, memoryview(c).cast("h"))) > 500]
            for i, c in enumerate(chunks):
                await ws.send(b"\x01" + c)
                if i == loud[-1]:
                    speech_over = time.perf_counter()   # user stops talking here
                await asyncio.sleep(0.032)   # real-time pace, like a live mic
            while True:
                await ws.send(b"\x01" + silence)
                await asyncio.sleep(0.032)

        talker = asyncio.create_task(talk())
        try:
            async with asyncio.timeout(45):
                async for msg in ws:
                    if isinstance(msg, bytes):
                        if first_audio is None and speech_over:
                            first_audio = (time.perf_counter() - speech_over) * 1000
                        continue
                    m = json.loads(msg)
                    if m["type"] == "assistant" and speech_over:
                        answer, marks = m["text"], m["marks"]
                        break
                    if m["type"] == "error":
                        raise RuntimeError(m["message"])
        finally:
            talker.cancel()
        return first_audio, marks, answer


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--gap", type=float, default=22, help="seconds between runs (Groq free-tier limit)")
    p.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    args = p.parse_args()
    pcm, image, results, correct = question_audio(), test_image(), [], 0
    for i in range(args.runs):
        try:
            ttfab, marks, answer = await one_run(args.url, pcm, image)
        except Exception as err:
            print(f"run {i + 1}: failed: {err!r}")
        else:
            ok = "red" in answer.lower()
            if ttfab is not None:
                results.append(ttfab)
                correct += ok
            print(f"run {i + 1}: TTFAB {ttfab or 0:.0f} ms | {marks} | {'correct' if ok else 'WRONG'}: {answer}")
        if i < args.runs - 1:
            await asyncio.sleep(args.gap)
    if results:
        s = sorted(results)
        print(f"\nTTFAB over {len(s)} runs: median {statistics.median(s):.0f} ms, "
              f"p95 {s[min(len(s) - 1, int(0.95 * len(s)))]:.0f} ms, min {s[0]:.0f}, max {s[-1]:.0f}")
        print(f"visual-verbal accuracy: {correct}/{len(s)}")


if __name__ == "__main__":
    asyncio.run(main())
