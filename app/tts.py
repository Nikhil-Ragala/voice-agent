"""Streaming text-to-speech over a pre-opened Deepgram WebSocket."""
import asyncio
import json

from websockets.asyncio.client import connect
from websockets.protocol import State

from . import config


class TTS:
    def __init__(self):
        self.ws = None
        self.lock = asyncio.Lock()

    async def open(self):
        async with self.lock:
            if self.ws is None or self.ws.state is not State.OPEN:
                url = (f"{config.DEEPGRAM_URL}/speak?model={config.TTS_MODEL}"
                       f"&encoding=linear16&sample_rate={config.TTS_RATE}")
                self.ws = await connect(url, additional_headers={"Authorization": f"Token {config.DEEPGRAM_KEY}"})
            return self.ws

    async def reset(self):
        """Drop the socket so no stale audio leaks into the next reply, then reconnect."""
        old, self.ws = self.ws, None
        if old:
            asyncio.create_task(old.close())
        await self.open()

    async def close(self):
        if self.ws:
            await self.ws.close()
