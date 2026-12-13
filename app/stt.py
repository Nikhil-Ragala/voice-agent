"""Streaming speech-to-text over one long-lived Deepgram WebSocket."""
import asyncio
import json
import logging

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from . import config

log = logging.getLogger("uvicorn.error")


class STT:
    def __init__(self):
        self.ws = self.reader = None
        self.finals: list[str] = []
        self.interim = ""
        self.finalized = asyncio.Event()
        self.lock = asyncio.Lock()
        self.requested = False

    async def open(self):
        async with self.lock:
            if self.ws is not None:
                return
            url = (f"{config.DEEPGRAM_URL}/listen?model={config.STT_MODEL}&encoding=linear16"
                   "&sample_rate=16000&channels=1&interim_results=true&smart_format=true")
            self.ws = await connect(url, additional_headers={"Authorization": f"Token {config.DEEPGRAM_KEY}"})
            self.reader = asyncio.create_task(self._read(self.ws))

    async def _read(self, ws):
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") != "Results":
                    continue
                text = msg["channel"]["alternatives"][0]["transcript"].strip()
                if msg.get("is_final"):
                    if text:
                        self.finals.append(text)
                    self.interim = ""
                else:
                    self.interim = text
                if msg.get("from_finalize"):
                    self.finalized.set()
        except ConnectionClosed:
            log.warning("speech-to-text connection closed")
        finally:
            if self.ws is ws:
                self.ws = None   # reconnect on the next audio chunk

    async def send(self, pcm: bytes):
        if self.ws is None:
            await self.open()
        try:
            await self.ws.send(pcm)
        except (ConnectionClosed, AttributeError):
            self.ws = None

    async def request_finalize(self):
        """Ask Deepgram to flush its buffer without waiting for the answer."""
        if self.ws is None:
            return
        self.finalized.clear()
        try:
            await self.ws.send(json.dumps({"type": "Finalize"}))
            self.requested = True
        except ConnectionClosed:
            pass

    async def finalize(self, timeout=0.7) -> str:
        """Flush Deepgram's buffer and return everything heard since the last call."""
        if not self.requested:
            await self.request_finalize()
        if self.requested:
            try:
                await asyncio.wait_for(self.finalized.wait(), timeout)
            except (asyncio.TimeoutError, ConnectionClosed):
                pass
        text = " ".join(self.finals + ([self.interim] if self.interim else []))
        self.finals, self.interim, self.requested = [], "", False
        return text

    async def close(self):
        if self.reader:
            self.reader.cancel()
        if self.ws:
            await self.ws.close()
