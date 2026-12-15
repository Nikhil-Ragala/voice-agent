"""One browser connection: routes audio and video, runs replies, handles barge-in."""
import asyncio
import json
import logging
import re
import time

from . import config, llm
from .stt import STT
from .tts import TTS
from .vad import VAD
from .vision import KeyframeFilter

AUDIO, FRAME = 1, 2   # first byte of every binary message
CLAUSE_END = re.compile(r"[.!?,;:]\s")
FILLER = {"k", "kay", "ok", "okay", "yeah", "yes", "hmm", "hm", "uh", "um", "mm", "ah", "oh"}
log = logging.getLogger("uvicorn.error")


class Session:
    def __init__(self, sock):
        self.sock = sock
        self.vad = VAD(silence_ms=config.SILENCE_MS)
        self.frames = KeyframeFilter()
        self.stt, self.tts = STT(), TTS()
        self.history: list[dict] = []
        self.task: asyncio.Task | None = None
        self.mode = "friend"
        self.last_image = 0.0
        self.carry = ""        # words from a turn cancelled before it was answered
        self.turn = 0
        self.barge_at = None
        self.send_lock = asyncio.Lock()

    async def send(self, message):
        async with self.send_lock:
            if isinstance(message, bytes):
                await self.sock.send_bytes(message)
            else:
                await self.sock.send_json(message)

    async def start(self):
        for result in await asyncio.gather(self.stt.open(), self.tts.open(), llm.warm_up(),
                                           return_exceptions=True):
            if isinstance(result, Exception):
                log.error("connection failed: %s", result)
                await self.send({"type": "error", "message": f"connection failed: {result}"})

    async def handle(self, data: bytes):
        kind, payload = data[0], data[1:]
        if kind == FRAME:
            self.frames.add(payload)
            await self.send({"type": "frame", "received": self.frames.received, "kept": self.frames.kept})
        elif kind == AUDIO:
            events = self.vad.feed(payload)
            for event, info in events:
                if event == "speech_start":
                    await self.interrupt()
            try:
                await self.stt.send(payload)
            except OSError as err:
                log.error("speech-to-text unavailable: %s", err)
            for event, info in events:
                if event == "pause":
                    await self.stt.request_finalize()
                    continue
                log.info("vad: %s", event)
                await self.send({"type": event, **info})
                if event == "speech_end":
                    heard_end = time.perf_counter() - self.vad.silence_chunks * 0.032
                    self.task = asyncio.create_task(self.respond(heard_end))

    async def interrupt(self):
        """Barge-in: silence the browser first, then cancel generation."""
        self.barge_at = time.perf_counter()
        await self.send({"type": "stop"})
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            log.info("barge-in: reply cancelled in %.0f ms", (time.perf_counter() - self.barge_at) * 1000)

    async def client_message(self, msg: dict):
        if msg.get("type") == "mode" and msg.get("mode") in llm.MODES:
            if msg["mode"] != self.mode:
                self.history.clear()   # a new mode starts a fresh conversation
            self.mode = msg["mode"]
            ms = config.COACH_SILENCE_MS if self.mode == "coach" else config.SILENCE_MS
            self.vad.silence_chunks = -(-ms // 32)
        elif msg.get("type") == "interrupt":   # Stop button
            await self.interrupt()
            self.barge_at, self.carry = None, ""   # not a spoken barge-in
        elif msg.get("type") == "stopped" and self.barge_at and msg.get("was_playing"):
            # detection window + round trip until the browser confirms silence
            total = self.vad.start_chunks * 32 + (time.perf_counter() - self.barge_at) * 1000
            self.record({"kind": "barge_in", "total_ms": round(total)})

    def record(self, row: dict):
        log.info("metrics %s", row)
        with config.METRICS_FILE.open("a") as f:
            f.write(json.dumps({"time": time.time(), **row}) + "\n")

    async def respond(self, heard_end: float):
        self.turn += 1
        turn, marks, said, user = self.turn, {}, "", ""

        def mark(name):
            marks.setdefault(name, round((time.perf_counter() - heard_end) * 1000))

        mark("endpoint_ms")
        tts_used = False
        late = {"hit": False}
        me = asyncio.current_task()
        timer = asyncio.get_running_loop().call_later(20, lambda: (late.update(hit=True), me.cancel()))
        try:
            merged = bool(self.carry)
            user = f"{self.carry} {await self.stt.finalize()}".strip()
            self.carry = ""
            mark("stt_ms")
            log.info("turn %d heard: %s", turn, user)
            if all(w.strip(".,!?").lower() in FILLER for w in user.split()):
                await self.send({"type": "idle"})
                return
            await self.send({"type": "user", "text": user, "merged": merged})
            ws = await self.tts.open()
            flushes = {"sent": 0, "done": 0}
            llm_done = asyncio.Event()

            async def play():
                async for chunk in ws:
                    if isinstance(chunk, bytes):
                        if "ttfab_ms" not in marks:
                            log.info("turn %d: first audio", turn)
                        mark("ttfab_ms")
                        await self.send(chunk)
                    elif json.loads(chunk).get("type") == "Flushed":
                        flushes["done"] += 1
                        if llm_done.is_set() and flushes["done"] >= flushes["sent"]:
                            return

            player = asyncio.create_task(play())
            try:
                pending = ""

                async def speak(text, flush):
                    await ws.send(json.dumps({"type": "Speak", "text": text}))
                    if flush:
                        flushes["sent"] += 1
                        await ws.send(json.dumps({"type": "Flush"}))

                image, info = self.frames.data_url(), {}
                log.info("turn %d: asking the model", turn)
                if image and self.mode == "coach" and time.monotonic() - self.last_image < 20:
                    image = None
                elif image:
                    self.last_image = time.monotonic()
                if image:
                    await self.send({"type": "view", "image": image})
                async for token in llm.stream_reply(self.history, user, image, self.mode, info):
                    mark("llm_ms")
                    said += token
                    pending += token
                    cut = list(CLAUSE_END.finditer(pending))
                    end = cut[-1].end() if cut else 0
                    if not end and not flushes["sent"] and len(pending.split()) > 4:
                        end = pending.rfind(" ") + 1   # whole words only
                    if end:
                        tts_used = True
                        # flush only the first clause: Deepgram limits flushes per minute
                        await speak(pending[:end], flushes["sent"] == 0)
                        pending = pending[end:]
                llm_done.set()
                if said:
                    tts_used = True
                    await speak(pending or " ", True)
                    await asyncio.wait_for(player, 15)
                else:
                    log.warning("turn %d: the model returned no text", turn)
            finally:
                player.cancel()
                await asyncio.gather(player, return_exceptions=True)

            self.remember(user, said)
            await self.send({"type": "assistant", "text": said, "marks": marks,
                             "saw": info.get("saw", False)})
            self.record({"kind": "turn", "turn": turn, **marks,
                         "frames_received": self.frames.received, "frames_kept": self.frames.kept})
        except asyncio.CancelledError:
            if late["hit"]:
                log.error("turn %d timed out after 20 s; reached: %s", turn, sorted(marks))
                asyncio.create_task(self.tts.reset())
                await self.send({"type": "error", "message": "That took too long. Please say it again."})
                return
            if "ttfab_ms" in marks:
                self.remember(user, said + " (interrupted)")
            else:
                self.carry = user or self.carry   # still talking: merge with what follows
            if tts_used:
                asyncio.create_task(self.tts.reset())
            raise
        except Exception as err:
            log.error("reply failed: %s", err)
            await self.send({"type": "error", "message": str(err) or "Something went wrong. Please say it again."})
            asyncio.create_task(self.tts.reset())
        finally:
            timer.cancel()

    def remember(self, user, said):
        self.history += [{"role": "user", "content": user}, {"role": "assistant", "content": said}]
        del self.history[:-2 * config.HISTORY_TURNS]

    async def close(self):
        if self.task:
            self.task.cancel()
        await asyncio.gather(self.stt.close(), self.tts.close(), return_exceptions=True)
