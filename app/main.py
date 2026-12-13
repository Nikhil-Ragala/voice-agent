"""Server: one WebSocket carries mic audio and webcam frames in, speech out."""
import json
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .session import Session

log = logging.getLogger("uvicorn.error")
app = FastAPI()
app.mount("/static", StaticFiles(directory=config.ROOT / "static"), name="static")

for name, key in (("GROQ_API_KEY", config.GROQ_KEY), ("DEEPGRAM_API_KEY", config.DEEPGRAM_KEY)):
    log.info("%s: %s", name, "found" if key else "MISSING (check .env)")


@app.get("/")
def index():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    session = Session(sock)
    try:
        await session.start()
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await session.handle(msg["bytes"])
            elif msg.get("text"):
                await session.client_message(json.loads(msg["text"]))
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()
