"""Streaming voice activity detection with Silero VAD (ONNX, CPU)."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16000
CHUNK = 512      # samples per model step (32 ms)
CONTEXT = 64     # samples of the previous chunk the model also needs
MODEL = Path(__file__).resolve().parent.parent / "models" / "silero_vad.onnx"

_opts = ort.SessionOptions()
_opts.intra_op_num_threads = 1
_session = ort.InferenceSession(str(MODEL), _opts, providers=["CPUExecutionProvider"])


class VAD:
    """Feed 16-bit mono PCM; get ('speech_start' | 'speech_end', info) events."""

    def __init__(self, start_th=0.6, end_th=0.35, start_ms=96, silence_ms=300):
        self.start_th, self.end_th = start_th, end_th
        self.start_chunks = start_ms // 32
        self.silence_chunks = -(-silence_ms // 32)
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.speaking = False
        self.run = 0      # consecutive chunks pointing towards a state change
        self.length = 0   # chunks since speech started

    def _probability(self, chunk):
        x = np.concatenate([self.context, chunk])[None, :]
        out, self.state = _session.run(
            None, {"input": x, "state": self.state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)}
        )
        self.context = chunk[-CONTEXT:]
        return float(out[0, 0])

    def feed(self, pcm: bytes):
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        self.pending = np.concatenate([self.pending, samples])
        events = []
        while len(self.pending) >= CHUNK:
            chunk, self.pending = self.pending[:CHUNK], self.pending[CHUNK:]
            p = self._probability(chunk)
            if not self.speaking:
                self.run = self.run + 1 if p >= self.start_th else 0
                if self.run >= self.start_chunks:
                    self.speaking, self.length, self.run = True, self.run, 0
                    events.append(("speech_start", {}))
            else:
                self.length += 1
                self.run = self.run + 1 if p < self.end_th else 0
                if self.run == 2:
                    events.append(("pause", {}))
                if self.run >= self.silence_chunks:
                    ms = (self.length - self.run) * 32
                    self.speaking, self.run = False, 0
                    events.append(("speech_end", {"speech_ms": ms}))
        return events
