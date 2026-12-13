"""Keyframe filter: keep a webcam frame only when the scene has visibly changed."""
import base64
import io
import time

import numpy as np
from PIL import Image

from . import config


class KeyframeFilter:
    def __init__(self, threshold=config.SCENE_THRESHOLD, max_age=2.0):
        self.threshold, self.max_age = threshold, max_age
        self.thumb = None
        self.jpeg = None
        self.kept_at = 0.0
        self.received = self.kept = 0

    def add(self, jpeg: bytes, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        try:
            img = Image.open(io.BytesIO(jpeg))
            img.draft("L", (64, 48))   # cheap partial JPEG decode
            thumb = np.asarray(img.convert("L").resize((32, 24)), dtype=np.float32)
        except OSError:
            return False
        self.received += 1
        change = 255.0 if self.thumb is None else float(np.abs(thumb - self.thumb).mean())
        if change < self.threshold and now - self.kept_at < self.max_age:
            # same scene: swap in a clearer shot (JPEG size grows with detail)
            if len(jpeg) > 1.05 * len(self.jpeg):
                self.jpeg = jpeg
            return False
        self.thumb, self.jpeg, self.kept_at = thumb, jpeg, now
        self.kept += 1
        return True

    def data_url(self) -> str | None:
        if self.jpeg is None:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(self.jpeg).decode()
