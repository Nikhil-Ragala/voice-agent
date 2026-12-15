"""All settings in one place. Anything here can be overridden in .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GROQ_KEY = os.getenv("GROQ_API_KEY", "")
DEEPGRAM_KEY = os.getenv("DEEPGRAM_API_KEY", "")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1")
DEEPGRAM_URL = os.getenv("DEEPGRAM_URL", "wss://api.deepgram.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
STT_MODEL = os.getenv("STT_MODEL", "nova-3")
TTS_MODEL = os.getenv("TTS_MODEL", "aura-2-thalia-en")
SILENCE_MS = int(os.getenv("SILENCE_MS", "256"))       # pause that ends an utterance
SCENE_THRESHOLD = float(os.getenv("SCENE_THRESHOLD", "12"))  # 0-255 mean pixel change
COACH_SILENCE_MS = int(os.getenv("COACH_SILENCE_MS", "700"))  # interview answers have pauses
TTS_RATE = 24000
HISTORY_TURNS = 6
METRICS_FILE = ROOT / "metrics.jsonl"
