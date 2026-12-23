"""Project settings. Change values here instead of inside the code."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp"
MODELS_DIR = BASE_DIR / "models"
NOTES_DIR = BASE_DIR / "notes"
STT_SAMPLES_DIR = BASE_DIR / "tests" / "stt_samples"

# ============================================================
# Week 1 — Audio format
# ============================================================
# Whisper expects 16 kHz mono audio, so we record in that format from day one.
SAMPLE_RATE = 16000   # samples per second (Hz)
CHANNELS = 1          # 1 = mono, 2 = stereo
DTYPE = "int16"       # 16-bit samples, the standard for WAV files

RECORD_SECONDS = 5    # default length for fixed-time recording

# None = system default. Or a device number (e.g. 3) or part of a name (e.g. "USB").
INPUT_DEVICE = None
OUTPUT_DEVICE = None

TOO_QUIET_DBFS = -40.0   # below this, recordings get a "too quiet" warning

# ============================================================
# Week 2 — Voice activity detection (record until you stop talking)
# ============================================================
VAD_FRAME_MS = 30              # audio is checked in small chunks of this length
VAD_CALIBRATION_SECONDS = 0.5  # stay quiet this long at the start so it can measure room noise
VAD_MARGIN_DB = 10.0           # speech must be this much louder than room noise
VAD_MIN_THRESHOLD_DBFS = -50.0 # threshold never goes lower than this (very quiet room)
VAD_MAX_THRESHOLD_DBFS = -25.0 # threshold never goes higher than this (noisy room)
SILENCE_SECONDS = 1.2          # stop after this much silence once you have started talking
START_TIMEOUT_SECONDS = 8.0    # give up if you don't start talking within this time
MAX_RECORD_SECONDS = 60.0      # hard limit for one recording
PRE_ROLL_SECONDS = 0.3         # keep a little audio from just before speech started

# ============================================================
# Week 2 — Whisper speech-to-text (faster-whisper)
# ============================================================
# Model sizes: "tiny", "base", "small", "medium", "large-v3"
# Also English-only versions: "tiny.en", "base.en", "small.en", "medium.en"
# Bigger = more accurate but slower and more memory.
WHISPER_MODEL = "base.en"
WHISPER_DEVICE = "cpu"          # "cpu", "cuda" (NVIDIA GPU) or "auto"
WHISPER_COMPUTE_TYPE = "int8"   # "int8" is fast on CPU. For GPU use "float16".
WHISPER_LANGUAGE = "en"         # None = detect automatically (needs a non-".en" model)
WHISPER_BEAM_SIZE = 5           # higher = a bit more accurate, a bit slower. 1 = fastest.
WHISPER_VAD_FILTER = True       # let faster-whisper skip silent parts (reduces made-up text)
# Words Whisper often gets wrong can be given as a hint, e.g. "Ollama, Piper, Python".
WHISPER_INITIAL_PROMPT = None

# Segments that look like silence are dropped (Whisper sometimes "hears" words in silence).
NO_SPEECH_PROB_THRESHOLD = 0.6
LOG_PROB_THRESHOLD = -1.0

# ============================================================
# Week 2 — Note taker
# ============================================================
KEEP_NOTE_AUDIO = True   # also save each note's audio as a WAV in temp/

# ============================================================
# Week 3 — Local LLM (Ollama)
# ============================================================
OLLAMA_URL = "http://localhost:11434"
# Small models are best for a voice agent (fast replies). Try:
#   "llama3.2:3b" (good default), "llama3.2:1b" (weak PC), "qwen2.5:3b", "gemma3:4b"
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_TEMPERATURE = 0.7   # 0 = same answer every time, higher = more creative/random
OLLAMA_NUM_CTX = 4096      # context window: how many tokens the model can "see" at once
OLLAMA_KEEP_ALIVE = "30m"  # keep the model loaded in memory this long after the last use
OLLAMA_TIMEOUT = 120       # seconds to wait for an answer

# Conversation memory (what the model remembers from earlier in the chat)
MEMORY_MAX_TURNS = 10      # 1 turn = one question + one answer
MEMORY_MAX_CHARS = 12000   # rough size limit (~3000 tokens) so we stay inside OLLAMA_NUM_CTX
CONVERSATIONS_DIR = BASE_DIR / "conversations"

# ============================================================
# Week 3 — Text-to-speech (Piper)
# ============================================================
VOICES_DIR = BASE_DIR / "voices"
# Download with: python -m piper.download_voices en_US-lessac-medium --download-dir voices
PIPER_VOICE = "en_US-lessac-medium"
PIPER_LENGTH_SCALE = 1.0   # speaking speed: < 1.0 = faster, > 1.0 = slower
PIPER_VOLUME = 1.0
PIPER_USE_CUDA = False     # True needs onnxruntime-gpu and an NVIDIA GPU

SPEAK_ANSWERS = True       # turn speech on/off at startup
SENTENCE_MAX_CHARS = 200   # split very long sentences so speech can start sooner

# ============================================================
# Week 4 — The complete voice agent
# ============================================================
# How the agent decides when to listen:
#   "conversation" - always listening: answer, then listen again (hands-free)
#   "push_to_talk" - press Enter each time before you speak
#   "wake"         - only answers when you start with a wake phrase, like "Hey Jarvis"
AGENT_MODE = "conversation"

WAKE_PHRASES = ["hey jarvis"]
WAKE_MATCH_THRESHOLD = 0.75     # 0-1. How close the heard words must be ("hey travis" still works)
WAKE_FOLLOW_UP_SECONDS = 10.0   # after an answer, you can reply without the wake phrase for this long

GREETING = "Hi! I'm ready. How can I help?"
LISTEN_BEEP = True              # short beep when the agent starts listening
POST_SPEECH_DELAY = 0.3         # wait after speaking, so the mic doesn't hear the agent's own voice

# Memory that survives restarts
REMEMBER_BETWEEN_SESSIONS = True
MEMORY_FILE = CONVERSATIONS_DIR / "memory.json"

# Error handling
LLM_RETRIES = 1                 # retry a failed LLM request this many times
MAX_CONSECUTIVE_ERRORS = 5      # stop the agent after this many failed turns in a row

# Logging
LOGS_DIR = BASE_DIR / "logs"
LOG_LEVEL = "INFO"              # "DEBUG" shows more detail in logs/agent.log
TURN_LOG_FILE = LOGS_DIR / "turns.jsonl"   # one line of timings per turn
