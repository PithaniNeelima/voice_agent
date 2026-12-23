"""Listeners: the agent's "ears".

Both listeners have the same method, listen(), which returns what the user said.
The agent doesn't care where the text came from, so we can swap:
  MicListener  - real voice: record until silence, then Whisper
  TextListener - type instead of talking (for testing without a mic)
"""

import time
from dataclasses import dataclass

import config
from agent.logging_setup import get_logger
from audio.exceptions import AudioError
from audio.player import make_tone, play
from audio.recorder import record_until_silence

log = get_logger("listener")


@dataclass
class Heard:
    text: str
    heard_at: float                 # time.perf_counter() when the user finished
    audio_seconds: float | None = None
    stt_seconds: float | None = None


class MicListener:
    echo_user = True  # print what was heard, since the user can't see it otherwise

    def __init__(self, stt, push_to_talk: bool = False, beep: bool = config.LISTEN_BEEP):
        self.stt = stt
        self.push_to_talk = push_to_talk
        self.beep = beep

    def listen(self) -> Heard | None:
        """Returns None if nothing useful was heard (silence, noise, or empty text)."""
        if self.push_to_talk:
            input("\n[Press Enter, then speak] ")
        if self.beep:
            try:
                play(make_tone(880, 0.12), config.SAMPLE_RATE)
            except AudioError:
                pass  # a missing beep is not worth stopping for

        audio, reason = record_until_silence(on_event=self._on_event)
        heard_at = time.perf_counter()
        if audio is None:
            log.debug("No speech heard (%s)", reason)
            return None

        result = self.stt.transcribe(audio, config.SAMPLE_RATE)
        log.info("STT %.2fs for %.1fs of audio: %r", result.processing_seconds,
                 result.audio_seconds, result.text)
        if not result.text.strip():
            return None
        return Heard(result.text.strip(), heard_at, result.audio_seconds, result.processing_seconds)

    @staticmethod
    def _on_event(name: str) -> None:
        if name == "calibrated":
            print("\n🎤 Listening...")
        elif name == "speech_start":
            print("   (hearing you)")


class TextListener:
    echo_user = False  # the user already sees what they typed

    def listen(self) -> Heard | None:
        text = input("\nYou (type): ").strip()
        return Heard(text, time.perf_counter()) if text else None
