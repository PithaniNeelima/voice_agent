"""The agent loop: listen -> understand -> think -> speak -> repeat.

VoiceAgent doesn't create any of its parts. They are passed in ("dependency
injection"). That keeps this file about the LOOP only, and lets the tests
pass in fake parts (fake ears, fake brain, fake mouth).
"""

import time
from pathlib import Path
from typing import Callable

import config
from agent.commands import CANCEL, CLEAR, EXIT, detect_command
from agent.latency import TurnLog, TurnMetrics, format_summary, summarize
from agent.listeners import Heard
from agent.logging_setup import get_logger
from audio.exceptions import AudioError
from llm.exceptions import LLMError
from stt.exceptions import STTError
from tts.text_cleaner import SentenceBuffer
from wakeword.detector import WakePhraseDetector

log = get_logger("agent")

SORRY_NOT_HEARD = "Sorry, I didn't catch that."
SORRY_LLM = "Sorry, I can't think right now. Please check that Ollama is running."
SORRY_TOO_MANY = "I'm having too many problems, so I'm going to stop. Please check the logs."


class VoiceAgent:
    def __init__(self, listener, llm, memory, speaker=None,
                 wake: WakePhraseDetector | None = None,
                 turn_log: TurnLog | None = None,
                 memory_path: Path | None = None,
                 greeting: str | None = config.GREETING,
                 post_speech_delay: float = config.POST_SPEECH_DELAY,
                 follow_up_seconds: float = config.WAKE_FOLLOW_UP_SECONDS,
                 llm_retries: int = config.LLM_RETRIES,
                 max_errors: int = config.MAX_CONSECUTIVE_ERRORS,
                 sleep: Callable[[float], None] = time.sleep):
        self.listener = listener
        self.llm = llm
        self.memory = memory
        self.speaker = speaker
        self.wake = wake
        self.turn_log = turn_log
        self.memory_path = memory_path
        self.greeting = greeting
        self.post_speech_delay = post_speech_delay
        self.follow_up_seconds = follow_up_seconds
        self.llm_retries = llm_retries
        self.max_errors = max_errors
        self._sleep = sleep

        self.running = False
        self._closed = False
        self.turn_count = 0
        self.errors_in_row = 0
        self.session_turns: list[dict] = []
        self._awake_until = 0.0

    # ================= main loop =================

    def run(self) -> None:
        self.running = True
        log.info("Agent started (wake=%s, voice=%s)", bool(self.wake), bool(self.speaker))
        if self.greeting:
            self.say(self.greeting)
        try:
            while self.running:
                self.step()
        except KeyboardInterrupt:
            # Ctrl+C while LISTENING quits. (Ctrl+C while SPEAKING is caught in respond().)
            print()
        finally:
            self.shutdown()

    def step(self) -> None:
        """One pass of the loop: listen once, then act on what was heard."""
        heard = self._listen()
        if heard is None:
            return

        text = heard.text
        if self.wake and time.perf_counter() > self._awake_until:
            match = self.wake.match(text)
            if not match.matched:
                log.debug("Ignored (no wake phrase, best %.2f): %r", match.score, text)
                return
            log.info("Wake phrase heard (%.2f)", match.score)
            if not match.remainder:  # just "Hey Jarvis" -> ask what they want
                self.say("Yes?")
                self._awake_until = time.perf_counter() + self.follow_up_seconds
                return
            text = match.remainder

        if self.listener.echo_user:
            print(f"You: {text}")

        command = detect_command(text)
        if command == EXIT:
            self.say("Goodbye!")
            self.running = False
        elif command == CLEAR:
            self.memory.clear()
            self._save_memory()
            self.say("Okay, I've forgotten our conversation.")
        elif command == CANCEL:
            log.info("User cancelled")
        else:
            self.respond(text, heard)
            if self.wake:
                self._awake_until = time.perf_counter() + self.follow_up_seconds

    # ================= listening =================

    def _listen(self) -> Heard | None:
        try:
            heard = self.listener.listen()
        except STTError:
            log.exception("Speech-to-text failed")
            self.say(SORRY_NOT_HEARD)
            self._record_error()
            return None
        except AudioError as exc:
            log.exception("Microphone problem")
            print(f"Microphone problem: {exc}")
            self._record_error()
            self._sleep(1.0)  # give the device a moment before trying again
            return None
        return heard

    # ================= thinking + speaking =================

    def respond(self, text: str, heard: Heard) -> None:
        self.turn_count += 1
        metrics = TurnMetrics(turn=self.turn_count, user_text=text,
                              audio_seconds=heard.audio_seconds, stt_seconds=heard.stt_seconds)
        self.memory.add_user(text)
        speaking = self.speaker is not None
        if speaking:
            self.speaker.reset_timer()

        state = {"got_tokens": False}
        buffer = SentenceBuffer(max_chars=config.SENTENCE_MAX_CHARS)

        def on_token(piece: str) -> None:
            if not state["got_tokens"]:
                state["got_tokens"] = True
                print("AI: ", end="", flush=True)
            print(piece, end="", flush=True)
            if speaking:
                for sentence in buffer.add(piece):
                    self.speaker.say(sentence)

        try:
            result = self._chat_with_retry(on_token, state)
        except KeyboardInterrupt:
            self._interrupted(metrics)
            return
        except LLMError as exc:
            if state["got_tokens"]:
                print()
            log.error("LLM failed: %s", exc)
            print(f"Error: {exc}")
            self.memory.discard_last_user()
            metrics.error = f"LLM: {exc}"
            self.say(SORRY_LLM)
            self._finish_turn(metrics, heard, ok=False)
            return

        print()
        self.memory.add_assistant(result.text)
        metrics.reply_text = result.text
        metrics.llm_first_token = result.stats.first_token_seconds
        metrics.llm_total = result.stats.total_seconds
        metrics.answer_tokens = result.stats.answer_tokens
        metrics.tokens_per_second = round(result.stats.tokens_per_second, 2)

        if speaking:
            for sentence in buffer.flush():
                self.speaker.say(sentence)
            try:
                self.speaker.wait()
            except KeyboardInterrupt:
                self.speaker.stop()
                print("(stopped speaking)")
            if self.speaker.first_audio_at:
                metrics.first_audio = self.speaker.first_audio_at - heard.heard_at
            for err in self.speaker.errors:
                log.warning("Speaker: %s", err)

        self._finish_turn(metrics, heard, ok=True)
        self._save_memory()
        self._after_speaking()

    def _chat_with_retry(self, on_token, state):
        """Try the LLM, and retry if it failed BEFORE saying anything.

        If some words were already printed/spoken, retrying would repeat them,
        so in that case we give up straight away.
        """
        attempts = 1 + self.llm_retries
        for attempt in range(1, attempts + 1):
            try:
                return self.llm.chat(self.memory.messages(), on_token=on_token)
            except LLMError as exc:
                if state["got_tokens"] or attempt == attempts:
                    raise
                log.warning("LLM attempt %d failed (%s), retrying", attempt, exc)
                self._sleep(1.0)

    def _interrupted(self, metrics: TurnMetrics) -> None:
        if self.speaker:
            self.speaker.stop()
        self.memory.discard_last_user()
        print("\n(interrupted)")
        log.info("Turn %d interrupted by user", metrics.turn)
        metrics.error = "interrupted"
        self._log_turn(metrics)

    def _finish_turn(self, metrics: TurnMetrics, heard: Heard, ok: bool) -> None:
        metrics.turn_seconds = round(time.perf_counter() - heard.heard_at, 3)
        if ok:
            self.errors_in_row = 0
            parts = []
            if metrics.stt_seconds is not None:
                parts.append(f"STT {metrics.stt_seconds:.2f}s")
            if metrics.llm_first_token is not None:
                parts.append(f"LLM first word {metrics.llm_first_token:.2f}s")
            if metrics.first_audio is not None:
                parts.append(f"first audio {metrics.first_audio:.2f}s")
            print(f"  [{' | '.join(parts)}]")
        else:
            self._record_error()
        self._log_turn(metrics)

    def _log_turn(self, metrics: TurnMetrics) -> None:
        data = metrics.to_dict()
        self.session_turns.append(data)
        log.info("Turn %d: %s", metrics.turn,
                 {k: v for k, v in data.items() if k not in ("user_text", "reply_text")})
        if self.turn_log:
            try:
                self.turn_log.append(metrics)
            except OSError:
                log.exception("Could not write turn log")

    # ================= helpers =================

    def say(self, text: str) -> None:
        """Speak a fixed sentence (greeting, errors). Always printed too."""
        print(f"AI: {text}")
        if self.speaker is None:
            return
        try:
            self.speaker.reset_timer()
            self.speaker.say(text)
            self.speaker.wait()
        except KeyboardInterrupt:
            self.speaker.stop()
        self._after_speaking()

    def _after_speaking(self) -> None:
        # Let the room go quiet, so the mic doesn't record the end of our own voice.
        if self.speaker is not None and self.post_speech_delay:
            self._sleep(self.post_speech_delay)

    def _record_error(self) -> None:
        self.errors_in_row += 1
        if self.errors_in_row >= self.max_errors:
            log.error("Stopping after %d errors in a row", self.errors_in_row)
            self.say(SORRY_TOO_MANY)
            self.running = False

    def _save_memory(self) -> None:
        if self.memory_path is None:
            return
        try:
            self.memory.save(self.memory_path)
        except OSError:
            log.exception("Could not save memory")

    def shutdown(self) -> None:
        """Save, close and print the timings. Safe to call more than once."""
        self.running = False
        if self._closed:
            return
        self._closed = True
        self._save_memory()
        if self.speaker:
            self.speaker.close()
        summary = summarize(self.session_turns)
        if summary:
            print("\n=== Session timings ===")
            print(format_summary(summary))
        log.info("Agent stopped after %d turns", self.turn_count)
