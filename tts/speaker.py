"""Speak sentences in the background, in order, without blocking the main program.

It uses two worker threads connected by queues:

    say("Hi.") --> [text queue] --> synth thread --> [audio queue] --> play thread --> speakers
                                     (Piper)                            (sounddevice)

While sentence 1 is PLAYING, sentence 2 is already being MADE. So there is
almost no gap between sentences, and the main program can keep reading the
LLM's answer at the same time.
"""

import queue
import threading
import time
from typing import Callable

import numpy as np

_STOP = object()  # special item that tells a thread to exit


def _default_play(audio: np.ndarray, sample_rate: int) -> None:
    from audio.player import play
    play(audio, sample_rate)


def _default_stop() -> None:
    from audio.devices import require_sounddevice
    require_sounddevice().stop()


class Speaker:
    def __init__(self, tts, play_fn: Callable = _default_play, stop_fn: Callable = _default_stop):
        self.tts = tts
        self._play = play_fn
        self._stop_audio = stop_fn
        self._text_q: queue.Queue = queue.Queue()
        self._audio_q: queue.Queue = queue.Queue()
        # Every stop() bumps the generation. Items from an older generation are thrown away.
        self._generation = 0
        self.first_audio_at: float | None = None
        self.errors: list[str] = []
        self._threads = [threading.Thread(target=self._synth_worker, daemon=True),
                         threading.Thread(target=self._play_worker, daemon=True)]
        for t in self._threads:
            t.start()

    def say(self, text: str) -> None:
        if text.strip():
            self._text_q.put((self._generation, text))

    def reset_timer(self) -> None:
        """Call before each answer, to measure when its first audio starts."""
        self.first_audio_at = None
        self.errors.clear()

    def wait(self) -> None:
        """Block until everything queued so far has been spoken."""
        self._text_q.join()
        self._audio_q.join()

    def stop(self) -> None:
        """Stop talking right now and forget anything still queued."""
        self._generation += 1
        for q in (self._text_q, self._audio_q):
            while True:
                try:
                    q.get_nowait()
                    q.task_done()
                except queue.Empty:
                    break
        try:
            self._stop_audio()
        except Exception:
            pass

    def close(self) -> None:
        self.stop()
        self._text_q.put(_STOP)
        self._audio_q.put(_STOP)

    # ----- worker threads -----

    def _synth_worker(self) -> None:
        while True:
            item = self._text_q.get()
            try:
                if item is _STOP:
                    return
                generation, text = item
                if generation != self._generation:
                    continue
                audio, sample_rate = self.tts.synthesize(text)
                if generation == self._generation and audio.size:
                    self._audio_q.put((generation, audio, sample_rate))
            except Exception as exc:  # keep the thread alive, report the problem
                self.errors.append(f"TTS: {exc}")
            finally:
                self._text_q.task_done()

    def _play_worker(self) -> None:
        while True:
            item = self._audio_q.get()
            try:
                if item is _STOP:
                    return
                generation, audio, sample_rate = item
                if generation != self._generation:
                    continue
                if self.first_audio_at is None:
                    self.first_audio_at = time.perf_counter()
                self._play(audio, sample_rate)
            except Exception as exc:
                self.errors.append(f"Playback: {exc}")
            finally:
                self._audio_q.task_done()
