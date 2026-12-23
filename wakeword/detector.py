"""Wake phrase detection, done with Whisper's text.

A "real" wake word engine (like openWakeWord or Porcupine) is a tiny model that
listens for one word all the time using very little CPU. This is a simpler
version: we transcribe everything with Whisper and check if the text STARTS with
the wake phrase. It uses more CPU, but needs no extra library or training,
and it's easy to understand.

Whisper doesn't always spell the wake phrase the same way ("Hey, Jarvis!",
"hey travis", "Hey Jarvis."), so we compare with fuzzy matching.
"""

from dataclasses import dataclass
from difflib import SequenceMatcher

from stt.metrics import normalize_text


@dataclass
class WakeMatch:
    matched: bool
    remainder: str = ""   # what was said after the wake phrase
    score: float = 0.0    # 0-1 similarity of the best match
    phrase: str = ""


class WakePhraseDetector:
    def __init__(self, phrases: list[str], threshold: float = 0.75, max_words_before: int = 2):
        self.phrases = [normalize_text(p) for p in phrases if normalize_text(p)]
        if not self.phrases:
            raise ValueError("At least one wake phrase is needed")
        self.threshold = threshold
        # Allow a couple of words before the phrase, e.g. "Okay, hey Jarvis..."
        self.max_words_before = max_words_before

    def match(self, text: str) -> WakeMatch:
        original = text.split()
        # Keep the index of each original word that still has letters after normalizing.
        words = [(i, normalize_text(w)) for i, w in enumerate(original)]
        words = [(i, w) for i, w in words if w]

        best = WakeMatch(False)
        for phrase in self.phrases:
            size = len(phrase.split())
            for start in range(0, min(self.max_words_before, len(words) - size) + 1):
                window = words[start:start + size]
                if len(window) < size:
                    break
                candidate = " ".join(w for _, w in window)
                score = SequenceMatcher(None, candidate, phrase).ratio()
                if score > best.score:
                    end = window[-1][0] + 1
                    remainder = " ".join(original[end:]).lstrip(" ,.!?;:-")
                    best = WakeMatch(score >= self.threshold, remainder, score, phrase)
        if not best.matched:
            best.remainder = ""
        return best
