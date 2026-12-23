"""Measure and record how long each step of a turn takes.

The number that matters most is how long you wait after you stop talking
until you hear the reply. For one turn that is roughly:

    silence wait  (the VAD waits SILENCE_SECONDS to be sure you finished)
  + STT           (Whisper)
  + LLM first sentence
  + TTS first sentence (Piper)

We log each part for every turn, so we can see which step is the slowest.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

# The stages we summarize (all in seconds).
STAGES = {
    "stt_seconds": "Speech-to-text",
    "llm_first_token": "LLM first word",
    "first_audio": "First audio (after you stopped)",
    "llm_total": "LLM full answer",
    "turn_seconds": "Whole turn",
}


@dataclass
class TurnMetrics:
    turn: int
    time: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    user_text: str = ""
    reply_text: str = ""
    audio_seconds: float | None = None     # how long you spoke
    stt_seconds: float | None = None
    llm_first_token: float | None = None   # from sending the request
    llm_total: float | None = None
    answer_tokens: int | None = None
    tokens_per_second: float | None = None
    first_audio: float | None = None       # from end of recording to first sound
    turn_seconds: float | None = None      # from end of recording to end of reply
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def percentile(values: list[float], p: float) -> float:
    """p=50 gives the median. Uses linear interpolation between the closest values."""
    if not values:
        return math.nan
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    low, high = math.floor(k), math.ceil(k)
    return values[low] + (values[high] - values[low]) * (k - low)


def summarize(turns: list[dict]) -> dict[str, dict]:
    """For each stage: how many turns had it, and the average, median and 95th percentile."""
    summary = {}
    for key in STAGES:
        values = [t[key] for t in turns if isinstance(t.get(key), (int, float))]
        if values:
            summary[key] = {
                "count": len(values),
                "avg": sum(values) / len(values),
                "p50": percentile(values, 50),
                "p95": percentile(values, 95),
            }
    return summary


def format_summary(summary: dict[str, dict]) -> str:
    if not summary:
        return "No timing data yet."
    lines = [f"{'Stage':<34}{'Turns':>6}{'Avg':>8}{'Median':>8}{'P95':>8}"]
    for key, s in summary.items():
        lines.append(f"{STAGES[key]:<34}{s['count']:>6}{s['avg']:>7.2f}s{s['p50']:>7.2f}s{s['p95']:>7.2f}s")
    return "\n".join(lines)


class TurnLog:
    """Saves one JSON object per line (JSON Lines). Easy to append to and easy to read."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, metrics: TurnMetrics) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics.to_dict(), ensure_ascii=False) + "\n")

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        turns = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                turns.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # skip a broken line instead of failing
        return turns
