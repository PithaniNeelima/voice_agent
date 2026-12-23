"""Conversation memory.

An LLM does not remember anything between requests. Every time we ask a
question, we send the WHOLE conversation again: system prompt + earlier
questions and answers + the new question. This class keeps that list and
trims old messages so it never gets too big for the model's context window.
"""

import json
from pathlib import Path


class ConversationMemory:
    def __init__(self, system_prompt: str, max_turns: int = 10, max_chars: int = 12000):
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.max_chars = max_chars
        self.history: list[dict] = []   # [{"role": "user"/"assistant", "content": "..."}]

    @property
    def turns(self) -> int:
        return sum(1 for m in self.history if m["role"] == "user")

    def add_user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})
        self._trim()

    def add_assistant(self, text: str) -> None:
        self.history.append({"role": "assistant", "content": text})
        self._trim()

    def discard_last_user(self) -> None:
        """Remove the last question (used when the answer failed or was cancelled)."""
        if self.history and self.history[-1]["role"] == "user":
            self.history.pop()

    def clear(self) -> None:
        self.history.clear()

    def messages(self) -> list[dict]:
        """Everything to send to the model, system prompt first."""
        return [{"role": "system", "content": self.system_prompt}, *self.history]

    def total_chars(self) -> int:
        return len(self.system_prompt) + sum(len(m["content"]) for m in self.history)

    def _trim(self) -> None:
        """Drop the oldest turns until we are under both limits.

        A turn (question + answer) is always removed as a whole, so the model
        never sees an answer without its question. The newest turn is always
        kept, even if it's bigger than the limit on its own.
        """
        while self.turns > 1 and (
            self.turns > self.max_turns or self.total_chars() > self.max_chars
        ):
            self.history.pop(0)  # the oldest question...
            while self.history and self.history[0]["role"] != "user":
                self.history.pop(0)  # ...and its answer

    # ----- saving and loading -----

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"system_prompt": self.system_prompt, "history": self.history}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.history = [m for m in data.get("history", [])
                        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
        self._trim()
