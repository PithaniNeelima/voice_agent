"""Talk to Ollama over its local HTTP API.

Ollama runs as a small server on your computer (http://localhost:11434).
We send it JSON, it sends back the answer. With "stream": true it sends the
answer in small pieces as soon as they are ready, one JSON object per line:

    {"message": {"role": "assistant", "content": "The"}, "done": false}
    {"message": {"role": "assistant", "content": " sky"}, "done": false}
    ...
    {"done": true, "eval_count": 42, "eval_duration": 812000000, ...}

Streaming matters for a voice agent: we can start speaking the first
sentence while the model is still writing the rest.
"""

import json
import time
from dataclasses import dataclass
from typing import Callable

import requests

import config
from llm.exceptions import LLMError

NS = 1e9  # Ollama reports durations in nanoseconds


@dataclass
class ChatStats:
    model: str = ""
    prompt_tokens: int = 0         # tokens the model had to read (whole conversation)
    answer_tokens: int = 0         # tokens the model wrote
    load_seconds: float = 0.0      # time to load the model into memory (0 if already loaded)
    prompt_seconds: float = 0.0    # time to read the prompt
    answer_seconds: float = 0.0    # time to write the answer
    total_seconds: float = 0.0     # measured by us, from sending the request to the last piece
    first_token_seconds: float | None = None  # measured by us: how long until the first piece

    @property
    def tokens_per_second(self) -> float:
        return self.answer_tokens / self.answer_seconds if self.answer_seconds else 0.0


@dataclass
class ChatResult:
    text: str
    stats: ChatStats


class OllamaClient:
    def __init__(self, base_url: str = config.OLLAMA_URL, model: str = config.OLLAMA_MODEL,
                 temperature: float = config.OLLAMA_TEMPERATURE, num_ctx: int = config.OLLAMA_NUM_CTX,
                 keep_alive: str = config.OLLAMA_KEEP_ALIVE, timeout: float = config.OLLAMA_TIMEOUT,
                 session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.timeout = timeout
        self.session = session or requests.Session()

    # ----- checks -----

    def list_models(self) -> list[str]:
        """Names of the models you have downloaded with `ollama pull`."""
        data = self._get_json("/api/tags")
        return [m["name"] for m in data.get("models", [])]

    def check(self) -> None:
        """Make sure Ollama is running and our model is downloaded."""
        models = self.list_models()
        # "llama3.2" and "llama3.2:latest" mean the same model.
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in models and self.model not in models:
            have = ", ".join(models) or "none"
            raise LLMError(f"Model '{self.model}' is not downloaded (you have: {have}).\n"
                           f"  Download it with: ollama pull {self.model}")

    def preload(self) -> float:
        """Load the model into memory now, so the first real answer is fast.

        Sending an empty message list makes Ollama load the model without generating.
        Returns how many seconds it took.
        """
        start = time.perf_counter()
        self._post("/api/chat", {"model": self.model, "messages": [],
                                 "keep_alive": self.keep_alive}, stream=False).close()
        return time.perf_counter() - start

    # ----- chat -----

    def chat(self, messages: list[dict],
             on_token: Callable[[str], None] | None = None) -> ChatResult:
        """Send the conversation and stream back the answer.

        on_token(piece) is called for every small piece of text as it arrives.
        Returns the full answer and timing stats.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
        }
        start = time.perf_counter()
        first_token = None
        parts: list[str] = []
        final: dict = {}

        response = self._post("/api/chat", payload, stream=True)
        with response:  # closes the connection even on Ctrl+C, so Ollama stops generating
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise LLMError(f"Ollama sent something that isn't JSON: {line[:80]!r}") from exc
                if "error" in data:
                    raise LLMError(f"Ollama error: {data['error']}")

                piece = data.get("message", {}).get("content", "")
                if piece:
                    if first_token is None:
                        first_token = time.perf_counter() - start
                    parts.append(piece)
                    if on_token:
                        on_token(piece)
                if data.get("done"):
                    final = data
                    break

        stats = ChatStats(
            model=final.get("model", self.model),
            prompt_tokens=final.get("prompt_eval_count", 0),
            answer_tokens=final.get("eval_count", 0),
            load_seconds=final.get("load_duration", 0) / NS,
            prompt_seconds=final.get("prompt_eval_duration", 0) / NS,
            answer_seconds=final.get("eval_duration", 0) / NS,
            total_seconds=time.perf_counter() - start,
            first_token_seconds=first_token,
        )
        return ChatResult("".join(parts), stats)

    # ----- HTTP helpers -----

    def _get_json(self, path: str) -> dict:
        try:
            response = self.session.get(self.base_url + path, timeout=10)
        except requests.ConnectionError as exc:
            raise self._not_running() from exc
        except requests.Timeout as exc:
            raise LLMError("Ollama did not answer in time.") from exc
        self._raise_for_error(response)
        return response.json()

    def _post(self, path: str, payload: dict, stream: bool) -> requests.Response:
        try:
            # (connect timeout, read timeout). Read timeout = max wait between pieces.
            response = self.session.post(self.base_url + path, json=payload,
                                         stream=stream, timeout=(5, self.timeout))
        except requests.ConnectionError as exc:
            raise self._not_running() from exc
        except requests.Timeout as exc:
            raise LLMError(f"Ollama did not answer within {self.timeout}s.") from exc
        self._raise_for_error(response)
        return response

    def _raise_for_error(self, response: requests.Response) -> None:
        if response.status_code == 200:
            return
        try:
            message = response.json().get("error", response.text)
        except ValueError:
            message = response.text
        response.close()
        if response.status_code == 404 and "not found" in message.lower():
            raise LLMError(f"Model '{self.model}' not found. Download it with: ollama pull {self.model}")
        raise LLMError(f"Ollama returned HTTP {response.status_code}: {message}")

    def _not_running(self) -> LLMError:
        return LLMError(f"Can't reach Ollama at {self.base_url}. Is it running?\n"
                        "  Start the Ollama app, or run: ollama serve")
