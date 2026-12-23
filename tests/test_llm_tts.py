"""Week 3 tests. No Ollama, no Piper voice and no speakers needed.

The Ollama tests start a tiny FAKE Ollama server on this computer, so our real
HTTP code is tested end to end (connect, stream, parse, errors).
"""

import json
import socket
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from llm.exceptions import LLMError
from llm.memory import ConversationMemory
from llm.ollama_client import OllamaClient
from llm.prompts import build_system_prompt
from tts.exceptions import TTSError
from tts.piper_tts import PiperTTS
from tts.speaker import Speaker
from tts.text_cleaner import SentenceBuffer, clean_for_speech


# ================= text cleaning & sentence splitting =================

def stream(buffer, text, size=3):
    """Feed text in small pieces, like an LLM does."""
    out = []
    for i in range(0, len(text), size):
        out += buffer.add(text[i:i + size])
    return out + buffer.flush()


def test_clean_markdown():
    text = "## Tips\n- **Drink** water\n- Use `print()` and see [docs](https://x.com) 😀"
    assert clean_for_speech(text) == "Tips Drink water Use print() and see docs"


def test_clean_keeps_snake_case_and_urls_become_words():
    assert clean_for_speech("Set my_var_name now") == "Set my_var_name now"
    assert clean_for_speech("Go to https://example.com today") == "Go to a link today"


def test_sentences_from_stream():
    sentences = stream(SentenceBuffer(), "Hello there! The sky is blue. Is it? Yes")
    assert sentences == ["Hello there!", "The sky is blue.", "Is it?", "Yes"]


def test_first_sentence_ready_before_answer_ends():
    buf = SentenceBuffer()
    assert buf.add("The sky is blue") == []
    assert buf.add(". Because") == ["The sky is blue."]


def test_abbreviations_numbers_and_initials():
    text = "Dr. Smith paid 3.50 dollars, e.g. for tea. J. K. Rowling wrote it."
    assert stream(SentenceBuffer(), text) == [
        "Dr. Smith paid 3.50 dollars, e.g. for tea.", "J. K. Rowling wrote it."]


def test_list_items_become_separate_sentences():
    assert stream(SentenceBuffer(), "Options:\n1. Tea\n2. Coffee") == ["Options:", "Tea", "Coffee"]


def test_long_sentence_is_split():
    long = "word, " * 60  # 360 chars, no full stop
    sentences = stream(SentenceBuffer(max_chars=100), long)
    assert len(sentences) >= 3 and all(len(s) <= 100 for s in sentences)


def test_code_blocks_are_skipped_even_when_split():
    text = "Here is code.\n```python\nprint('hi')\n```\nThat's it."
    assert stream(SentenceBuffer(), text, size=2) == ["Here is code.", "That's it."]


# ================= prompts & memory =================

def test_system_prompt_has_date():
    assert "Tuesday, 29 September 2026" in build_system_prompt(today=date(2026, 9, 29))


def test_memory_messages_order():
    m = ConversationMemory("sys")
    m.add_user("hi")
    m.add_assistant("hello")
    assert m.messages() == [{"role": "system", "content": "sys"},
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "hello"}]


def test_memory_trims_old_turns():
    m = ConversationMemory("sys", max_turns=2)
    for i in range(5):
        m.add_user(f"q{i}")
        m.add_assistant(f"a{i}")
    assert m.turns == 2
    assert m.history[0] == {"role": "user", "content": "q3"}


def test_memory_trims_by_size_but_keeps_newest():
    m = ConversationMemory("sys", max_turns=100, max_chars=50)
    m.add_user("x" * 30)
    m.add_assistant("y" * 30)
    m.add_user("newest question")
    assert m.history[0]["content"] == "newest question"


def test_memory_discard_and_save_load(tmp_path):
    m = ConversationMemory("sys")
    m.add_user("q1")
    m.add_assistant("a1")
    m.add_user("failed question")
    m.discard_last_user()
    path = m.save(tmp_path / "chat.json")
    m2 = ConversationMemory("sys")
    m2.load(path)
    assert m2.history == [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]


# ================= Ollama client with a fake server =================

class FakeOllama(BaseHTTPRequestHandler):
    models = ["llama3.2:3b"]
    last_payload = None

    def log_message(self, *args):  # keep test output quiet
        pass

    def _json(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json(200, {"models": [{"name": n} for n in self.models]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.last_payload = payload
        if payload["model"] not in self.models:
            return self._json(404, {"error": f"model '{payload['model']}' not found"})
        if not payload["messages"]:  # preload request
            return self._json(200, {"done": True})
        question = payload["messages"][-1]["content"]

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        pieces = ["Hi", " there", "!", " Nice", " day."]
        if question == "break":
            lines = [{"message": {"content": "Hi"}, "done": False}, {"error": "out of memory"}]
        else:
            lines = [{"message": {"role": "assistant", "content": p}, "done": False} for p in pieces]
            lines.append({"model": payload["model"], "done": True, "prompt_eval_count": 20,
                          "eval_count": 5, "eval_duration": 500_000_000,
                          "load_duration": 0, "prompt_eval_duration": 100_000_000})
        for line in lines:
            self.wfile.write((json.dumps(line) + "\n").encode())
            self.wfile.flush()
            time.sleep(0.01)


@pytest.fixture
def fake_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_ollama_check_and_preload(fake_server):
    client = OllamaClient(base_url=fake_server, model="llama3.2:3b")
    client.check()
    assert client.preload() >= 0


def test_ollama_missing_model(fake_server):
    client = OllamaClient(base_url=fake_server, model="mistral")
    with pytest.raises(LLMError, match="ollama pull mistral"):
        client.check()
    with pytest.raises(LLMError, match="ollama pull mistral"):
        client.chat([{"role": "user", "content": "hi"}])


def test_ollama_streaming_chat(fake_server):
    client = OllamaClient(base_url=fake_server, model="llama3.2:3b", temperature=0.2)
    pieces = []
    result = client.chat([{"role": "user", "content": "hello"}], on_token=pieces.append)
    assert pieces == ["Hi", " there", "!", " Nice", " day."]
    assert result.text == "Hi there! Nice day."
    assert result.stats.answer_tokens == 5
    assert result.stats.tokens_per_second == pytest.approx(10.0)
    assert result.stats.first_token_seconds is not None
    assert FakeOllama.last_payload["stream"] is True
    assert FakeOllama.last_payload["options"]["temperature"] == 0.2


def test_ollama_error_in_stream(fake_server):
    client = OllamaClient(base_url=fake_server, model="llama3.2:3b")
    with pytest.raises(LLMError, match="out of memory"):
        client.chat([{"role": "user", "content": "break"}])


def test_ollama_not_running():
    with socket.socket() as s:  # find a port with nothing listening on it
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = OllamaClient(base_url=f"http://127.0.0.1:{port}")
    with pytest.raises(LLMError, match="Is it running"):
        client.list_models()


# ================= Piper wrapper with a fake voice =================

class FakeVoice:
    config = SimpleNamespace(sample_rate=22050)

    def synthesize(self, text, syn_config=None):
        self.last_text = text
        # one chunk per sentence, 0.1 s each
        for _ in text.split(". "):
            yield SimpleNamespace(audio_int16_array=np.ones(2205, dtype=np.int16))


def test_piper_synthesize_with_fake_voice():
    fake = FakeVoice()
    tts = PiperTTS(voice_obj=fake)
    audio, rate = tts.synthesize("**Hello**. World")
    assert rate == 22050 and audio.dtype == np.int16 and len(audio) == 4410
    assert fake.last_text == "Hello. World"  # markdown was cleaned before speaking


def test_piper_empty_text():
    audio, _ = PiperTTS(voice_obj=FakeVoice()).synthesize("  **  ")
    assert audio.size == 0


def test_piper_missing_voice_gives_download_hint(tmp_path):
    tts = PiperTTS(voice="en_US-test-medium", voices_dir=tmp_path)
    with pytest.raises(TTSError, match="download_voices en_US-test-medium"):
        tts.load()


# ================= Speaker (background threads) =================

class SlowFakeTTS:
    def synthesize(self, text):
        time.sleep(0.02)
        return np.full(10, len(text), dtype=np.int16), 16000


def test_speaker_plays_in_order():
    played = []
    speaker = Speaker(SlowFakeTTS(), play_fn=lambda a, sr: played.append(int(a[0])),
                      stop_fn=lambda: None)
    for text in ["a", "bb", "ccc"]:
        speaker.say(text)
    speaker.wait()
    assert played == [1, 2, 3]
    assert speaker.first_audio_at is not None
    speaker.close()


def test_speaker_stop_drops_queued_sentences():
    played = []

    def slow_play(audio, sr):
        time.sleep(0.1)
        played.append(int(audio[0]))

    speaker = Speaker(SlowFakeTTS(), play_fn=slow_play, stop_fn=lambda: None)
    for text in ["a", "bb", "ccc", "dddd"]:
        speaker.say(text)
    time.sleep(0.05)
    speaker.stop()
    speaker.wait()
    time.sleep(0.2)
    assert len(played) <= 1  # at most the sentence that was already playing
    speaker.close()


def test_speaker_survives_tts_errors():
    class BrokenTTS:
        def synthesize(self, text):
            raise RuntimeError("boom")

    speaker = Speaker(BrokenTTS(), play_fn=lambda a, sr: None, stop_fn=lambda: None)
    speaker.say("hello")
    speaker.wait()
    assert speaker.errors and "boom" in speaker.errors[0]
    speaker.say("again")  # thread is still alive
    speaker.wait()
    assert len(speaker.errors) == 2
    speaker.close()
