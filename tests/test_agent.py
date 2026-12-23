"""Week 4 tests: the full agent loop with fake parts. No mic, Ollama or voice needed."""

import json
import math
import time

import pytest

from agent.commands import CANCEL, CLEAR, EXIT, detect_command
from agent.latency import TurnLog, TurnMetrics, percentile, summarize
from agent.listeners import Heard
from agent.logging_setup import setup_logging
from agent.voice_agent import SORRY_LLM, SORRY_NOT_HEARD, SORRY_TOO_MANY, VoiceAgent
from audio.exceptions import DeviceError
from llm.exceptions import LLMError
from llm.memory import ConversationMemory
from llm.ollama_client import ChatResult, ChatStats
from stt.exceptions import STTError
from wakeword.detector import WakePhraseDetector


# ================= fakes =================

class FakeListener:
    """Returns scripted results one by one. A string = heard text, None = silence,
    an Exception = raise it. When the script ends, it acts like Ctrl+C to stop the loop."""
    echo_user = True

    def __init__(self, script):
        self.script = list(script)

    def listen(self):
        if not self.script:
            raise KeyboardInterrupt
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if item is None:
            return None
        return Heard(item, time.perf_counter(), audio_seconds=1.0, stt_seconds=0.2)


class FakeLLM:
    def __init__(self, replies=None, fail_times=0, fail_after_tokens=False):
        self.replies = list(replies or [])
        self.fail_times = fail_times
        self.fail_after_tokens = fail_after_tokens
        self.calls = []

    def chat(self, messages, on_token=None):
        self.calls.append([dict(m) for m in messages])
        if self.fail_times > 0:
            self.fail_times -= 1
            if self.fail_after_tokens and on_token:
                on_token("Partial")
            raise LLMError("Ollama is down")
        text = self.replies.pop(0) if self.replies else "Okay."
        words = text.split(" ")
        for i, word in enumerate(words):
            if on_token:
                on_token(word if i == 0 else " " + word)
        return ChatResult(text, ChatStats(answer_tokens=len(words), answer_seconds=0.1,
                                          first_token_seconds=0.05, total_seconds=0.1))


class FakeSpeaker:
    def __init__(self):
        self.said, self.stopped, self.closed = [], 0, False
        self.first_audio_at, self.errors = None, []

    def say(self, text):
        self.said.append(text)

    def wait(self):
        if self.said and self.first_audio_at is None:
            self.first_audio_at = time.perf_counter()

    def reset_timer(self):
        self.first_audio_at = None

    def stop(self):
        self.stopped += 1

    def close(self):
        self.closed = True


def make_agent(script, llm=None, speaker="default", **kwargs):
    speaker = FakeSpeaker() if speaker == "default" else speaker
    agent = VoiceAgent(FakeListener(script), llm or FakeLLM(), ConversationMemory("sys"),
                       speaker=speaker, greeting=None, post_speech_delay=0,
                       sleep=lambda s: None, **kwargs)
    return agent


# ================= the agent loop =================

def test_normal_conversation_uses_memory(capsys):
    llm = FakeLLM(["Paris is the capital.", "About two million people live there."])
    agent = make_agent(["What's the capital of France?", "How big is it?"], llm=llm)
    agent.run()

    # The second request must include the first question AND answer.
    second = llm.calls[1]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[2]["content"] == "Paris is the capital."
    assert agent.speaker.said == ["Paris is the capital.", "About two million people live there."]
    assert agent.memory.turns == 2
    out = capsys.readouterr().out
    assert "You: How big is it?" in out and "AI: Paris is the capital." in out


def test_turn_metrics_are_recorded(tmp_path):
    log = TurnLog(tmp_path / "turns.jsonl")
    agent = make_agent(["hello"], turn_log=log)
    agent.run()
    rows = log.read()
    assert len(rows) == 1
    row = rows[0]
    assert row["user_text"] == "hello" and row["reply_text"] == "Okay."
    assert row["stt_seconds"] == 0.2 and row["llm_first_token"] == 0.05
    assert row["first_audio"] is not None and row["turn_seconds"] >= 0
    assert row["error"] is None


def test_silence_is_ignored():
    llm = FakeLLM()
    agent = make_agent([None, None, "hi"], llm=llm)
    agent.run()
    assert len(llm.calls) == 1


def test_exit_command_stops_and_says_goodbye():
    llm = FakeLLM()
    agent = make_agent(["Goodbye!", "this should never be heard"], llm=llm)
    agent.run()
    assert agent.speaker.said[-1] == "Goodbye!"
    assert llm.calls == [] and agent.listener.script == ["this should never be heard"]


def test_clear_command_forgets(tmp_path):
    agent = make_agent(["Remember the word banana.", "Forget everything."],
                       memory_path=tmp_path / "memory.json")
    agent.run()
    assert agent.memory.turns == 0
    saved = json.loads((tmp_path / "memory.json").read_text())
    assert saved["history"] == []


def test_llm_retry_then_success():
    llm = FakeLLM(["Fine."], fail_times=1)
    agent = make_agent(["hello"], llm=llm)
    agent.run()
    assert len(llm.calls) == 2
    assert agent.speaker.said == ["Fine."]
    assert agent.errors_in_row == 0


def test_llm_no_retry_after_words_were_spoken():
    llm = FakeLLM(fail_times=1, fail_after_tokens=True)
    agent = make_agent(["hello"], llm=llm)
    agent.run()
    assert len(llm.calls) == 1              # no retry: "Partial" was already said
    assert agent.speaker.said[-1] == SORRY_LLM
    assert agent.memory.turns == 0          # failed question removed from memory


def test_too_many_errors_stops_the_agent():
    llm = FakeLLM(fail_times=100)
    agent = make_agent(["a", "b", "c", "d"], llm=llm, llm_retries=0, max_errors=2)
    agent.run()
    assert agent.speaker.said[-1] == SORRY_TOO_MANY
    assert agent.listener.script == ["c", "d"]  # stopped after 2 failed turns


def test_stt_and_mic_errors_are_survived():
    llm = FakeLLM()
    agent = make_agent([STTError("model broke"), DeviceError("mic unplugged"), "hi"], llm=llm)
    agent.run()
    assert SORRY_NOT_HEARD in agent.speaker.said
    assert len(llm.calls) == 1              # it kept going and answered "hi"
    assert agent.errors_in_row == 0         # success resets the error count


def test_works_without_a_voice():
    agent = make_agent(["hello"], speaker=None)
    agent.run()
    assert agent.memory.turns == 1


def test_memory_is_saved_and_speaker_closed(tmp_path):
    path = tmp_path / "memory.json"
    agent = make_agent(["hello"], memory_path=path)
    agent.run()
    assert agent.speaker.closed
    data = json.loads(path.read_text())
    assert [m["content"] for m in data["history"]] == ["hello", "Okay."]


def test_interrupt_while_thinking():
    class InterruptingLLM(FakeLLM):
        def chat(self, messages, on_token=None):
            raise KeyboardInterrupt

    agent = make_agent(["long question", "next"], llm=InterruptingLLM())
    agent.run()
    assert agent.speaker.stopped >= 1
    assert agent.memory.turns == 0
    assert agent.listener.script == []      # it kept listening after the interrupt
    assert agent.session_turns[0]["error"] == "interrupted"


# ================= wake phrase =================

def test_wake_mode_ignores_speech_without_wake_phrase():
    llm = FakeLLM()
    agent = make_agent(["what time is it", "Hey Jarvis, what time is it?"], llm=llm,
                       wake=WakePhraseDetector(["hey jarvis"]), follow_up_seconds=0)
    agent.run()
    assert len(llm.calls) == 1
    assert llm.calls[0][-1]["content"] == "what time is it?"


def test_wake_phrase_alone_then_follow_up():
    llm = FakeLLM()
    agent = make_agent(["Hey Jarvis.", "tell me a joke"], llm=llm,
                       wake=WakePhraseDetector(["hey jarvis"]), follow_up_seconds=30)
    agent.run()
    assert agent.speaker.said[0] == "Yes?"
    assert llm.calls[0][-1]["content"] == "tell me a joke"


def test_wake_detector_fuzzy_matching():
    detector = WakePhraseDetector(["hey jarvis"])
    m = detector.match("Hey, Travis! Turn on the lights.")
    assert m.matched and m.remainder == "Turn on the lights."
    assert detector.match("Okay hey Jarvis stop").remainder == "stop"
    assert not detector.match("Hey there, how are you?").matched
    assert not detector.match("I think Jarvis is a cool name").matched


# ================= commands =================

@pytest.mark.parametrize("text,expected", [
    ("Goodbye.", EXIT), ("Okay, bye bye!", EXIT), ("Forget everything please", CLEAR),
    ("Never mind.", CANCEL), ("How do I exit vim?", None), ("stop the timer", None),
])
def test_detect_command(text, expected):
    assert detect_command(text) == expected


# ================= latency =================

def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2], 50) == 1.5
    assert math.isnan(percentile([], 50))


def test_summarize_skips_missing_values():
    turns = [{"stt_seconds": 0.2, "first_audio": 1.0}, {"stt_seconds": 0.4, "first_audio": None}]
    s = summarize(turns)
    assert s["stt_seconds"]["count"] == 2 and s["stt_seconds"]["avg"] == pytest.approx(0.3)
    assert s["first_audio"]["count"] == 1


def test_turn_log_skips_broken_lines(tmp_path):
    log = TurnLog(tmp_path / "t.jsonl")
    log.append(TurnMetrics(turn=1, user_text="hi"))
    with log.path.open("a") as f:
        f.write("{broken json\n")
    log.append(TurnMetrics(turn=2))
    assert [t["turn"] for t in log.read()] == [1, 2]


def test_logging_writes_file(tmp_path):
    logger = setup_logging(tmp_path, "INFO")
    logger.getChild("test").info("hello log")
    for h in logger.handlers:
        h.flush()
    assert "hello log" in (tmp_path / "agent.log").read_text()


def test_shutdown_twice_is_safe(capsys):
    agent = make_agent(["hello"])
    agent.run()          # run() calls shutdown() at the end
    agent.shutdown()     # a second call must do nothing
    assert capsys.readouterr().out.count("Session timings") == 1


def test_mic_listener_with_fake_recording_and_stt(monkeypatch):
    import numpy as np
    import agent.listeners as listeners
    from types import SimpleNamespace

    beeps = []
    monkeypatch.setattr(listeners, "play", lambda audio, sr: beeps.append(sr))
    recordings = [(np.ones(16000, dtype=np.int16), "silence"), (None, "no_speech")]
    monkeypatch.setattr(listeners, "record_until_silence", lambda on_event=None: recordings.pop(0))

    class FakeSTT:
        def transcribe(self, audio, sample_rate):
            return SimpleNamespace(text=" What's the weather? ", audio_seconds=1.0,
                                   processing_seconds=0.3)

    mic = listeners.MicListener(FakeSTT(), beep=True)
    heard = mic.listen()
    assert heard.text == "What's the weather?" and heard.stt_seconds == 0.3
    assert mic.listen() is None      # nobody spoke
    assert len(beeps) == 2           # beeped before each listen
